#!/usr/bin/env python3
"""Stage a normal Pascal runtime guest and emit a launch plan without starting it.

One card or two: `--host-bdf` may be repeated, and each occurrence adds its own
`pcie-root-port` plus one `vfio-pci` device. QEMU gives the bridge of the first port
bus 01 and the bridges after it the buses that follow, which is why the card order
here is the CUDA order in the guest; the guest bus address itself is never written
down here, because only the guest can read it (it finds every card by device ID on
its own PCI bus). A single `--host-bdf` is staged exactly as before.
"""

import argparse
import os
from pathlib import Path
import re
import shlex
import shutil
import struct
import subprocess
import tempfile

from p104_devinit_guest import parse_sha256
from pascal_runtime_guest import verify_module
from pascal_runtime_smoke import CARDS, fmt_cards
from run_vfio_guest import (
    ROOT, build_initramfs, build_qemu_cmd, build_vfio_device_arg, validate_iommu_group,
)


FIRMWARE = {"gp100": "gp100.fw", "gp104": "gp10x.fw"}


def card_list(value):
    """`["gp100", "gp104"]` or `"gp100"` -> a list with no repeats."""
    if isinstance(value, str):
        value = [value]
    cards = list(dict.fromkeys(value))
    unknown = [card for card in cards if card not in CARDS]
    if not cards or unknown:
        raise SystemExit(f"refused: unknown or empty card list: {value}")
    return cards


def qemu_plan(out, qemu, cards, host_bdfs, llama_dir, guest_options=()):
    """One `pcie-root-port` per card, each port on its own bridge.

    `slot`/`chassis` are the hotplug slot numbers QEMU reports, not the guest PCI
    address: the address is the bus QEMU assigns to the port's bridge, and the guest
    reads it back by device ID. The order here still decides the CUDA order, because
    QEMU hands the bridges their buses in creation order.
    """
    cards = card_list(cards)
    host_bdfs = [host_bdfs] if isinstance(host_bdfs, str) else list(host_bdfs or [])
    pci = []
    for index, bdf in enumerate(host_bdfs):
        port = index + 1
        pci += ["-device", f"pcie-root-port,id=rp{port},slot={port},chassis={port},bus=pcie.0"]
        pci += ["-device", build_vfio_device_arg(bdf, f"rp{port}")]
    args = build_qemu_cmd(
        [], ram_mb=4096, hole64_gb=64, root=ROOT, extra_args=pci,
        vmlinuz=out / "vmlinuz", initramfs=out / "initramfs.cpio.gz",
        cpu=None if host_bdfs else "max",
    )
    args[:3] = [str(qemu)]
    if not host_bdfs:
        args[args.index("q35,accel=kvm")] = "q35,accel=tcg"
    share = args.index(f"local,path={ROOT},mount_tag=repo,security_model=none")
    args[share - 1:share + 1] = [
        "-virtfs", f"local,path={llama_dir},mount_tag=llama,security_model=none,readonly=on",
    ]
    options = ["pascal_runtime_smoke_guest=1", "firmware_class.path=/kmods"]
    if "gp100" in cards:
        # The stock GP100 cold post has to run during the first open: without the flag the
        # driver reads the ACR note 4c470026 as 0, keeps fb_bytes at 0 and refuses the open
        # with Err(-19). Staging it here is what makes a generated plan runnable as written.
        options.append("pascal_gp100_cold_post=1")
    options.append(f"pascal_card_devices={fmt_cards((card, CARDS[card]) for card in cards)}")
    options += list(guest_options)
    args[-1] += " " + " ".join(options)
    return args


def launcher(args, out, cards, expected, host_bdfs, guest_timeout=160):
    """A shell stub that re-checks the passthrough before QEMU is started.

    Every staged card is checked, not just the first: a plan with two cards must
    refuse to start when either one has left vfio-pci. `guest_timeout` bounds the whole
    guest; a plan that asks the guest for extra stages has to widen it, because the
    timeout kills a slow run and a hang the same way.
    """
    lines = ["#!/bin/sh", "set -eu"]
    for card, bdf in zip(cards, host_bdfs):
        device_id = CARDS[card]
        # No subshell around `exit`: a refusal must stop the launch before QEMU runs.
        lines += [
            f"if [ -e /sys/bus/pci/devices/{shlex.quote(bdf)}/driver ]; then"
            f" driver=$(basename \"$(readlink /sys/bus/pci/devices/{shlex.quote(bdf)}/driver)\");"
            " else driver=none; fi",
            f'[ "$driver" = vfio-pci ] || {{ echo "refused: {card} {bdf} is not bound to '
            'vfio-pci (driver=$driver)" >&2; exit 1; }',
            f'[ "$(cat /sys/bus/pci/devices/{shlex.quote(bdf)}/vendor)" = 0x10de ] || {{ echo '
            f'"refused: {card} {bdf} is not an NVIDIA device" >&2; exit 1; }}',
            f'[ "$(cat /sys/bus/pci/devices/{shlex.quote(bdf)}/device)" = {device_id} ] || '
            f'{{ echo "refused: {card} {bdf} is not {device_id}" >&2; exit 1; }}',
        ]
    serial = str(out / "serial.log")
    verify = ["python3", "-B", str(Path(__file__).with_name("pascal_runtime_guest.py").resolve()),
              ",".join(cards), expected, "--verify-serial", serial]
    lines += [
        f"mkdir {shlex.quote(str(out / 'started'))}",
        f"rc=0; if timeout -k 5s {int(guest_timeout)}s {shlex.join(args)} > {shlex.quote(serial)} 2>&1;"
        " then rc=0; else rc=$?; fi",
        f'printf "%s\\n" "$rc" > {shlex.quote(str(out / "qemu-exit-code"))}',
        shlex.join(verify),
        "",
    ]
    return "\n".join(lines)


def require_gp104_loaders(path):
    # The kernel still validates the complete pack when it loads it. Two bundles are read by
    # descriptor during the first open: the SEC2 signed image bootstrap (0x011401D8) and, since
    # the GP104 Devinit runs before framebuffer discovery, the stock 580.178.04 PMU boot loader
    # (0x011432E0: descriptors 0x114FB00/0x114FB18, the two records
    # `acr_unload::{LOADER_HEADER, LOADER_CODE}` select and
    # tools/check_gp104_cold_stock_loader.py requires). A container extracted before that bundle
    # was added to `tools/extract_gv100_firmware.py` carries the SEC2 pair only, and the first
    # open then fails inside `devinit_bringup::gp104_cold_post` before its first note.
    required = {
        "SEC2 loader": {(0x011401D8, 0x12), (0x011401D8, 0x23)},
        "Devinit PMU boot loader": {(0x011432E0, 0x12), (0x011432E0, 0x23)},
    }
    with path.open("rb") as stream:
        header = stream.read(48)
        if len(header) != 48 or header[:8] != b"NVRSFW01":
            raise SystemExit("refused: invalid GP104 firmware pack header")
        version, count = struct.unpack_from("<II", header, 8)
        if version != 1 or not 1 <= count <= 4096:
            raise SystemExit("refused: invalid GP104 firmware pack version or record count")
        table = stream.read(count * 64)
        if len(table) != count * 64:
            raise SystemExit("refused: truncated GP104 firmware record table")
        file_size = os.fstat(stream.fileno()).st_size
    data_start = 48 + len(table)
    for record in range(0, len(table), 64):
        _, bundle, tag, _, stored, _, offset, _ = struct.unpack_from("<8I", table, record)
        if not stored or not data_start <= offset <= file_size - stored:
            continue
        for missing in required.values():
            missing.discard((bundle, tag))
    for name, missing in required.items():
        if missing:
            raise SystemExit(f"refused: GP104 firmware pack lacks the {name}")


def require_host_card(card, bdf):
    """Refuse a host card that is not the card this slot claims to pass through."""
    path = Path("/sys/bus/pci/devices") / bdf
    if not path.is_dir():
        raise SystemExit(f"refused: no such host PCI device {bdf}")
    vendor, device = (path / "vendor").read_text().strip(), (path / "device").read_text().strip()
    if (vendor, device) != ("0x10de", CARDS[card]):
        raise SystemExit(
            f"refused: {bdf} is {vendor}:{device}, not {card} ({CARDS[card]})")
    group = (path / "iommu_group").resolve().name
    if not group.isdigit():
        raise SystemExit(f"refused: {bdf} has no IOMMU group")
    members = sorted(member.name for member in (Path("/sys/kernel/iommu_groups") / group
                                                / "devices").iterdir())
    validate_iommu_group(bdf, members)
    return group


def prepare(args):
    tool_dir = Path(__file__).resolve().parent
    if not args.qemu.is_file() or not os.access(args.qemu, os.X_OK):
        raise SystemExit("refused: QEMU path is not executable")
    if "," in str(args.llama_dir) or not (args.llama_dir / "llama-completion").is_file():
        raise SystemExit("refused: invalid llama share")
    cards = card_list(args.card)
    host_bdfs = list(args.host_bdf or [])
    if host_bdfs and len(host_bdfs) != len(cards):
        raise SystemExit(
            f"refused: {len(cards)} card(s) staged but {len(host_bdfs)} host BDF(s) given")
    for card, bdf in zip(cards, host_bdfs):
        print(f"host card {card} {bdf} in IOMMU group {require_host_card(card, bdf)}")
    with tempfile.TemporaryDirectory(prefix="pascal-runtime-") as work:
        snapshot = Path(work) / "nvidia_rs.ko"
        shutil.copyfile(args.module, snapshot)
        verify_module(snapshot, args.expected_sha256)
        snapshots = {}
        for card in cards:
            snapshots[card] = Path(work) / FIRMWARE[card]
            shutil.copyfile(args.firmware, snapshots[card])
            if card == "gp104":
                require_gp104_loaders(snapshots[card])
        vermagic = subprocess.check_output(["modinfo", "-F", "vermagic", snapshot], text=True)
        if vermagic.split()[0] != os.uname().release:
            raise SystemExit("refused: module and guest kernel release differ")
        args.out.mkdir(parents=True)
        # Extra guest stages are opt-in and reach the guest on its kernel command line,
        # the same way the card list and the cold-POST flag already do.
        guest_options = []
        # Both Pascal cards here are still on their boot clocks (dcr000's clock plan is not
        # ported), and the model budget catches a hang rather than measuring throughput, so
        # it is raised explicitly instead of being edited into the plan afterwards.
        guest_options.append(f"pascal_model_timeout={args.model_timeout}")
        guest_options.append(f"pascal_smoke_timeout={args.smoke_timeout}")
        guest_options.append(f"pascal_clock_timeout={args.clock_timeout}")
        if args.perf_stage:
            guest_options += ["pascal_perf_stage=1", f"pascal_perf_tokens={args.perf_tokens}"]
        if args.module_params:
            guest_options.append(f"pascal_module_params={args.module_params}")
        if args.unload_check:
            guest_options.append("pascal_unload_check=1")
        if args.reload_check:
            guest_options.append("pascal_reload_check=1")
        guest_cmd = shlex.join([
            "/usr/bin/python3", "-E", "-B", "/bin/pascal_runtime_guest.py",
            ",".join(cards), args.expected_sha256,
        ])
        build_initramfs(
            guest_cmd, "", "pascal-runtime-smoke", args.out, args.out / "initramfs.cpio.gz",
            mount_block=(
                "mkdir -p /llama\n"
                "mount -t 9p -o trans=virtio,version=9p2000.L,ro,msize=1048576 llama /llama"
            ),
            guest_files={
                "bin/pascal_runtime_guest.py": tool_dir / "pascal_runtime_guest.py",
                "bin/pascal_runtime_smoke.py": tool_dir / "pascal_runtime_smoke.py",
                "bin/rmapi_namespace_launcher.py": ROOT / "tools/rmapi_namespace_launcher.py",
                "bin/cuda-smoke.py": args.cuda_smoke,
                "payload/model.gguf": args.model,
                "kmods/nvidia_rs.ko": snapshot,
                **{f"kmods/nvidia-rs/580.178.04/{FIRMWARE[card]}": snapshots[card]
                   for card in cards},
                **({"bin/clock_probe.py": args.clock_probe} if args.clock_probe else {}),
            },
            kernel_image=args.out / "vmlinuz",
        )
    launch = args.out / "launch.sh"
    launch.write_text(launcher(qemu_plan(args.out, args.qemu, cards, host_bdfs, args.llama_dir,
                                         guest_options),
                               args.out, cards, args.expected_sha256, host_bdfs,
                               args.guest_timeout))
    subprocess.run(["sh", "-n", args.out / "root/init"], check=True)
    subprocess.run(["sh", "-n", launch], check=True)
    print(f"Prepared only. Serial log: {args.out / 'serial.log'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("card", nargs="+", choices=CARDS,
                        help="one card, or the card of each --host-bdf in order")
    parser.add_argument("--expected-sha256", type=parse_sha256, required=True)
    parser.add_argument("--host-bdf", action="append",
                        help="host PCI BDF; repeat once per card, omit for a TCG plan")
    parser.add_argument("--perf-stage", action="store_true",
                        help="additionally time a longer decode of the same model/cards")
    parser.add_argument("--perf-tokens", type=int, default=64,
                        help="decode window of the timed stage (default 64)")
    parser.add_argument("--unload-check", action="store_true",
                        help="after the run, unbind the cards and rmmod in the guest")
    parser.add_argument("--reload-check", action="store_true",
                        help="with --unload-check, load the module again and re-run the smoke")
    parser.add_argument("--guest-timeout", type=int, default=160,
                        help="seconds the whole guest may run (default 160)")
    parser.add_argument("--clock-timeout", type=int, default=120,
                        help="seconds the clock/probe stage may run (default 120)")
    parser.add_argument("--smoke-timeout", type=int, default=125,
                        help="seconds the whole inner smoke may run (default 125); the "
                             "clock probe adds a bring-up and two allocations per card")
    parser.add_argument("--module-params", default="",
                        help="comma-separated extra module parameters for the guest insmod")
    parser.add_argument("--model-timeout", type=int, default=150,
                        help="guest budget for the model stage (default 150)")
    for option in ("out", "qemu", "module", "firmware", "cuda-smoke", "model", "llama-dir"):
        parser.add_argument("--" + option, type=lambda s: Path(s).absolute(), required=True)
    parser.add_argument("--clock-probe", type=lambda s: Path(s).absolute(),
                        help="optional guest clock/bandwidth probe staged as bin/clock_probe.py")
    args = parser.parse_args()
    for bdf in args.host_bdf or []:
        if not re.fullmatch(r"[a-f0-9]{4}:[a-f0-9]{2}:[a-f0-9]{2}\.[0-7]", bdf):
            parser.error(f"invalid host PCI BDF: {bdf}")
    card_list(args.card)
    prepare(args)


if __name__ == "__main__":
    main()
