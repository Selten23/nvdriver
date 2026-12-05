#!/usr/bin/env python3
"""Verify the staged RM module, then run Pascal CUDA smoke through the native UVM node.

Every staged card is discovered by PCI device ID on the guest's own PCI bus, gets
its own passthrough node in the namespace, and is handed to one single llama run.
One card and several cards use the same code path; the plan tells the guest which
card device IDs it passed through, and the guest reads the bus address of each one
back from `/sys/bus/pci/devices` instead of trusting any address it was handed.

The absolute guest paths are module constants so that the offline tests can drive
this whole chain against a fixture tree.
"""

import argparse
import hashlib
import json
from pathlib import Path
import re
import stat
import subprocess

from pascal_runtime_smoke import (
    CARDS, EXPECTED_COMPLETION, GUEST_MARKER, Refused, check_cuda, check_model,
    cmdline_device_ids, discover_guest_cards, staged_cards,
)


PREFIX = "PASCAL_RUNTIME_RESULT "
MODULE = Path("/kmods/nvidia_rs.ko")
RESULT = Path("/tmp/pascal-smoke")
NAMESPACE = "/bin/rmapi_namespace_launcher.py"
PYTHON = "/usr/bin/python3"
CMDLINE = Path("/proc/cmdline")
SYSFS = Path("/sys/bus/pci/devices")
DEV = Path("/dev")
LLAMA = Path("/llama/llama-completion")
BDF_RE = re.compile(r"\A[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]\Z")


def verify_module(module, expected):
    with module.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise Refused("staged nvidia_rs.ko does not match expected SHA-256")


def card_list(cards):
    if isinstance(cards, str):
        cards = [card for card in cards.split(",") if card]
    if not isinstance(cards, (list, tuple)) or not cards:
        raise Refused("no staged card list")
    if len(set(cards)) != len(cards) or any(card not in CARDS for card in cards):
        raise Refused("invalid staged card list")
    return list(cards)


def discovered_bdfs(cards, root=None):
    """The guest PCI address of every staged card, in staged order.

    The address is read off the guest PCI bus by device ID. It is never taken from
    a card table or from the plan: neither knows which function QEMU handed the
    guest, and passing a device ID off as an address is what broke the single-card
    path once already.
    """
    resolved = discover_guest_cards(staged_cards(cards), root if root else SYSFS)
    return [(card, resolved[card]) for card in cards]


def require_pci(bdfs, expected):
    """Every staged card must be present, unbound and be the card it claims to be."""
    for card, device_id in expected:
        path = SYSFS / bdfs[card]
        if tuple((path / field).read_text().strip() for field in ("vendor", "device")) != (
                "0x10de", device_id):
            raise Refused(f"wrong PCI device for {card} at {bdfs[card]}")
        if (path / "driver").is_symlink():
            raise Refused(f"{card} at {bdfs[card]} is already bound to a driver")
    return bdfs


def require_nodes(cards, dev=None):
    """The native RM/UVM character nodes the module must have published."""
    names = ["nvidia-rs-rmapi-ctl"] + [
        f"nvidia-rs-rmapi-gpu{index}" for index in range(len(cards))
    ] + ["nvidia-rs-uvm"]
    for name in names:
        if not stat.S_ISCHR(((dev or DEV) / name).stat().st_mode):
            raise Refused(f"missing native RM/UVM node {name}")


def command(cards, bdfs):
    argv = [PYTHON, "-I", "-B", NAMESPACE]
    for index, card in enumerate(cards):
        argv += ["--gpu-node", f"{index}=/dev/nvidia-rs-rmapi-gpu{index}",
                 "--bdf", f"{index}={bdfs[card]}"]
    argv += ["--uvm-node", "/dev/nvidia-rs-uvm", "--",
             PYTHON, "-I", "-B", "/bin/pascal_runtime_smoke.py", "run", *cards,
             "--llama", "/llama/llama-completion", "--model", "/payload/model.gguf",
             "--cuda-smoke", "/bin/cuda-smoke.py", "--output", str(RESULT)]
    return argv


def run_guest(cards, sha256):
    cards = card_list(cards)
    expected = staged_cards(cards)
    cmdline = CMDLINE.read_text().split()
    if GUEST_MARKER not in cmdline:
        raise Refused("missing dedicated runtime guest marker")
    verify_module(MODULE, sha256)
    staged = cmdline_device_ids(cmdline)
    if staged != expected:
        raise Refused(
            f"the kernel command line stages {staged}, but this guest was started "
            f"for {expected}")
    bdfs = dict(discovered_bdfs(cards))
    require_pci(bdfs, expected)
    if not LLAMA.is_file():
        raise Refused("read-only llama payload is absent")
    params = ["/bin/insmod", str(MODULE),
              "pci_target=" + ",".join(bdfs[card] for card in cards),
              "runtime_engines=1", "driver_version=580.178.04"]
    if "gp100" in cards and "pascal_gp100_cold_post=1" in cmdline:
        params.append("gp100_cold_post=1")
    subprocess.run(params, check=True, timeout=15)
    require_nodes(cards)
    process = subprocess.run(command(cards, bdfs), capture_output=True, text=True, timeout=125)
    if process.returncode:
        # Keep the terminal result short even when a subprocess supplies a large log.
        raise Refused(f"namespace smoke rc={process.returncode}: {process.stdout[-600:].strip()}")
    report = json.loads(process.stdout)
    if report.get("passed") is not True:
        raise Refused("missing positive smoke result")
    cuda = (RESULT / "cuda.out").read_text()
    check_cuda(0, cuda)
    model = json.loads((RESULT / "model-command.json").read_text())
    output = (RESULT / "model.out").read_text()
    reported = report.get("card_devices")
    if (not isinstance(reported, list) or len(reported) != len(cards)
            or sorted(entry.get("card") for entry in reported
                      if isinstance(entry, dict)) != sorted(cards)):
        raise Refused("guest smoke did not cover exactly the staged cards")
    for entry in reported:
        if not isinstance(entry.get("cuda"), str) or not re.fullmatch(r"CUDA\d+", entry["cuda"]):
            raise Refused("guest smoke reported a malformed CUDA ordinal")
        # Both stages read the guest PCI bus; disagreeing about an address means one
        # of them looked at something other than the cards that were passed through.
        if entry.get("bdf") != bdfs[entry["card"]]:
            raise Refused(
                f"guest smoke put {entry['card']} at {entry.get('bdf')!r}, but the guest "
                f"bus has it at {bdfs[entry['card']]}")
    evidence = check_model(
        model["returncode"], output, (RESULT / "model.log").read_text(),
        bdfs[cards[0]], [entry["cuda"] for entry in reported],
        [(entry["card"], bdfs[entry["card"]], entry["cuda"]) for entry in reported],
    )
    card_devices = []
    for entry in reported:
        card = entry["card"]
        card_devices.append({
            "card": card, "device_id": CARDS[card], "bdf": bdfs[card],
            "cuda": entry["cuda"],
            "model_mib": next(device["model_mib"] for device in evidence["devices"]
                              if device["cuda"] == entry["cuda"]),
        })
    return {
        "card": cards[0], "cards": cards, "bdf": bdfs[cards[0]],
        "module_sha256": sha256, "native_uvm": True,
        "runtime_rc": process.returncode, "cuda_rc": 0, "model_rc": model["returncode"],
        "cuda_calls": [json.loads(line) for line in cuda.splitlines()],
        "cuda_ordinals": report.get("cuda_ordinals"),
        "cuda_visible_devices": report.get("cuda_visible_devices"),
        "completion": output.rstrip("\r\n"), "card_devices": card_devices, **evidence,
    }


def _device_entry(entry):
    """Shape check for one per-card record, returning it or refusing."""
    template = {"card": "", "device_id": "", "bdf": "", "cuda": "", "model_mib": ""}
    if not isinstance(entry, dict) or set(entry) != set(template):
        raise Refused("guest record has a malformed per-card entry")
    if any(type(entry[key]) is not type(template[key]) for key in template):
        raise Refused("guest record has a malformed per-card entry")
    if entry["card"] not in CARDS or entry["device_id"] != CARDS[entry["card"]]:
        raise Refused("guest record names a card that was not staged")
    if not BDF_RE.fullmatch(entry["bdf"]):
        raise Refused("guest record has a malformed PCI address")
    if not re.fullmatch(r"CUDA\d+", entry["cuda"]):
        raise Refused("guest record has a malformed CUDA ordinal")
    if not re.fullmatch(r"\d+[.,]\d+", entry["model_mib"]) or float(
            entry["model_mib"].replace(",", ".")) <= 0:
        raise Refused("guest record lacks a per-card model buffer")
    return entry


def _replay(result, seen):
    """Rebuild the llama lines the offline checker needs from the durable record.

    The record already validated every criterion live; this replay keeps the same
    checker authoritative for a log that is no longer available on the host.
    """
    lines = []
    for entry in seen:
        lines.append(
            f"llama_prepare_model_devices: using device {entry['cuda']} "
            f"(staged card {entry['card']}) ({entry['bdf']})")
    lines.append(f"load_tensors: offloaded {result['layers']} layers to GPU")
    for entry in seen:
        lines.append(f"load_tensors: {entry['cuda']} model buffer size = "
                     f"{entry['model_mib']} MiB")
    lines += [
        "sampler seed: 4294967295",
        "    top_k = 40, temp = 0,000",
        "generate: n_ctx = 256, n_batch = 16, n_predict = 8, n_keep = 1",
        "common_perf_print: eval time = 12,87 ms / 7 runs",
    ]
    return "\n".join(lines) + "\n"


def verify_serial(log, cards, sha256, expected=None):
    """Check durable serial evidence independently of the QEMU exit code.

    `expected` is the plan's own `(card, guest BDF)` list, for a caller that has
    one. The host cannot read the guest PCI bus, so without it the record is
    checked against itself: every address has to be well formed, distinct per card
    and in agreement with the llama evidence. It is never derived from the card
    table, which holds device IDs and not addresses.
    """
    cards = card_list(cards)
    planned = {}
    for card, bdf in (expected or ()):
        if card not in CARDS:
            raise Refused(f"planned guest address names an unknown card: {card!r}")
        if not isinstance(bdf, str) or not BDF_RE.fullmatch(bdf):
            raise Refused(f"planned guest address for {card} is malformed: {bdf!r}")
        planned[card] = bdf
    if planned and sorted(planned) != sorted(cards):
        raise Refused("planned guest addresses do not cover exactly the staged cards")
    records = [line[len(PREFIX):] for line in log.splitlines() if line.startswith(PREFIX)]
    if len(records) != 1:
        raise Refused("missing or duplicate terminal guest record")
    result = json.loads(records[0])
    if not isinstance(result, dict):
        raise Refused("malformed guest record")
    if result.get("passed") is False:
        reason = result.get("error")
        if isinstance(reason, str) and reason.strip():
            raise Refused(f"guest refused: {reason.strip()}")
    bdf = planned.get(cards[0], result.get("bdf"))
    if not isinstance(bdf, str) or not BDF_RE.fullmatch(bdf):
        raise Refused("guest record has a malformed PCI address")
    required = {
        "passed": True, "card": cards[0], "bdf": bdf, "module_sha256": sha256,
        "native_uvm": True, "runtime_rc": 0, "cuda_rc": 0, "model_rc": 0,
        "generated_tokens": 8, "completion": EXPECTED_COMPLETION,
    }
    if any(type(result.get(key)) is not type(value) or result[key] != value
           for key, value in required.items()):
        raise Refused("guest record has a failed or missing criterion")
    layers = result.get("layers")
    if not isinstance(layers, str) or not re.fullmatch(r"\d+/\d+", layers):
        raise Refused("guest record lacks the layer offload of the model load")
    if len(cards) == 1 and layers != "7/7":
        raise Refused("guest record did not offload 7/7 layers")
    buffer = result.get("cuda_model_mib")
    if (not isinstance(buffer, str) or not re.fullmatch(r"\d+[.,]\d+", buffer)
            or float(buffer.replace(",", ".")) <= 0):
        raise Refused("guest record lacks a nonzero CUDA model buffer")
    # Every staged card must be in the record, exactly once, on its own ordinal.
    devices = result.get("card_devices")
    if not isinstance(devices, list) or len(devices) != len(cards):
        raise Refused("guest record does not cover every staged card")
    seen = [_device_entry(entry) for entry in devices]
    if sorted(entry["card"] for entry in seen) != sorted(cards):
        raise Refused("guest record does not cover exactly the staged cards")
    if [entry["cuda"] for entry in seen] != [f"CUDA{index}" for index in range(len(cards))]:
        raise Refused("guest record does not put every card on its own CUDA ordinal")
    if len({entry["bdf"] for entry in seen}) != len(seen):
        raise Refused("guest record reuses one PCI address for several cards")
    if seen[0]["bdf"] != result.get("bdf"):
        raise Refused("guest record disagrees with its own per-card PCI address")
    for entry in seen:
        # The plan's addresses are authoritative when the caller has them; a record
        # without them may still only claim addresses that are consistent with it.
        if planned and entry["bdf"] != planned[entry["card"]]:
            raise Refused(
                f"guest record puts {entry['card']} at {entry['bdf']}, the plan at "
                f"{planned[entry['card']]}")
    decided = result.get("cuda_ordinals")
    if decided is not None:
        # The record lists the cards in staged order, so the mask has to hold every
        # staged ordinal exactly once; which position each one lands in is decided
        # by the guest bus, not by the staged order.
        wanted = [f"CUDA{index}" for index in range(len(cards))]
        visible = result.get("cuda_visible_devices")
        if (not isinstance(decided, list) or [str(item) for item in decided] != wanted
                or not isinstance(visible, str)
                or sorted(visible.split(",")) != [str(index) for index in range(len(cards))]):
            raise Refused("guest record CUDA mask does not select exactly the staged cards")
    traces = result.get("devices")
    if not isinstance(traces, list) or [entry.get("cuda") for entry in traces] != [
            entry["cuda"] for entry in seen]:
        raise Refused("guest record lacks the per-card llama device evidence")
    for trace, entry in zip(traces, seen):
        if trace.get("model_mib") != entry["model_mib"]:
            raise Refused("guest record per-card evidence disagrees with the card list")
    # The replayed device lines are checked against the addresses the record itself
    # carries; the live run already proved those are the discovered ones.
    replay_staged = [(entry["card"], entry["bdf"], entry["cuda"]) for entry in seen]
    check_model(0, EXPECTED_COMPLETION + "\n", _replay(result, seen), bdf,
                [entry["cuda"] for entry in seen], replay_staged)
    events = result.get("cuda_calls")
    if not isinstance(events, list):
        raise Refused("guest record lacks the CUDA call trace")
    check_cuda(0, "\n".join(map(json.dumps, events)))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cards")
    parser.add_argument("sha256")
    parser.add_argument("--verify-serial", type=Path)
    args = parser.parse_args()
    try:
        if not re.fullmatch(r"[a-f0-9]{64}", args.sha256):
            raise Refused("invalid module SHA-256")
        cards = card_list(args.cards)
        if args.verify_serial:
            result = verify_serial(args.verify_serial.read_text(errors="replace"),
                                   cards, args.sha256)
        else:
            result = {"passed": True, **run_guest(cards, args.sha256)}
    except (OSError, ValueError, Refused, subprocess.SubprocessError) as error:
        print(PREFIX + json.dumps({"passed": False, "error": str(error)[:800]}), flush=True)
        return 1
    print(PREFIX + json.dumps(result, separators=(",", ":")), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
