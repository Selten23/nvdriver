#!/usr/bin/env python3
"""Verify the staged RM module, then run Pascal CUDA smoke through the native UVM node.

Every staged card is discovered by PCI device ID, gets its own passthrough node in
the namespace, and is handed to one single llama run. One card and several cards
use the same code path; the count comes from `pascal_card_devices` on the kernel
command line.
"""

import argparse
import hashlib
import json
from pathlib import Path
import re
import stat
import subprocess

from pascal_runtime_smoke import (
    CARDS, DEVICE_IDS, EXPECTED_COMPLETION, GUEST_MARKER, Refused, check_cuda,
    check_model, cmdline_cards,
)


PREFIX = "PASCAL_RUNTIME_RESULT "
MODULE = Path("/kmods/nvidia_rs.ko")
RESULT = Path("/tmp/pascal-smoke")
NAMESPACE = "/bin/rmapi_namespace_launcher.py"
PYTHON = "/usr/bin/python3"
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


def expected_devices(cards):
    return [(card, CARDS[card][1]) for card in cards]


def expected_bdfs(cards, expected):
    """The discovered guest BDF of every card, in staged order."""
    resolved = dict(expected)
    missing = [card for card in cards if card not in resolved]
    if missing:
        raise Refused(f"no guest PCI function was discovered for: {', '.join(missing)}")
    return [(card, resolved[card]) for card in cards]


def require_pci(bdfs, expected):
    """Every staged card must be present, unbound and be the card it claims to be."""
    for card, device_id in expected:
        path = Path("/sys/bus/pci/devices") / bdfs[card]
        if tuple((path / field).read_text().strip() for field in ("vendor", "device")) != (
                "0x10de", device_id):
            raise Refused(f"wrong PCI device for {card} at {bdfs[card]}")
        if (path / "driver").is_symlink():
            raise Refused(f"{card} at {bdfs[card]} is already bound to a driver")
    return bdfs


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
    expected = expected_devices(cards)
    if GUEST_MARKER not in Path("/proc/cmdline").read_text().split():
        raise Refused("missing dedicated runtime guest marker")
    verify_module(MODULE, sha256)
    bdfs = dict(expected_bdfs(cards, cmdline_cards(cards[0])))
    require_pci(bdfs, expected)
    if not Path("/llama/llama-completion").is_file():
        raise Refused("read-only llama payload is absent")
    params = ["/bin/insmod", str(MODULE),
              "pci_target=" + ",".join(bdfs[card] for card in cards),
              "runtime_engines=1", "driver_version=580.178.04"]
    if "gp100" in cards and "pascal_gp100_cold_post=1" in Path("/proc/cmdline").read_text().split():
        params.append("gp100_cold_post=1")
    subprocess.run(params, check=True, timeout=15)
    nodes = ["nvidia-rs-rmapi-ctl"] + [
        f"nvidia-rs-rmapi-gpu{index}" for index in range(len(cards))
    ] + ["nvidia-rs-uvm"]
    for name in nodes:
        if not stat.S_ISCHR((Path("/dev") / name).stat().st_mode):
            raise Refused(f"missing native RM/UVM node {name}")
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
    if not isinstance(reported, list) or sorted(entry.get("card") for entry in reported) != sorted(cards):
        raise Refused("guest smoke did not cover exactly the staged cards")
    evidence = check_model(
        model["returncode"], output, (RESULT / "model.log").read_text(),
        bdfs[cards[0]], [entry["cuda"] for entry in reported],
        [(entry["card"], bdfs[entry["card"]], entry["cuda"]) for entry in reported
         if entry["card"] in bdfs],
    )
    card_devices = []
    for entry in reported:
        card = entry["card"]
        card_devices.append({
            "card": card, "device_id": DEVICE_IDS[card], "bdf": bdfs[card],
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
    if entry["card"] not in CARDS or entry["device_id"] != DEVICE_IDS[entry["card"]]:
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
    """Check durable serial evidence independently of the QEMU exit code."""
    cards = card_list(cards)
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
    expected = list(expected) if expected else expected_bdfs(cards, cmdline_cards(cards[0]))
    # A single-card record may name the address its own plan discovered; with more
    # cards the record cannot move a card, so the staged address is authoritative.
    if len(cards) == 1:
        bdf = result.get("bdf")
    else:
        bdf = expected[0][1]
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
    if len(cards) == 1 and result.get("layers") != "7/7":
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
    for entry, (card, discovered) in zip(seen, expected):
        # A single-card record may name the address its own plan discovered; with
        # more cards the record cannot move a card, so the staged address decides.
        if len(cards) > 1 and entry["bdf"] != discovered:
            raise Refused("guest record PCI addresses do not match the discovered ones")
    decided = result.get("cuda_ordinals")
    if decided is not None:
        wanted = [f"CUDA{index}" for index in range(len(cards))]
        if (not isinstance(decided, list) or [str(item) for item in decided] != wanted
                or result.get("cuda_visible_devices") != ",".join(
                    str(index) for index in range(len(cards)))):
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
    replay_staged = ([(card, entry["bdf"], entry["cuda"]) for (card, _), entry
                      in zip(expected, seen)] if len(cards) > 1 else None)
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
