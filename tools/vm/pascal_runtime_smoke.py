#!/usr/bin/env python3
"""Guest-only CUDA and b12359 model smoke. The check command replays logs offline.

One card or several: the guest never trusts a hardcoded PCI address. It enumerates
the NVIDIA functions the guest PCI bus actually has, matches them to the staged card
device IDs, and derives every ordinal with cuDeviceGetPCIBusId. A single model run
then covers every card at once when more than one is staged, exactly as the stock
driver does.
"""

import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys


# card -> PCI device ID. This is the only identity a card has before the guest sees
# it, and the only thing the plan can tell the guest about a card.
#
# A guest bus address deliberately does not live here. Only the guest can read it
# off its own PCI bus (`discover_guest_cards`), and an address table was how a
# device ID once got passed around as if it were one.
CARDS = {
    "gp100": "0x15f8",
    "gp104": "0x1b87",
}
ARTIFACT_SHA256 = {
    "llama": "15472995c69d23fd6350f84b1fb73156698bab77b20438b617bcd8e1e9a9a11f",
    "model": "66967fbece6dbe97886593fdbb73589584927e29119ec31f08090732d1861739",
    "cuda_smoke": "919b5e28dbd43857201550309df841c557a49cb29ee0c059c58b3dc6d2a44d04",
}
EXPECTED_COMPLETION = ", there was a little girl named L"
GUEST_MARKER = "pascal_runtime_smoke_guest=1"
CARDS_CMDLINE = "pascal_card_devices"
BDF_RE = re.compile(r"\A[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]\Z")


def cmdline_value(name, default):
    """A guest kernel cmdline option, e.g. `pascal_model_timeout=150`."""
    try:
        tokens = Path("/proc/cmdline").read_text().split()
    except OSError:
        return default
    for token in tokens:
        key, _, value = token.partition("=")
        if key == name and value:
            return value
    return default


def model_timeout_seconds(default=50):
    """The model budget: 50 s unless the cmdline asks for more. A P100 on boot
    clocks emits the 8 check tokens well after a GV100-class card would, and the
    budget exists to catch a hang, not to measure throughput."""
    try:
        return int(cmdline_value("pascal_model_timeout", ""))
    except ValueError:
        return default


def clock_timeout_seconds(default=120):
    """The clock/probe stage budget, raised from the guest command line.

    The stage has to hold a bandwidth window, a llama run and two strace runs; on a
    card that is still at its boot clocks that is minutes, not the 120 s the clock
    probe alone needed.
    """
    try:
        return int(cmdline_value("pascal_clock_timeout", ""))
    except (TypeError, ValueError):
        return default


def identity_timeout_seconds(default=90):
    """The CUDA identity budget: 90 s unless the cmdline asks for more.

    The guest's first cuInit runs the whole signed-runtime bring-up twice on a
    never-POSTed card (a cold attempt with Devinit, then a warm one): the
    P104-100 needed about 34 s of drive time before libcuda could answer at all,
    and the old 15 s cut the run off before the kernel had any verdict to report.
    90 s is about 2.5x that measurement and still leaves the smoke's remaining
    phases inside pascal_runtime_guest.py's 125 s bound on the whole run; the
    budget catches a hang, it does not measure the bring-up."""
    try:
        return int(cmdline_value("pascal_identity_timeout", ""))
    except ValueError:
        return default
CUDA_CALLS = (
    "cuInit", "cuDeviceGet", "cuDevicePrimaryCtxRetain", "cuCtxSetCurrent",
    "cuMemAlloc_v2", "cuMemsetD8_v2", "cuMemcpyDtoH_v2", "verify_4096_bytes",
    "cuMemFree_v2", "cuCtxSetCurrent", "cuDevicePrimaryCtxRelease_v2",
)
DEVICE_LINE = re.compile(
    r"llama_prepare_model_devices: using device (CUDA\d+) "
    r"\((?P<name>[^)]*)\)(?: \((?P<bdf>[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7])\))?"
)
BUFFER = re.compile(r"load_tensors:\s+(CUDA\d+) model buffer size\s*=\s*(\d+[.,]\d+)\s+MiB")
# `- tensor split 0: <model> <backend> [ <backend buffer> ] <MiB>`; the per-device
# number shows that this particular card received model memory.
TENSOR_SPLIT = re.compile(
    r"(?m)^\s*-\s*tensor split\s+\d+:.*?\[\s*(CUDA\d+)[^\]]*\]\s+(\d+[.,]\d+)\s+MiB"
)
GENERATION = re.compile(r"generate: n_ctx = 256, n_batch = 16, n_predict = 8(?:,|$)")
EVAL = re.compile(r"common_perf_print:\s+eval time\s*=\s*\d+[.,]\d+\s*ms\s*/\s*7 runs\b")
# llama's own stage timers, as `common_perf_print` writes them in b12359. The decimal
# separator is the binary's own, so both `.` and `,` are accepted:
#   common_perf_print:        load time =    1315,63 ms
#   common_perf_print: prompt eval time =    1308,95 ms /     5 tokens (  261,79 ms per token,     3,82 tokens per second)
#   common_perf_print:        eval time =     216,93 ms /     7 runs   (   30,99 ms per token,    32,27 tokens per second)
LOAD_PERF = re.compile(r"common_perf_print:\s*load time\s*=\s*(\d+[.,]\d+)\s*ms")
PROMPT_PERF = re.compile(
    r"common_perf_print:\s*prompt eval time\s*=\s*(\d+[.,]\d+)\s*ms\s*/\s*(\d+)\s+tokens")
DECODE_PERF = re.compile(
    r"common_perf_print:\s*eval time\s*=\s*(\d+[.,]\d+)\s*ms\s*/\s*(\d+)\s+runs")
# What the offline check assumes when the command line cannot say how many devices
# were selected: a log with one device line is a one-card run, two lines a two-card
# run. A two-card run with only one device line is refused by the count check.
CARD_ORDINALS = {1: ("CUDA0",), 2: ("CUDA0", "CUDA1")}


class Refused(Exception):
    pass


def parse_cards(value):
    """`gp100:0x15f8,gp104:0x1b87` -> `[(card, device_id), ...]`, in stated order.

    One parser serves the kernel command line, the staging plan and the offline
    check, so they cannot disagree about which cards are expected. The device ID is
    checked against the card it is claimed to identify: a card list that names the
    wrong ID for a card would make the guest look for a function that is not there.
    """
    entries = []
    for token in (value or "").split(","):
        token = token.strip()
        if not token:
            continue
        card, separator, device_id = token.partition(":")
        if not separator or card not in CARDS:
            raise Refused(f"unknown card in card list: {token!r}")
        if not re.fullmatch(r"0x[0-9a-f]{4}", device_id):
            raise Refused(f"bad PCI device ID in card list: {token!r}")
        if device_id != CARDS[card]:
            raise Refused(f"card list names {card} with device ID {device_id}")
        if any(existing == card for existing, _ in entries):
            raise Refused(f"duplicate card in card list: {card}")
        entries.append((card, device_id))
    if not entries:
        raise Refused("empty card list")
    return entries


def staged_cards(cards):
    """`["gp100", "gp104"]` -> `[(card, device_id), ...]`, in the order named.

    The staged card list reaches the guest as plain card names on the command line
    of each stage, so the device IDs are looked up here in one place instead of
    being carried through every argv.
    """
    if isinstance(cards, str):
        cards = [cards]
    cards = list(cards)
    unknown = [card for card in cards if card not in CARDS]
    if unknown or not cards:
        raise Refused(f"unknown or empty staged card list: {cards}")
    if len(set(cards)) != len(cards):
        raise Refused(f"a staged card was named twice: {cards}")
    return [(card, CARDS[card]) for card in cards]


def fmt_cards(pairs):
    return ",".join(f"{card}:{device_id}" for card, device_id in pairs)


def cmdline_device_ids(tokens):
    """The staged card device IDs the launcher put on the guest kernel cmdline.

    A device ID is all the plan knows about a card; this never yields a bus
    address, because the plan does not know one. The guest compares the result
    with its own card list, so a guest started for other cards refuses loudly.
    """
    for token in tokens:
        key, _, value = token.partition("=")
        if key == CARDS_CMDLINE and value:
            return parse_cards(value)
    raise Refused(f"missing {CARDS_CMDLINE} on the guest kernel command line")


def size_mib(value):
    """A MiB size from a log line as float, or None when it is absent or not positive."""
    if not isinstance(value, str):
        return None
    number = float(value.replace(",", "."))
    return number if number > 0 else None


def expected_ordinals(count):
    return list(CARD_ORDINALS[count])


def check_model(rc, stdout, stderr, bdf, expected=None, staged=None):
    """Check one llama run.

    `expected` is the CUDA device set the command line selected, `staged` the PCI
    addresses that plan passed through. A `staged` tuple is `(card, bdf, cuda)`, so
    a log that states the PCI address can be tied to the card that owns it. The
    single-card call sites keep working with neither argument.
    """
    if rc != 0:
        raise Refused(f"llama-completion returned {rc}")
    if stdout.rstrip("\r\n") != EXPECTED_COMPLETION:
        raise Refused("completion differs from the eight-token stock result")
    if re.search(r"(?m)^\d[\d.]+\s+[EF]\s|CUDA error|CUDA failure|CUDA out of memory",
                 stderr, re.IGNORECASE):
        raise Refused("error in llama-completion log")
    devices = list(DEVICE_LINE.finditer(stderr))
    if not devices:
        raise Refused("CUDA device or PCI BDF is missing or ambiguous")
    # PCI address per ordinal, when the log format states it at all.
    device_bdf = {}
    for found in devices:
        if found.group("bdf"):
            device_bdf.setdefault(found.group(1), found.group("bdf"))
    if staged:
        if not isinstance(staged[0], (list, tuple)):
            staged = [(None, address, None) for address in staged]
        known = {tuple(entry) for entry in staged}
        for ordinal, address in device_bdf.items():
            if not any(address == entry[1] and (entry[2] in (None, ordinal))
                       for entry in known):
                raise Refused(
                    f"llama reports PCI BDF {address} on {ordinal} outside the staged set "
                    f"{sorted(entry[1] for entry in known)}")
    else:
        # No staged card list: the log must still agree with the one address given.
        for ordinal, address in device_bdf.items():
            if address != bdf:
                raise Refused(f"llama reports PCI BDF {address} instead of {bdf}")
    reported = list(dict.fromkeys(found.group(1) for found in devices))
    # One line per device and pass: the sizing pass repeats the device line, so the
    # distinct ordinals are what llama was told to use, and they must be CUDA0..n-1.
    if reported != [f"CUDA{index}" for index in range(len(reported))]:
        raise Refused(f"llama used an unexpected CUDA device set: {reported}")
    if expected is None and staged and isinstance(staged[0], (list, tuple)):
        expected = [entry[2] for entry in staged if entry[2]]
    ordinals = list(expected) if expected else reported
    if reported != ordinals:
        raise Refused(
            f"llama worked on {reported}, but {ordinals} were staged and passed through")
    # The reference does a zero-allocation sizing pass before loading the model, so
    # the final allocation starts after the last device line llama printed.
    final = stderr[devices[-1].end():]
    generations = list(GENERATION.finditer(final))
    if len(generations) != 1 or len(re.findall(r"(?m)\bgenerate:", stderr)) != 1:
        raise Refused("expected one eight-token generation")
    load = final[:generations[0].start()]
    if re.findall(r"sampler seed:\s*(\d+)", final) != ["4294967295"] or not re.search(
        r"(?m)^[^\n]*\btop_k\s*=.*\btemp\s*=\s*0[.,]0+(?:\s|$|,)", final
    ):
        raise Refused("missing stock greedy sampler settings")
    offloaded = re.findall(r"offloaded (\d+/\d+) layers to GPU", load)
    if len(reported) == 1 and offloaded != ["7/7"]:
        raise Refused("final model load did not offload 7/7 layers")
    if not offloaded:
        raise Refused("final model load did not offload any layers to GPU")
    buffers = BUFFER.findall(load)
    if len(EVAL.findall(final[generations[0].end():])) != 1:
        # One line of timing for all seven post-prompt decode runs, and only one.
        raise Refused("missing timing for all seven post-prompt decode runs")
    if len(reported) == 1:
        if len(buffers) != 1 or buffers[0][0] != "CUDA0" or size_mib(buffers[0][1]) is None:
            raise Refused("final CUDA0 model buffer is absent, ambiguous or zero")
        return {
            "bdf": bdf, "layers": "7/7", "cuda_model_mib": buffers[0][1],
            "generated_tokens": 8,
            "devices": [{"cuda": "CUDA0", "bdf": bdf, "model_mib": buffers[0][1]}],
        }
    # Several cards. A run that worked on only one of the staged cards has to fail
    # here, not warn: the completion alone cannot tell the two apart.
    if not buffers:
        raise Refused("final model load reports no CUDA model buffer at all")
    for name, value in buffers:
        if size_mib(value) is None:
            raise Refused(f"model buffer on {name} is absent, ambiguous or zero")
    if len(buffers) == 1:
        # `llama` printed one summed model buffer for the whole split: the device
        # line above already proved every card was prepared, so record the total
        # against each card and keep the per-card number only when the log splits it.
        memory_by_device = {name: size_mib(buffers[0][1]) for name in ordinals}
    else:
        memory_by_device = {}
        for name, value in TENSOR_SPLIT.findall(load):
            size = size_mib(value)
            if size is not None:
                memory_by_device[name] = max(memory_by_device.get(name, 0.0), size)
        for name, value in buffers:
            if name not in ordinals:
                raise Refused(f"llama reports a model buffer on unstaged device {name}")
            memory_by_device.setdefault(name, size_mib(value))
    missing = [name for name in ordinals if not memory_by_device.get(name)]
    if missing:
        raise Refused(
            "no per-card memory evidence that these staged cards took part: "
            + ", ".join(missing))
    return {
        "bdf": bdf, "layers": offloaded[-1], "cuda_model_mib": buffers[-1][1],
        "generated_tokens": 8,
        "devices": [{"cuda": name, "bdf": device_bdf.get(name, bdf),
                     "model_mib": f"{memory_by_device[name]:.2f}".replace(".", ",")}
                    for name in ordinals],
    }


def check_cuda(rc, stdout):
    if rc:
        raise Refused(f"CUDA smoke returned {rc}")
    events = [json.loads(line) for line in stdout.splitlines()]
    if events != [{"call": name, "status": 0} for name in CUDA_CALLS]:
        raise Refused("CUDA smoke is missing calls, readback or successful cleanup")


def cuda_ordinals(bdfs, count=None):
    """Run only in the short-lived identity worker, never in offline checks.

    Returns the libcuda ordinal of every requested guest BDF, in the order asked.
    With a mask active `count` is how many devices libcuda now sees, so the result
    is the position of each card inside CUDA_VISIBLE_DEVICES.
    """
    cuda = ctypes.CDLL("libcuda.so.1")
    total = ctypes.c_int()
    if cuda.cuInit(0) or cuda.cuDeviceGetCount(ctypes.byref(total)):
        raise Refused("CUDA enumeration failed")
    if count is not None and total.value != count:
        raise Refused(f"CUDA mask exposes {total.value} device(s), expected {count}")
    found = {}
    for ordinal in range(total.value):
        device = ctypes.c_int()
        address = ctypes.create_string_buffer(32)
        if cuda.cuDeviceGet(ctypes.byref(device), ordinal) or cuda.cuDeviceGetPCIBusId(
            address, len(address), device
        ):
            raise Refused("CUDA PCI identity query failed")
        found.setdefault(address.value.decode("ascii").lower(), ordinal)
    ordinals = []
    for bdf in bdfs:
        if bdf not in found:
            raise Refused(f"no CUDA device reports PCI bus ID {bdf}")
        ordinals.append(found[bdf])
    return ordinals


def discover_guest_cards(expected, root=None):
    """Map every expected card device ID to exactly one guest PCI function.

    Scans `root` (the guest `/sys/bus/pci/devices` by default) for the single NVIDIA
    function carrying the expected device ID. No guest bus address is assumed
    anywhere: a missing or ambiguous card refuses the run instead of silently
    reducing it to one card.
    """
    seen = {}
    for path in sorted((root or Path("/sys/bus/pci/devices")).iterdir()):
        try:
            vendor = (path / "vendor").read_text().strip()
            device = (path / "device").read_text().strip()
        except OSError:
            continue
        if vendor == "0x10de":
            seen.setdefault(device, []).append(path.name)
    resolved = {}
    for card, device_id in expected:
        matches = seen.get(device_id, [])
        if len(matches) != 1:
            raise Refused(
                f"{card} ({device_id}): expected exactly one guest PCI function with "
                f"that device ID, found {len(matches)}: {matches}")
        resolved[card] = matches[0]
    if len(set(resolved.values())) != len(resolved):
        raise Refused(f"two expected cards resolved to one guest PCI function: {resolved}")
    for card, bdf in resolved.items():
        if not BDF_RE.fullmatch(bdf):
            raise Refused(f"{card} resolved to a malformed PCI address: {bdf!r}")
    return resolved


def guest_cards(expected):
    """Discover the guest BDF of every expected card, or refuse loudly."""
    if GUEST_MARKER not in Path("/proc/cmdline").read_text().split():
        raise Refused(f"missing {GUEST_MARKER} guest marker")
    return discover_guest_cards(expected)


def cuda_progress(stdout):
    lines = stdout.splitlines()
    last = "none"
    for index, name in enumerate(CUDA_CALLS):
        if index == len(lines):
            return f"CUDA last successful call {last}; awaiting {name}"
        try:
            event = json.loads(lines[index])
        except ValueError:
            break
        if not isinstance(event, dict) or event.get("call") != name or type(event.get("status")) is not int:
            break
        if event["status"] != 0:
            return f"CUDA last successful call {last}; {name} returned {event['status']}"
        last = name
    return f"CUDA last successful call {last}"


def run_capture(command, env, timeout, directory, label):
    with (directory / (label + ".out")).open("w+b") as out, \
         (directory / (label + ".log")).open("w+b") as log:
        try:
            rc = subprocess.run(command, env=env, stdin=subprocess.DEVNULL,
                                stdout=out, stderr=log, timeout=timeout).returncode
        except subprocess.TimeoutExpired as exc:
            reason = f"{label} timed out after {timeout} seconds"
            if label == "cuda":
                out.seek(0)
                reason += "; " + cuda_progress(out.read(8192).decode("utf-8", errors="replace"))
            raise Refused(reason) from exc
        out.seek(0)
        log.seek(0)
        return rc, out.read().decode("utf-8"), log.read().decode("utf-8")


def model_command(binary, model, count=1):
    """One run over every visible card. `--device` names a single device, so it is
    passed only for the single-card plan; with more cards visible llama splits the
    layers itself, which is what the stock driver has always done."""
    command = [
        str(binary), "-m", str(model), "-p", "Once upon a time", "-n", "8",
        "-c", "64", "-b", "16", "-ub", "16", "-t", "2", "-fa", "off",
        "-ngl", "all", "--no-warmup", "-no-cnv", "--no-display-prompt",
        "--seed", "42", "--temp", "0", "--verbose",
    ]
    if count == 1:
        command += ["--device", "CUDA0"]
    return command


def perf_command(binary, model, count=1, tokens=64):
    """`model_command` with a longer decode, for a rate that is not seven samples wide.

    Every flag that decides the graph stays exactly as `model_command` sets it; only the
    generation window widens. The acceptance record still comes from the seven-run
    window above, so this second stage adds a measurement without changing a criterion.
    """
    command = model_command(binary, model, count)
    command[command.index("-n") + 1] = str(tokens)
    command[command.index("-c") + 1] = "128"
    return command


def _rate(runs, millis):
    """Tokens per second from llama's own run count and millisecond total."""
    if not runs or not millis or millis <= 0:
        return None
    return round(runs * 1000.0 / millis, 3)


def perf_summary(log):
    """llama's own stage timers from one verbose log.

    The numbers are llama's wall-clock `common_perf_print` lines, not a stopwatch around
    the process, so the model load, the shell and the serial console stay out of them. A
    stage that did not run is reported as None instead of being guessed: an absent timer
    must not read as a fast one.
    """
    load = LOAD_PERF.search(log)
    prompt = PROMPT_PERF.search(log)
    decode = DECODE_PERF.search(log)
    summary = {
        "load_ms": float(load.group(1).replace(",", ".")) if load else None,
        "prompt_ms": float(prompt.group(1).replace(",", ".")) if prompt else None,
        "prompt_tokens": int(prompt.group(2)) if prompt else None,
        "decode_ms": float(decode.group(1).replace(",", ".")) if decode else None,
        "decode_runs": int(decode.group(2)) if decode else None,
    }
    summary["prompt_tok_s"] = _rate(summary["prompt_tokens"], summary["prompt_ms"])
    summary["decode_tok_s"] = _rate(summary["decode_runs"], summary["decode_ms"])
    return summary


def run_guest(args):
    # The namespace launcher passes the staged cards as plain names, one argv each.
    expected = staged_cards(args.cards)
    count = len(expected)
    ordinals = expected_ordinals(count)
    bdfs = guest_cards(expected)
    for name, digest in ARTIFACT_SHA256.items():
        with getattr(args, name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise Refused(f"unexpected SHA-256 for {name}")
    env = os.environ.copy()
    # Do not let an inherited mask or LLAMA_ARG_* options change the workload.
    env.pop("CUDA_VISIBLE_DEVICES", None)
    for name in list(env):
        if name.startswith("LLAMA_ARG_"):
            del env[name]
    env.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", LC_ALL="C")
    args.output.mkdir()
    worker = [sys.executable, str(Path(__file__).resolve()), "_identity"]
    worker += [bdfs[card] for card, _ in expected]
    rc, found, _ = run_capture(worker, env, identity_timeout_seconds(), args.output, "identity")
    selected = found.strip().split(",")
    if rc or len(selected) != count or not all(part.isdigit() for part in selected):
        raise Refused("could not select a CUDA ordinal for every guest BDF")
    # Every staged ordinal goes in, in the order the cards were staged, so llama
    # sees CUDA0..CUDA<n-1> over exactly the staged cards.
    env["CUDA_VISIBLE_DEVICES"] = ",".join(selected)
    rc, visible, _ = run_capture(worker + ["--single"], env, 15, args.output, "selected")
    if rc or visible.strip() != ",".join(str(index) for index in range(count)):
        raise Refused("the visible CUDA ordinal set is not the staged card set in order")
    rc, out, _ = run_capture([sys.executable, str(args.cuda_smoke.resolve())],
                             env, 15, args.output, "cuda")
    try:
        check_cuda(rc, out)
    except (Refused, ValueError) as error:
        raise Refused(f"{error}; {cuda_progress(out)}") from error
    clock = None
    if args.clock_probe is not None:
        crc, cout, clog = run_capture([sys.executable, str(args.clock_probe.resolve())],
                                      env, clock_timeout_seconds(), args.output, "clock")
        (args.output / "clock-command.json").write_text(
            json.dumps({"argv": [sys.executable, str(args.clock_probe.resolve())],
                        "returncode": crc}))
        marker = [line for line in clog.splitlines() if line.startswith("CLOCK_PROBE ")]
        if crc or len(marker) != 1:
            # A probe that could not take its readings is reported as absent, never as a
            # zero clock: an unread frequency must not read as a slow one.
            clock = {"error": f"probe rc={crc}", "log": clog[-400:]}
        else:
            clock = json.loads(marker[0][len("CLOCK_PROBE "):])
    binary = args.llama.resolve()
    env["LD_LIBRARY_PATH"] = str(binary.parent) + (
        ":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else ""
    )
    command = model_command(binary, args.model.resolve(), count)
    rc, out, log = run_capture(command, env, model_timeout_seconds(), args.output, "model")
    (args.output / "model-command.json").write_text(json.dumps({"argv": command, "returncode": rc}))
    evidence = check_model(
        rc, out, log, bdfs[expected[0][0]], ordinals,
        [(card, bdfs[card], ordinal) for (card, _), ordinal in zip(expected, ordinals)],
    )
    card_devices = [
        {"card": card, "device_id": device_id, "bdf": bdfs[card], "cuda": ordinal,
         "model_mib": next(device["model_mib"] for device in evidence["devices"]
                           if device["cuda"] == ordinal)}
        for (card, device_id), ordinal in zip(expected, ordinals)
    ]
    # Throughput is read from llama's own stage timers in two windows of the same
    # workload: the seven-run window the acceptance criteria pin, and a wider one staged
    # on request. A stopwatch around the process would measure the model load, the shell
    # and the serial console instead of the cards.
    perf = {"stage": "acceptance", "requested_tokens": 8, **perf_summary(log)}
    if cmdline_value("pascal_perf_stage", "") == "1":
        try:
            tokens = int(cmdline_value("pascal_perf_tokens", "64"))
        except ValueError:
            raise Refused("pascal_perf_tokens is not an integer")
        if tokens < 8:
            raise Refused("pascal_perf_tokens is too small to time")
        pcommand = perf_command(binary, args.model.resolve(), count, tokens)
        prc, _, plog = run_capture(pcommand, env, model_timeout_seconds(), args.output, "perf")
        (args.output / "perf-command.json").write_text(
            json.dumps({"argv": pcommand, "returncode": prc}))
        perf = {"stage": "extended", "requested_tokens": tokens, **perf_summary(plog)}
        if prc or perf["decode_tok_s"] is None:
            raise Refused(f"the timed decode stage did not complete (rc={prc})")
    # stderr, not stdout: the outer guest parses this process's whole stdout as one JSON
    # record, so a marker on stdout would make that record unparseable. The perf data also
    # rides in the record itself, under "perf".
    print("PASCAL_PARITY_PERF " + json.dumps(perf, separators=(",", ":")),
          file=sys.stderr, flush=True)
    if clock is not None:
        print("PASCAL_PARITY_CLOCK " + json.dumps(clock, separators=(",", ":")),
              file=sys.stderr, flush=True)
    return {
        "card": expected[0][0], "cards": [card for card, _ in expected],
        "bdf": bdfs[expected[0][0]], "card_devices": card_devices,
        "cuda_ordinals": ordinals, "cuda_visible_devices": env["CUDA_VISIBLE_DEVICES"],
        "perf": perf, "clock": clock,
        **evidence,
    }


def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    identity = sub.add_parser("_identity")
    identity.add_argument("bdf", nargs="+")
    identity.add_argument("--single", action="store_true")
    run = sub.add_parser("run")
    run.add_argument("cards", nargs="+", choices=list(CARDS))
    for option in ("llama", "model", "cuda-smoke", "output"):
        run.add_argument("--" + option, type=Path, required=True)
    run.add_argument("--clock-probe", type=Path,
                     help="optional guest clock/bandwidth probe, run between the CUDA "
                          "smoke and the model stage and reported beside them")
    check = sub.add_parser("check")
    check.add_argument("cards", nargs="+", choices=list(CARDS))
    check.add_argument("--stdout", type=Path, required=True)
    check.add_argument("--stderr", type=Path, required=True)
    check.add_argument("--returncode", type=int, required=True)
    check.add_argument("--bdf", nargs="+", default=[])
    check.add_argument("--expect-devices", default="",
                       help="the CUDA devices the command line selected, e.g. CUDA0,CUDA1")
    args = parser.parse_args(argv)
    try:
        if args.action == "_identity":
            if GUEST_MARKER not in Path("/proc/cmdline").read_text().split():
                raise Refused("missing guest marker")
            if not all(BDF_RE.fullmatch(entry) for entry in args.bdf):
                raise Refused("bad guest PCI BDF in the identity request")
            print(",".join(str(ordinal) for ordinal in cuda_ordinals(
                args.bdf, len(args.bdf) if args.single else None)))
            return 0
        if args.action == "check":
            # The guest bus address is only known to the guest that ran the log, so
            # every card has to bring its own; there is no card table to fall back on.
            resolved = {}
            for card, bdf in zip(args.cards, args.bdf):
                if not BDF_RE.fullmatch(bdf):
                    raise Refused(f"bad guest PCI BDF for {card}: {bdf!r}")
                resolved[card] = bdf
            missing = [card for card in args.cards if card not in resolved]
            if missing:
                raise Refused("no guest PCI address given for: " + ", ".join(missing))
            expected = ([name for name in args.expect_devices.split(",") if name]
                        or expected_ordinals(len(args.cards)))
            result = check_model(
                args.returncode, args.stdout.read_text(), args.stderr.read_text(),
                resolved[args.cards[0]], expected,
            )
            result["card_devices"] = [
                {"card": card, "device_id": CARDS[card], "bdf": resolved[card],
                 "cuda": name}
                for card, name in zip(args.cards, expected)
            ]
        else:
            result = run_guest(args)
    except (Refused, OSError, ValueError, subprocess.SubprocessError) as error:
        print(json.dumps({"passed": False, "error": str(error)}))
        return 1
    print(json.dumps({"passed": True, **result}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
