# Perf decomposition for the Pascal line (`perf-decompose` branch)

This directory holds the measurement harness the perf-decomposition pass used to
answer *where* the 1.6x decode gap against the stock driver lives, and *how* the
upstream #633 geometry controls answer on the two cards in this stand (P100
`10de:15f8`, P104-100 `10de:1b87`).

Nothing here changes the driver: the branch is `ed038cc3` (the published
`fork/pascal-p100-p104` tip at the time of the pass) plus one guest command line
option and one log echo, both additive and both off unless asked for.

## Files

| File | What it is |
|---|---|
| `pd_probe.py` | the probe: launch/synchronisation/transfer/clock/graph measurements, an FMA-clock and a read-bandwidth kernel loaded as PTX through the driver's own JIT, llama's decode with and without CUDA graphs, an `strace` ioctl census, and the two RM controls the acceptance needs |
| `pd-run.sh` | stage and launch one guest run of our line through `tools/vm/prepare_pascal_runtime.py`, with the probe on the `--clock-probe` slot |
| `pd-stock.sh` | the same probe on the host under stock 580.196.07, with the card moved off vfio-pci and put back |
| `pd-summary.py` | read every probe object (guest serial log or stock marker file) into one labelled table |
| `pd-compare.py` | ours-vs-stock ratio table for one card |

## Why the probe travels as the clock probe

`prepare_pascal_runtime.py --clock-probe PATH` stages a file as `bin/clock_probe.py`
and the inner stage runs it inside the namespace launcher, next to the CUDA smoke,
with a budget of its own (`--clock-timeout`, default 120 s) and with its stderr
captured. One `CLOCK_PROBE {json}` line is what the harness parses, so the probe
prints exactly one; every finished stage is also echoed as `PD_STAGE <name> <json>`
so a probe that dies before the marker still leaves its numbers in the serial log.

Both sides run the same file against the same `libcuda.so` (the guest shares the
host's `/usr` through 9p), so a difference between the two runs is a difference of
the kernel-side driver, not of the userspace CUDA library.

## The measurements, and what each one is for

* **launch throughput and cost** (`launch`, `launch_slope`, `call_costs`, `sync`) —
  host enqueue per launch, wall clock per launch, CUDA-event time per launch, full
  round trip, and the marginal device cost of one more kernel from a linear fit over
  batch sizes 1..512. This separates "the driver is slow to accept a launch" from
  "the device is slow to run one".
* **a synthetic token** (`token_model`) — 200 launches on one stream, with events
  around the whole batch, so the busy and idle parts of a token boundary are
  separate numbers. Its clock state matters: the stage runs directly after the
  launch loops, and the NAFLL word is read immediately before and after it, because
  an idle P100 falls back to 405 MHz and a 5 ms batch cannot climb out again.
* **CUDA graphs** (`graphs`, and llama's `GGML_CUDA_DISABLE_GRAPHS` pair) — llama's
  decode replays one CUDA graph per token (`graphs reused = 62` in its own log), so
  the graph launch/instantiate cost is on the token path, and the difference between
  llama with and without graphs is `kernels per token` times the per-launch cost,
  measured on a real token rather than a synthetic loop.
* **SM clock and memory** (`compute_and_read`, `bandwidth`, `nafll_*`) — an FMA loop
  (pure SM issue, so its rate is the SM clock), a read-only kernel, a kernel copy, a
  driver memset, and the copy engine, next to the card's own NAFLL word read out of
  BAR0. GP100's NAFLL decodes as a frequency; GP104's does not (see the clock-parity
  report), so for GP104 only the raw word is recorded.
* **transfers** (`transfers`) — 4 KiB and 1 MiB H2D/D2H, pageable and pinned.
* **acceptance** (`rm`, and the CUDA attributes) — `NV2080_CTRL_CMD_FB_GET_INFO_V2`
  (`0x2080_1303`) indices 0x0b/0x0d/0x19/0x1a/0x1b/0x22/0x23 and
  `NV2080_CTRL_CMD_PERF_GET_VIRTUAL_PSTATE_INFO` (`0x2080_a026`), through the stock
  object sequence (root client, device `0x0080`, subdevice `0x2080`), plus what CUDA
  itself reports for bus width, L2 size, memory clock and core clock.

## Running it

```sh
# our line, guest, one card
sh pd-run.sh p100 gp100 launch      # -> /tmp/pd-p100, probe JSON in serial.log

# stock, host, both CUDA ordinals
sh pd-stock.sh OUTDIR               # binds 580.196.07, restores vfio-pci on exit

# tables
python3 pd-summary.py ours=/tmp/pd-p100/serial.log stock=OUTDIR/pd-stock-cuda0.marker.json
python3 pd-compare.py ours.json stock.json
```
