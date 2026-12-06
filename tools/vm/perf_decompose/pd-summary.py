#!/usr/bin/env python3
"""Read the perf-decomposition probe output from both sides and print the tables.

  pd-summary.py ours=<serial.log|marker.json> stock=<file> [...]

Every input is either a guest `serial.log` (the probe JSON rides in the
`PASCAL_PARITY_CLOCK ` line) or a stock marker file (`CLOCK_PROBE ` line), so both
sides are read by the same reader and printed with the same labels.
"""
from __future__ import annotations

import json
import re
import sys

MARKERS = ("PASCAL_PARITY_CLOCK ", "CLOCK_PROBE ")


def load(path):
    with open(path, "rb") as stream:
        raw = stream.read().decode("utf-8", errors="replace").replace("\x00", "")
    stripped = raw.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        # A marker file with the prefix already stripped: still the same object.
        return json.loads(stripped)
    best = None
    for line in raw.splitlines():
        for marker in MARKERS:
            if line.startswith(marker):
                candidate = line[len(marker):]
                try:
                    payload = json.loads(candidate)
                except ValueError:
                    continue
                # The guest also prints the same object inside its RESULT line; the
                # dedicated marker is the canonical one, so keep the first.
                if best is None:
                    best = payload
    if best is None:
        raise SystemExit(f"no probe marker in {path}")
    return best


def dig(data, path, default=None):
    node = data
    for part in path.split("."):
        if isinstance(node, dict) and part in node:
            node = node[part]
        elif isinstance(node, list) and part.lstrip("-").isdigit():
            index = int(part)
            if index < len(node):
                node = node[index]
            else:
                return default
        else:
            return default
    return node


def guest_perf(path):
    """The harness's PASCAL_PARITY_PERF line, for the decode numbers."""
    try:
        with open(path, "rb") as stream:
            raw = stream.read().decode("utf-8", errors="replace")
    except OSError:
        return {}
    for line in raw.splitlines():
        if line.startswith("PASCAL_PARITY_PERF "):
            try:
                return json.loads(line[len("PASCAL_PARITY_PERF "):])
            except ValueError:
                return {}
    return {}


ROWS = [
    ("device.name", "device.name"),
    ("device.bdf", "device.bdf"),
    ("attr.bus_width_bits", "devices.0.attributes.GLOBAL_MEMORY_BUS_WIDTH_BITS"),
    ("attr.l2_cache_bytes", "devices.0.attributes.L2_CACHE_SIZE_BYTES"),
    ("attr.mclk_khz", "devices.0.attributes.MEMORY_CLOCK_RATE_KHZ"),
    ("attr.clock_rate_khz", "devices.0.attributes.CLOCK_RATE_KHZ"),
    ("attr.sm_count", "devices.0.attributes.MULTIPROCESSOR_COUNT"),
    ("ptx.jit_ok", "devices.0.metrics.ptx_jit.jit_ok"),
    ("ptx.target", "devices.0.metrics.target"),
    ("launch.nop.enqueue_ns", "devices.0.metrics.launch.nop_1x1_b32.enqueue_ns_per_launch"),
    ("launch.nop.wall_ns", "devices.0.metrics.launch.nop_1x1_b32.wall_ns_per_launch"),
    ("launch.nop.wall_kern_s", "devices.0.metrics.launch.nop_1x1_b32.wall_kernels_per_s"),
    ("launch.nop.event_ns", "devices.0.metrics.launch.nop_1x1_b32.event_busy_ns_per_launch"),
    ("launch.nop.event_kern_s", "devices.0.metrics.launch.nop_1x1_b32.event_kernels_per_s"),
    ("launch.nop.round_trip_p50", "devices.0.metrics.launch.nop_1x1_b32.round_trip_ns.p50"),
    ("launch.wide.enqueue_ns", "devices.0.metrics.launch.nop_256x1_b256.enqueue_ns_per_launch"),
    ("launch.wide.wall_ns", "devices.0.metrics.launch.nop_256x1_b256.wall_ns_per_launch"),
    ("launch.wide.event_ns", "devices.0.metrics.launch.nop_256x1_b256.event_busy_ns_per_launch"),
    ("call.launch_p50", "devices.0.metrics.call_costs.cuLaunchKernel_enqueue.p50"),
    ("call.launch_mean", "devices.0.metrics.call_costs.cuLaunchKernel_enqueue.mean"),
    ("call.eventquery_p50", "devices.0.metrics.call_costs.cuEventQuery_completed.p50"),
    ("call.pythonloop_p50", "devices.0.metrics.call_costs.python_loop.p50"),
    ("sync.stream_idle_p50", "devices.0.metrics.sync.cuStreamSynchronize_idle.p50"),
    ("sync.ctx_idle_p50", "devices.0.metrics.sync.cuCtxSynchronize_idle.p50"),
    ("sync.eventrec_p50", "devices.0.metrics.sync.cuEventRecord.p50"),
    ("sync.eventrec_sync_p50", "devices.0.metrics.sync.cuEventRecord_plus_sync.p50"),
    ("sync.launch_stream_sync_p50", "devices.0.metrics.sync.launch_plus_stream_sync.p50"),
    ("sync.launch_event_sync_p50", "devices.0.metrics.sync.launch_plus_event_sync.p50"),
    ("sync.launch_query_poll_p50", "devices.0.metrics.sync.launch_plus_query_poll.p50"),
    ("bw.copy_engine_gbs", "devices.0.metrics.bandwidth.268435456.copy_engine_dtod_gbs"),
    ("bw.memset_d32_gbs", "devices.0.metrics.bandwidth.268435456.memset_d32_write_gbs"),
    ("bw.kernel_copy_gbs", "devices.0.metrics.bandwidth.268435456.kernel_copy_gbs"),
    ("xfer.4k.h2d_p50", "devices.0.metrics.transfers.4096.h2d_pageable.p50"),
    ("xfer.4k.d2h_p50", "devices.0.metrics.transfers.4096.d2h_pageable.p50"),
    ("xfer.4k.round_p50", "devices.0.metrics.transfers.4096.round_trip_pageable.p50"),
    ("xfer.1m.h2d_p50", "devices.0.metrics.transfers.1048576.h2d_pageable.p50"),
    ("xfer.1m.d2h_p50", "devices.0.metrics.transfers.1048576.d2h_pageable.p50"),
    ("xfer.1m.round_p50", "devices.0.metrics.transfers.1048576.round_trip_pageable.p50"),
    ("token.wall_us", "devices.0.metrics.token_model.wall_us_per_token"),
    ("token.busy_us", "devices.0.metrics.token_model.device_busy_us_per_token"),
    ("token.gap_us", "devices.0.metrics.token_model.device_gap_us_per_token"),
    ("token.idle_frac", "devices.0.metrics.token_model.device_idle_fraction"),
    ("token.busy_ns_per_kernel", "devices.0.metrics.token_model.device_busy_ns_per_kernel"),
    ("token.sync_each_p50", "devices.0.metrics.token_model_sync_each.iteration_ns.p50"),
    ("slope.us_per_kernel", "devices.0.metrics.launch_slope.us_per_kernel"),
    ("slope.fixed_us", "devices.0.metrics.launch_slope.fixed_us"),
    ("slope.median_us", "devices.0.metrics.launch_slope.median_us"),
    ("clock.idle.gpc_mhz", "devices.0.metrics.nafll_idle.gpc_mhz"),
    ("clock.idle.gpc_raw", "devices.0.metrics.nafll_idle.gpc_raw"),
    ("clock.idle.xbar_mhz", "devices.0.metrics.nafll_idle.xbar_mhz"),
    ("clock.idle.sys_mhz", "devices.0.metrics.nafll_idle.sys_mhz"),
    ("clock.load.gpc_mhz", "devices.0.metrics.nafll_under_load.gpc_mhz"),
    ("clock.load.gpc_raw", "devices.0.metrics.nafll_under_load.gpc_raw"),
    ("flops.gflops_median", "devices.0.metrics.compute_read.flops.gflops_median"),
    ("flops.ms_median", "devices.0.metrics.compute_read.flops.ms_median"),
    ("flops.gflops_best", "devices.0.metrics.compute_read.flops.gflops_best"),
    ("read.gbs", "devices.0.metrics.compute_read.read.read_gbs"),
    ("read.device_ms", "devices.0.metrics.compute_read.read.device_ms"),
    ("graph.capture_p50", "devices.0.metrics.graphs.capture_ns.p50"),
    ("graph.instantiate_ns", "devices.0.metrics.graphs.instantiate_ns"),
    ("graph.launch_p50", "devices.0.metrics.graphs.graph_launch_ns.p50"),
    ("graph.exec_us_per_launch", "devices.0.metrics.graphs.graph_exec_device_us_per_launch"),
    ("llama.decode_ms", "llama.decode_ms"),
    ("llama.decode_runs", "llama.decode_runs"),
    ("llama.decode_tok_s", "llama.decode_tok_s"),
    ("llama.ms_per_token", "llama.decode_ms_per_token"),
    ("llama.ns_per_token", "llama.decode_ns_per_token"),
    ("llama.graph_nodes", "llama.graph_nodes.distinct"),
    ("llama.load_ms", "llama.load_ms"),
    ("llama.nograph_ms_per_token", "llama.no_graphs.decode_ms_per_token"),
    ("llama.nograph_tok_s", "llama.no_graphs.decode_tok_s"),
    ("strace.ioctl_calls", "llama.strace_census.calls_total"),
    ("strace.ioctl_seconds", "llama.strace_census.seconds_total"),
    ("strace.ioctls_per_token", "llama.strace_census.ioctls_per_decoded_token"),
    ("strace.ms_per_token", "llama.strace_census.seconds_per_decoded_token_ms"),
    ("rm.fb.bus_width", "rm.stock_sequence./dev/nvidia0.fb_get_info_v2.entries.BUS_WIDTH"),
    ("rm.fb.l2_bytes", "rm.stock_sequence./dev/nvidia0.fb_get_info_v2.entries.L2CACHE_SIZE"),
    ("rm.fb.fbp_count", "rm.stock_sequence./dev/nvidia0.fb_get_info_v2.entries.FBP_COUNT"),
    ("rm.fb.ltc_count", "rm.stock_sequence./dev/nvidia0.fb_get_info_v2.entries.LTC_COUNT"),
    ("rm.fb.lts_count", "rm.stock_sequence./dev/nvidia0.fb_get_info_v2.entries.LTS_COUNT"),
    ("rm.pstate_max.gpc_khz", "rm.stock_sequence./dev/nvidia0.pstate_max.gpc_khz"),
    ("rm.pstate_max.mclk_khz", "rm.stock_sequence./dev/nvidia0.pstate_max.mclk_khz"),
    ("rm.client_as_object.fb_bus_width",
     "rm.client_as_object.fb_get_info_v2.entries.BUS_WIDTH"),
]


def main(argv):
    sides = []
    for argument in argv:
        if "=" not in argument:
            raise SystemExit("arguments are label=path")
        label, path = argument.split("=", 1)
        data = load(path)
        sides.append((label, data, guest_perf(path)))
    width = max(len(row[0]) for row in ROWS) + 2
    header = "metric".ljust(width) + "".join(label.rjust(22) for label, _, _ in sides)
    print(header)
    print("-" * len(header))
    for label, path in ROWS:
        cells = []
        for _, data, _perf in sides:
            value = dig(data, path)
            cells.append("." if value is None else str(value))
        print(label.ljust(width) + "".join(cell.rjust(22) for cell in cells))
    print()
    for label, data, perf in sides:
        print(f"--- {label}: perf stage {json.dumps(perf, sort_keys=True)}")
        top = dig(data, "llama.strace_per_request.top") or []
        for item in top[:8]:
            print("    strace top:", json.dumps(item))
        print("    rm error:", dig(data, "rm.error"),
              "| probe error:", dig(data, "error"),
              "| llama error:", dig(data, "llama.error"))


if __name__ == "__main__":
    main(sys.argv[1:])
