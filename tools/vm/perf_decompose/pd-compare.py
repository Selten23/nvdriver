#!/usr/bin/env python3
"""Side-by-side ratio table for two probe results (ours vs stock).

  pd-compare.py OURS.json STOCK.json [--label NAME]

Reads the probe JSON directly (guest serial logs and stock marker files both carry
the same object), so the same key list serves both sides.
"""
from __future__ import annotations

import json
import sys

KEYS = [
    ("decode ms/token", "llama.decode_ms_per_token"),
    ("decode tok/s", "llama.decode_tok_s"),
    ("decode ms/token, no CUDA graphs", "llama.no_graphs.decode_ms_per_token"),
    ("decode tok/s, no CUDA graphs", "llama.no_graphs.decode_tok_s"),
    ("llama graph nodes", "llama.graph_nodes.distinct"),
    ("llama ioctls per token", "llama.strace_census.ioctls_per_decoded_token"),
    ("clock GPC idle, MHz", "devices.0.metrics.nafll_idle.gpc_mhz"),
    ("clock GPC before token, MHz", "devices.0.metrics.nafll_before_token.gpc_mhz"),
    ("clock GPC after token, MHz", "devices.0.metrics.nafll_after_token.gpc_mhz"),
    ("clock GPC under load, MHz", "devices.0.metrics.nafll_under_load.gpc_mhz"),
    ("clock xbar idle, MHz", "devices.0.metrics.nafll_idle.xbar_mhz"),
    ("clock sys idle, MHz", "devices.0.metrics.nafll_idle.sys_mhz"),
    ("flops GFLOPS median", "devices.0.metrics.compute_read.flops.gflops_median"),
    ("flops GFLOPS best", "devices.0.metrics.compute_read.flops.gflops_best"),
    ("flops ms median", "devices.0.metrics.compute_read.flops.ms_median"),
    ("read-only GB/s", "devices.0.metrics.compute_read.read.read_gbs"),
    ("kernel copy GB/s", "devices.0.metrics.bandwidth.268435456.kernel_copy_gbs"),
    ("memset d32 write GB/s", "devices.0.metrics.bandwidth.268435456.memset_d32_write_gbs"),
    ("copy engine DtoD GB/s", "devices.0.metrics.bandwidth.268435456.copy_engine_dtod_gbs"),
    ("launch enqueue ns", "devices.0.metrics.launch.nop_1x1_b32.enqueue_ns_per_launch"),
    ("launch wall kernels/s", "devices.0.metrics.launch.nop_1x1_b32.wall_kernels_per_s"),
    ("launch event ns", "devices.0.metrics.launch.nop_1x1_b32.event_busy_ns_per_launch"),
    ("launch round trip ns p50", "devices.0.metrics.launch.nop_1x1_b32.round_trip_ns.p50"),
    ("launch slope us/kernel", "devices.0.metrics.launch_slope.us_per_kernel"),
    ("launch slope fixed us", "devices.0.metrics.launch_slope.fixed_us"),
    ("cuLaunchKernel ns p50", "devices.0.metrics.call_costs.cuLaunchKernel_enqueue.p50"),
    ("sync stream idle ns p50", "devices.0.metrics.sync.cuStreamSynchronize_nondefault_idle.p50"),
    ("launch+stream sync ns p50", "devices.0.metrics.sync.launch_plus_stream_sync.p50"),
    ("launch+event sync ns p50", "devices.0.metrics.sync.launch_plus_event_sync.p50"),
    ("token 200 kernels us", "devices.0.metrics.token_model.wall_us_per_token"),
    ("token ns/kernel", "devices.0.metrics.token_model.wall_ns_per_kernel"),
    ("graph launch ns p50", "devices.0.metrics.graphs.graph_launch_ns.p50"),
    ("graph exec device us", "devices.0.metrics.graphs.graph_exec_device_us_per_launch"),
    ("graph instantiate ns", "devices.0.metrics.graphs.instantiate_ns"),
    ("4 KiB H2D ns p50", "devices.0.metrics.transfers.4096.h2d_pageable.p50"),
    ("4 KiB D2H ns p50", "devices.0.metrics.transfers.4096.d2h_pageable.p50"),
    ("1 MiB H2D ns p50", "devices.0.metrics.transfers.1048576.h2d_pageable.p50"),
    ("1 MiB D2H ns p50", "devices.0.metrics.transfers.1048576.d2h_pageable.p50"),
    ("CUDA attr bus width", "devices.0.attributes.GLOBAL_MEMORY_BUS_WIDTH_BITS"),
    ("CUDA attr L2 bytes", "devices.0.attributes.L2_CACHE_SIZE_BYTES"),
    ("CUDA attr mclk kHz", "devices.0.attributes.MEMORY_CLOCK_RATE_KHZ"),
    ("CUDA attr clock kHz", "devices.0.attributes.CLOCK_RATE_KHZ"),
]


def dig(data, path):
    node = data
    for part in path.split("."):
        if isinstance(node, dict) and part in node:
            node = node[part]
        elif isinstance(node, list) and part.isdigit() and int(part) < len(node):
            node = node[int(part)]
        else:
            return None
    return node


def main(argv):
    if len(argv) < 2:
        raise SystemExit(__doc__)
    ours = json.load(open(argv[0]))
    stock = json.load(open(argv[1]))
    print(f"{'metric':34} {'ours':>16} {'stock':>16} {'ours/stock':>11}")
    print("-" * 80)
    for label, path in KEYS:
        left, right = dig(ours, path), dig(stock, path)
        ratio = ""
        if isinstance(left, (int, float)) and isinstance(right, (int, float)) and right:
            ratio = f"{left / right:.3f}"
        print(f"{label:34} {str(left):>16} {str(right):>16} {ratio:>11}")


if __name__ == "__main__":
    main(sys.argv[1:])
