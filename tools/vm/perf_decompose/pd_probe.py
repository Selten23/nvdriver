#!/usr/bin/env python3
"""Perf decomposition probe for the Pascal P100/P104 driver work.

Runs unchanged in two places:

  * inside the Pascal guest, staged as `bin/clock_probe.py` by
    `tools/vm/prepare_pascal_runtime.py --clock-probe`, so that it runs inside the
    namespace launcher next to the CUDA smoke, under our `nvidia_rs` driver;
  * on the host under the stock 580.196.07 driver, with the cards moved back from
    vfio-pci.

Both sides use the same libcuda.so (the host's `/usr/lib/x86_64-linux-gnu/libcuda.so.1`
is bind-shared into the guest through 9p), so a difference between the two runs is a
difference of the kernel-side driver, not of the userspace CUDA library.

What it measures, all of it with numbers from the calls it actually makes:

  1. device attributes CUDA reports (bus width, L2 size, memory/core clock, SM count)
  2. kernel launch throughput: host enqueue cost per launch, wall clock per launch,
     CUDA-event measured device time per launch, and full round-trip per launch
  3. host cost of a single launch and of the calls around it
  4. stream/event/context synchronisation cost
  5. a memory-bound kernel (vector copy) next to the copy engine
  6. small H2D/D2H transfer latency (4 KiB, 1 MiB), pageable and pinned
  7. a synthetic token: K launches on one stream, events around the batch, so the
     busy and the idle part of a token boundary are separated
  8. stream capture / graph instantiate / graph launch cost
  9. llama's own decode (verbose, plus an ioctl census under strace) when the model
     and the binary are reachable
 10. the RM controls the acceptance of upstream #633 asks for: FB_GET_INFO_V2
     (0x2080_1303) and PERF_GET_VIRTUAL_PSTATE_INFO (0x2080_a026), on whichever
     object model the driver under test accepts

Prints exactly one stderr line, `CLOCK_PROBE {json}`: the harness parses that one
line, and it is the only output that must stay parseable.
"""
from __future__ import annotations

import argparse
import ctypes as c
import fcntl
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

MARKER = "CLOCK_PROBE "

CU_ATTR = {
    "MAX_THREADS_PER_BLOCK": 1,
    "CLOCK_RATE_KHZ": 13,
    "TEXTURE_ALIGNMENT": 14,
    "MULTIPROCESSOR_COUNT": 16,
    "INTEGRATED": 18,
    "CAN_MAP_HOST_MEMORY": 19,
    "CONCURRENT_KERNELS": 31,
    "MEMORY_CLOCK_RATE_KHZ": 36,
    "GLOBAL_MEMORY_BUS_WIDTH_BITS": 37,
    "L2_CACHE_SIZE_BYTES": 38,
    "MAX_THREADS_PER_MULTIPROCESSOR": 39,
    "ASYNC_ENGINE_COUNT": 40,
    "UNIFIED_ADDRESSING": 41,
    "MANAGED_MEMORY": 83,
    "COMPUTE_CAPABILITY_MAJOR": 75,
    "COMPUTE_CAPABILITY_MINOR": 76,
    "MEMORY_POOLS_SUPPORTED": 101,
}

PTX_ALL = """.version 6.0
.target {target}
.address_size 64
.visible .entry pd_nop()
{{
    ret;
}}
.visible .entry pd_copy(.param .u64 src, .param .u64 dst, .param .u64 n)
{{
    .reg .b32 %r<8>;
    .reg .b64 %rd<16>;
    .reg .pred %p<2>;
    ld.param.u64 %rd1, [src];
    ld.param.u64 %rd2, [dst];
    ld.param.u64 %rd3, [n];
    cvta.to.global.u64 %rd1, %rd1;
    cvta.to.global.u64 %rd2, %rd2;
    mov.u32 %r1, %tid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %ctaid.x;
    mad.lo.u32 %r4, %r3, %r2, %r1;
    mov.u32 %r5, %nctaid.x;
    mul.lo.u32 %r6, %r5, %r2;
    cvt.u64.u32 %rd4, %r4;
    cvt.u64.u32 %rd5, %r6;
$pd_loop:
    setp.ge.u64 %p1, %rd4, %rd3;
    @%p1 bra $pd_done;
    shl.b64 %rd6, %rd4, 2;
    add.u64 %rd7, %rd1, %rd6;
    add.u64 %rd8, %rd2, %rd6;
    ld.global.u32 %r7, [%rd7];
    st.global.u32 [%rd8], %r7;
    add.u64 %rd4, %rd4, %rd5;
    bra $pd_loop;
$pd_done:
    ret;
}}
.visible .entry pd_flops(.param .u64 out, .param .u32 iters)
{{
    .reg .b32 %r<8>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<4>;
    .reg .pred %p<2>;
    ld.param.u64 %rd1, [out];
    ld.param.u32 %r1, [iters];
    cvta.to.global.u64 %rd1, %rd1;
    mov.u32 %r2, %tid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %ctaid.x;
    mad.lo.u32 %r5, %r4, %r3, %r2;
    cvt.rn.f32.u32 %f1, %r5;
    mov.f32 %f2, 0f3F800001;
    mov.f32 %f3, 0f3F000000;
$pd_fl:
    setp.eq.u32 %p1, %r1, 0;
    @%p1 bra $pd_fldone;
    fma.rn.f32 %f1, %f1, %f2, %f3;
    add.u32 %r1, %r1, 0xffffffff;
    bra $pd_fl;
$pd_fldone:
    mul.wide.u32 %rd2, %r5, 4;
    add.u64 %rd3, %rd1, %rd2;
    st.global.f32 [%rd3], %f1;
    ret;
}}
.visible .entry pd_read(.param .u64 src, .param .u64 n, .param .u64 out)
{{
    .reg .b32 %r<10>;
    .reg .b64 %rd<10>;
    .reg .pred %p<2>;
    ld.param.u64 %rd1, [src];
    ld.param.u64 %rd2, [n];
    ld.param.u64 %rd3, [out];
    cvta.to.global.u64 %rd1, %rd1;
    cvta.to.global.u64 %rd3, %rd3;
    mov.u32 %r1, %tid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %ctaid.x;
    mad.lo.u32 %r4, %r3, %r2, %r1;
    mov.u32 %r5, %nctaid.x;
    mul.lo.u32 %r6, %r5, %r2;
    cvt.u64.u32 %rd4, %r4;
    cvt.u64.u32 %rd5, %r6;
    mov.u32 %r7, 0;
$pd_rl:
    setp.ge.u64 %p1, %rd4, %rd2;
    @%p1 bra $pd_rdone;
    shl.b64 %rd6, %rd4, 2;
    add.u64 %rd7, %rd1, %rd6;
    ld.global.u32 %r8, [%rd7];
    add.u32 %r7, %r7, %r8;
    add.u64 %rd4, %rd4, %rd5;
    bra $pd_rl;
$pd_rdone:
    setp.eq.u32 %p1, %r1, 0;
    @!%p1 bra $pd_rdskip;
    cvt.u64.u32 %rd8, %r3;
    shl.b64 %rd8, %rd8, 2;
    add.u64 %rd9, %rd3, %rd8;
    st.global.u32 [%rd9], %r7;
$pd_rdskip:
    ret;
}}
"""


def now_ns() -> int:
    return time.perf_counter_ns()


def stats(samples) -> dict:
    values = sorted(samples)
    count = len(values)
    if not count:
        return {"n": 0}
    return {
        "n": count,
        "min": values[0],
        "p50": values[count // 2],
        "p90": values[min(count - 1, int(count * 0.90))],
        "p99": values[min(count - 1, int(count * 0.99))],
        "max": values[-1],
        "mean": round(sum(values) / count, 1),
    }


def note(text: str) -> None:
    print("PD " + text, file=sys.stderr, flush=True)


# A crash in the probe must not take the measurements it already has with it: the
# marker line only exists if the process reaches the end, so every finished stage is
# also pushed to the kernel log, which is what the guest's serial console shows.
KMSG_PATHS = ("/dev/kmsg", "/dev/console", "/dev/ttyS0")


def emit(prefix: str, payload) -> None:
    """Record a finished stage where a crash cannot erase it.

    Two channels: the guest harness forwards `PD_STAGE ` lines from this process's
    stderr to the serial console, and the kernel log carries the same record when the
    private /dev of the namespace has one.
    """
    text = json.dumps(payload, separators=(",", ":"), default=str)
    try:
        print(f"PD_STAGE {prefix} {text[:20000]}", file=sys.stderr, flush=True)
    except (OSError, ValueError):
        pass
    chunk = 700
    for path in KMSG_PATHS:
        try:
            with open(path, "w") as stream:
                for index in range(0, len(text), chunk):
                    stream.write(f"PD_STAGE {prefix} {index // chunk} "
                                 f"{text[index:index + chunk]}\n")
            return
        except OSError:
            continue


def launch_with_args(cu: Cuda, fn, grid, block, stream, *values):
    """cuLaunchKernel with arguments: an array of pointers to the values.

    The driver reads `kernelParams[i]` as the address of argument *i*, so an array of
    u64 values passed as `void**` makes it dereference the value itself. That is what
    segfaulted this probe inside libcuda on the first memory-bound launch.
    """
    holders = [value if isinstance(value, c._SimpleCData) else c.c_uint64(value)
               for value in values]
    pointers = (c.c_void_p * len(holders))(
        *[c.cast(c.byref(holder), c.c_void_p) for holder in holders])
    return cu.lib.cuLaunchKernel(fn, *grid, *block, 0, stream, pointers, None)


# --------------------------------------------------------------------------- CUDA


class Cuda:
    """The libcuda entry points this probe uses, with explicit signatures."""

    def __init__(self) -> None:
        self.lib = c.CDLL("libcuda.so.1")
        lib = self.lib
        lib.cuInit.argtypes = [c.c_uint]
        lib.cuDeviceGetCount.argtypes = [c.POINTER(c.c_int)]
        lib.cuDeviceGet.argtypes = [c.POINTER(c.c_int), c.c_int]
        lib.cuDeviceGetName.argtypes = [c.c_char_p, c.c_int, c.c_int]
        lib.cuDeviceGetPCIBusId.argtypes = [c.c_char_p, c.c_int, c.c_int]
        lib.cuDeviceTotalMem_v2.argtypes = [c.POINTER(c.c_size_t), c.c_int]
        lib.cuDeviceGetAttribute.argtypes = [c.POINTER(c.c_int), c.c_int, c.c_int]
        lib.cuDevicePrimaryCtxRetain.argtypes = [c.POINTER(c.c_void_p), c.c_int]
        lib.cuDevicePrimaryCtxRelease_v2.argtypes = [c.c_int]
        lib.cuCtxSetCurrent.argtypes = [c.c_void_p]
        lib.cuCtxGetCurrent.argtypes = [c.POINTER(c.c_void_p)]
        lib.cuCtxSynchronize.argtypes = []
        lib.cuMemAlloc_v2.argtypes = [c.POINTER(c.c_uint64), c.c_size_t]
        lib.cuMemFree_v2.argtypes = [c.c_uint64]
        lib.cuMemAllocHost_v2.argtypes = [c.POINTER(c.c_void_p), c.c_size_t]
        lib.cuMemFreeHost.argtypes = [c.c_void_p]
        lib.cuMemsetD8_v2.argtypes = [c.c_uint64, c.c_ubyte, c.c_size_t]
        lib.cuMemsetD32_v2.argtypes = [c.c_uint64, c.c_uint, c.c_size_t]
        lib.cuMemcpyHtoD_v2.argtypes = [c.c_uint64, c.c_void_p, c.c_size_t]
        lib.cuMemcpyDtoH_v2.argtypes = [c.c_void_p, c.c_uint64, c.c_size_t]
        lib.cuMemcpyDtoD_v2.argtypes = [c.c_uint64, c.c_uint64, c.c_size_t]
        lib.cuMemcpyHtoDAsync_v2.argtypes = [c.c_uint64, c.c_void_p, c.c_size_t, c.c_void_p]
        lib.cuMemcpyDtoHAsync_v2.argtypes = [c.c_void_p, c.c_uint64, c.c_size_t, c.c_void_p]
        lib.cuStreamCreate.argtypes = [c.POINTER(c.c_void_p), c.c_uint]
        lib.cuStreamDestroy_v2.argtypes = [c.c_void_p]
        lib.cuStreamSynchronize.argtypes = [c.c_void_p]
        lib.cuStreamQuery.argtypes = [c.c_void_p]
        lib.cuStreamBeginCapture.argtypes = [c.c_void_p, c.c_int]
        lib.cuStreamEndCapture.argtypes = [c.c_void_p, c.POINTER(c.c_void_p)]
        lib.cuGraphLaunch.argtypes = [c.c_void_p, c.c_void_p]
        lib.cuGraphDestroy.argtypes = [c.c_void_p]
        lib.cuGraphExecDestroy.argtypes = [c.c_void_p]
        for name in ("cuGraphInstantiate_v2", "cuGraphInstantiateWithFlags"):
            if hasattr(lib, name):
                getattr(lib, name).argtypes = [c.POINTER(c.c_void_p), c.c_void_p,
                                               c.c_ulonglong]
        lib.cuEventCreate.argtypes = [c.POINTER(c.c_void_p), c.c_uint]
        lib.cuEventDestroy_v2.argtypes = [c.c_void_p]
        lib.cuEventRecord.argtypes = [c.c_void_p, c.c_void_p]
        lib.cuEventSynchronize.argtypes = [c.c_void_p]
        lib.cuEventQuery.argtypes = [c.c_void_p]
        lib.cuEventElapsedTime.argtypes = [c.POINTER(c.c_float), c.c_void_p, c.c_void_p]
        lib.cuModuleLoadDataEx.argtypes = [c.POINTER(c.c_void_p), c.c_char_p, c.c_uint,
                                           c.c_void_p, c.c_void_p]
        lib.cuModuleUnload.argtypes = [c.c_void_p]
        lib.cuModuleGetFunction.argtypes = [c.POINTER(c.c_void_p), c.c_void_p, c.c_char_p]
        lib.cuLaunchKernel.argtypes = [c.c_void_p, c.c_uint, c.c_uint, c.c_uint,
                                       c.c_uint, c.c_uint, c.c_uint, c.c_uint,
                                       c.c_void_p, c.c_void_p, c.c_void_p]
        lib.cuGetErrorName.argtypes = [c.c_int, c.POINTER(c.c_char_p)]

    def error_name(self, rc: int) -> str:
        name = c.c_char_p()
        try:
            if self.lib.cuGetErrorName(rc, c.byref(name)) == 0 and name.value:
                return name.value.decode()
        except Exception:  # noqa: BLE001 - diagnostics must never raise
            pass
        return f"CUresult={rc}"


def ptx_module(cu: Cuda, target: str) -> tuple:
    """Load our own PTX through the driver's JIT. Returns (module, info).

    Both entry points live in one image: a module that only carries `pd_nop` cannot
    answer `cuModuleGetFunction(pd_copy)`, which is how the first version of this
    probe lost the memory-bound kernel.
    """
    info = {"target": target, "attempts": []}
    for version in ("6.0", "6.4", "5.0"):
        text = PTX_ALL.format(target=target).replace(".version 6.0",
                                                     f".version {version}", 1)
        module = c.c_void_p()
        rc = cu.lib.cuModuleLoadDataEx(c.byref(module), text.encode(), 0, None, None)
        info["attempts"].append({"ptx_version": version, "rc": rc,
                                 "error": None if rc == 0 else cu.error_name(rc)})
        if rc == 0:
            info["jit_ok"] = True
            info["ptx_version"] = version
            return module, info
    info["jit_ok"] = False
    return None, info


def get_function(cu: Cuda, module, name: str):
    fn = c.c_void_p()
    rc = cu.lib.cuModuleGetFunction(c.byref(fn), module, name.encode())
    if rc:
        raise RuntimeError(f"cuModuleGetFunction({name}) {cu.error_name(rc)}")
    return fn


def new_event(cu: Cuda):
    ev = c.c_void_p()
    if cu.lib.cuEventCreate(c.byref(ev), 0):
        raise RuntimeError("cuEventCreate")
    return ev


def event_ms(cu: Cuda, start, end) -> float:
    value = c.c_float()
    if cu.lib.cuEventElapsedTime(c.byref(value), start, end):
        raise RuntimeError("cuEventElapsedTime")
    return value.value


# ------------------------------------------------------------------- measurement


def attrs_for(cu: Cuda, device: int) -> dict:
    found = {}
    for name, attr in CU_ATTR.items():
        value = c.c_int(-1)
        rc = cu.lib.cuDeviceGetAttribute(c.byref(value), attr, device)
        found[name] = value.value if rc == 0 else f"rc={rc}"
    return found


def device_identity(cu: Cuda, device: int) -> dict:
    entry = {"ordinal": device}
    name = c.create_string_buffer(128)
    if cu.lib.cuDeviceGetName(name, len(name), device) == 0:
        entry["name"] = name.value.decode("ascii", "replace")
    bdf = c.create_string_buffer(32)
    if cu.lib.cuDeviceGetPCIBusId(bdf, len(bdf), device) == 0:
        entry["bdf"] = bdf.value.decode("ascii", "replace").lower()
    total = c.c_size_t()
    if cu.lib.cuDeviceTotalMem_v2(c.byref(total), device) == 0:
        entry["total_memory_mib"] = round(total.value / (1 << 20), 1)
    entry["attributes"] = attrs_for(cu, device)
    return entry


def launch_metrics(cu: Cuda, fn, grid, block, batch: int, round_trips: int) -> dict:
    lib = cu.lib
    lib.cuStreamSynchronize(None)
    for _ in range(32):
        lib.cuLaunchKernel(fn, *grid, *block, 0, None, None, None)
    lib.cuStreamSynchronize(None)

    start = now_ns()
    for _ in range(batch):
        lib.cuLaunchKernel(fn, *grid, *block, 0, None, None, None)
    enqueued = now_ns()
    lib.cuStreamSynchronize(None)
    finished = now_ns()

    ev_start, ev_end = new_event(cu), new_event(cu)
    lib.cuEventRecord(ev_start, None)
    ev_begin = now_ns()
    for _ in range(batch):
        lib.cuLaunchKernel(fn, *grid, *block, 0, None, None, None)
    ev_enqueued = now_ns()
    lib.cuEventRecord(ev_end, None)
    lib.cuStreamSynchronize(None)
    busy_ms = event_ms(cu, ev_start, ev_end)
    for event in (ev_start, ev_end):
        lib.cuEventDestroy_v2(event)

    # Round trip: one launch followed by a full synchronisation, per iteration.
    trips = []
    for _ in range(round_trips):
        mark = now_ns()
        lib.cuLaunchKernel(fn, *grid, *block, 0, None, None, None)
        lib.cuStreamSynchronize(None)
        trips.append(now_ns() - mark)

    return {
        "grid": list(grid), "block": list(block), "launches": batch,
        "enqueue_ns_per_launch": round((enqueued - start) / batch, 1),
        "wall_ns_per_launch": round((finished - start) / batch, 1),
        "wall_kernels_per_s": round(batch * 1e9 / (finished - start), 1),
        "enqueue_kernels_per_s": round(batch * 1e9 / (enqueued - start), 1),
        "event_busy_ns_per_launch": round(busy_ms * 1e6 / batch, 1),
        "event_kernels_per_s": round(batch * 1e9 / (busy_ms * 1e6), 1)
        if busy_ms > 0 else None,
        "event_record_ns": round((ev_enqueued - ev_begin) - (enqueued - start), 1),
        "round_trip_ns": stats(trips),
    }


def launch_slope(cu: Cuda, fn, counts=(1, 2, 4, 8, 16, 32, 64, 128, 256, 512),
                 repeats: int = 12) -> dict:
    """Marginal device cost of one more kernel in a batch, by linear fit.

    For every batch size the device-side window is measured with events; the slope of
    the median window against the kernel count is the cost one extra kernel adds on
    the device, and the intercept is what a batch costs before any kernel runs.
    """
    lib = cu.lib
    lib.cuStreamSynchronize(None)
    for _ in range(64):
        lib.cuLaunchKernel(fn, 1, 1, 1, 32, 1, 1, 0, None, None, None)
    lib.cuStreamSynchronize(None)
    start, end = new_event(cu), new_event(cu)
    xs, ys = [], []
    for count in counts:
        samples = []
        for _ in range(repeats):
            lib.cuEventRecord(start, None)
            for _ in range(count):
                lib.cuLaunchKernel(fn, 1, 1, 1, 32, 1, 1, 0, None, None, None)
            lib.cuEventRecord(end, None)
            lib.cuStreamSynchronize(None)
            samples.append(event_ms(cu, start, end) * 1000)
        xs.append(count)
        ys.append(round(statistics.median(samples), 2))
    lib.cuEventDestroy_v2(start)
    lib.cuEventDestroy_v2(end)
    n = len(xs)
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    denominator = sum((x - mean_x) ** 2 for x in xs)
    slope = (sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys)) / denominator
             if denominator else None)
    return {"counts": xs, "median_us": ys, "us_per_kernel": slope,
            "fixed_us": round(mean_y - slope * mean_x, 3) if slope else None}


def call_costs(cu: Cuda, fn, event, iterations: int) -> dict:
    """Cost of one call each, in a loop that never waits for the device."""
    lib = cu.lib
    loop = []
    for _ in range(iterations):
        mark = now_ns()
        loop.append(now_ns() - mark)

    launch = []
    for _ in range(iterations):
        mark = now_ns()
        lib.cuLaunchKernel(fn, 1, 1, 1, 32, 1, 1, 0, None, None, None)
        launch.append(now_ns() - mark)
    lib.cuStreamSynchronize(None)

    query = []
    for _ in range(iterations):
        mark = now_ns()
        lib.cuEventQuery(event)
        query.append(now_ns() - mark)

    ctx_current = []
    handle = c.c_void_p()
    for _ in range(iterations):
        mark = now_ns()
        lib.cuCtxGetCurrent(c.byref(handle))
        ctx_current.append(now_ns() - mark)

    empty_sync = []
    for _ in range(iterations):
        mark = now_ns()
        lib.cuStreamSynchronize(None)
        empty_sync.append(now_ns() - mark)

    return {
        "python_loop": stats(loop),
        "cuLaunchKernel_enqueue": stats(launch),
        "cuEventQuery_completed": stats(query),
        "cuCtxGetCurrent": stats(ctx_current),
        "cuStreamSynchronize_idle": stats(empty_sync),
    }


def sync_costs(cu: Cuda, fn, iterations: int) -> dict:
    lib = cu.lib
    stream = c.c_void_p()
    if lib.cuStreamCreate(c.byref(stream), 0):
        return {"error": "cuStreamCreate"}

    def timed(body, count=iterations):
        marks = []
        for _ in range(count):
            mark = now_ns()
            body()
            marks.append(now_ns() - mark)
        return stats(marks)

    result = {}
    result["cuCtxSynchronize_idle"] = timed(lambda: lib.cuCtxSynchronize())
    result["cuStreamSynchronize_nondefault_idle"] = timed(
        lambda: lib.cuStreamSynchronize(stream))
    result["cuStreamQuery_idle"] = timed(lambda: lib.cuStreamQuery(stream))
    event = new_event(cu)
    result["cuEventRecord"] = timed(lambda: lib.cuEventRecord(event, stream))
    lib.cuStreamSynchronize(stream)
    result["cuEventRecord_plus_sync"] = timed(
        lambda: (lib.cuEventRecord(event, stream), lib.cuEventSynchronize(event)))
    result["cuEventQuery_completed"] = timed(lambda: lib.cuEventQuery(event))
    start, end = new_event(cu), new_event(cu)
    lib.cuEventRecord(start, stream)
    lib.cuEventRecord(end, stream)
    lib.cuStreamSynchronize(stream)
    result["cuEventElapsedTime"] = timed(lambda: event_ms(cu, start, end))
    # One launch, then every way of waiting for it.
    result["launch_plus_stream_sync"] = timed(
        lambda: (lib.cuLaunchKernel(fn, 1, 1, 1, 32, 1, 1, 0, stream, None, None),
                 lib.cuStreamSynchronize(stream)), max(64, iterations // 4))
    result["launch_plus_event_sync"] = timed(
        lambda: (lib.cuLaunchKernel(fn, 1, 1, 1, 32, 1, 1, 0, stream, None, None),
                 lib.cuEventRecord(event, stream), lib.cuEventSynchronize(event)),
        max(64, iterations // 4))
    result["launch_plus_query_poll"] = timed(
        lambda: (lib.cuLaunchKernel(fn, 1, 1, 1, 32, 1, 1, 0, stream, None, None),
                 lib.cuEventRecord(event, stream),
                 [lib.cuEventQuery(event) for _ in range(64)],
                 lib.cuEventSynchronize(event)), max(32, iterations // 16))
    for handle in (start, end, event):
        lib.cuEventDestroy_v2(handle)
    lib.cuStreamDestroy_v2(stream)
    return result


def bandwidth(cu: Cuda, fn_copy, sizes=(256 << 20,), seconds=2.0) -> dict:
    lib = cu.lib
    report = {}
    for size in sizes:
        entry = {"bytes": size}
        src, dst = c.c_uint64(), c.c_uint64()
        if lib.cuMemAlloc_v2(c.byref(src), size) or lib.cuMemAlloc_v2(c.byref(dst), size):
            report[f"{size}"] = {"error": "cuMemAlloc_v2"}
            continue
        try:
            lib.cuMemsetD8_v2(src, 0x5a, size)
            lib.cuMemsetD8_v2(dst, 0xa5, size)
            lib.cuStreamSynchronize(None)
            # copy engine
            copies = 0
            started = time.time()
            while time.time() - started < seconds:
                lib.cuMemcpyDtoD_v2(dst, src, size)
                copies += 1
            lib.cuStreamSynchronize(None)
            elapsed = time.time() - started
            entry["copy_engine_dtod_gbs"] = round(2.0 * copies * size / elapsed / 1e9, 1)
            entry["copy_engine_copies"] = copies
            # driver memset (an SM-side kernel inside libcuda)
            memsets = 0
            started = time.time()
            while time.time() - started < seconds:
                lib.cuMemsetD32_v2(dst, 0x3f800000, size // 4)
                memsets += 1
            lib.cuStreamSynchronize(None)
            elapsed = time.time() - started
            entry["memset_d32_write_gbs"] = round(memsets * size / elapsed / 1e9, 1)
            entry["memset_calls"] = memsets
            if fn_copy is not None:
                elements = size // 4
                gridx = 1024
                ev_start, ev_end = new_event(cu), new_event(cu)
                lib.cuEventRecord(ev_start, None)
                rounds = 0
                started = time.time()
                while time.time() - started < seconds:
                    launch_with_args(cu, fn_copy, (gridx, 1, 1), (256, 1, 1), None,
                                     src.value, dst.value, elements)
                    lib.cuStreamSynchronize(None)
                    rounds += 1
                lib.cuEventRecord(ev_end, None)
                lib.cuStreamSynchronize(None)
                elapsed = time.time() - started
                entry["kernel_copy_gbs"] = round(2.0 * rounds * size / elapsed / 1e9, 1)
                entry["kernel_copy_rounds"] = rounds
                entry["kernel_copy_grid"] = [gridx, 1, 1]
                entry["kernel_copy_elapsed_ms"] = round(event_ms(cu, ev_start, ev_end), 3)
                lib.cuEventDestroy_v2(ev_start)
                lib.cuEventDestroy_v2(ev_end)
            else:
                entry["kernel_copy_gbs"] = None
        finally:
            lib.cuMemFree_v2(src)
            lib.cuMemFree_v2(dst)
        report[f"{size}"] = entry
    return report


def transfers(cu: Cuda, sizes=(4096, 1 << 20), seconds=1.0) -> dict:
    lib = cu.lib
    report = {}
    for size in sizes:
        entry = {"bytes": size}
        device = c.c_uint64()
        if lib.cuMemAlloc_v2(c.byref(device), size):
            report[f"{size}"] = {"error": "cuMemAlloc_v2"}
            continue
        try:
            host = c.create_string_buffer(size)
            pinned = c.c_void_p()
            have_pinned = lib.cuMemAllocHost_v2(c.byref(pinned), size) == 0
            iterations = min(20000, max(16, int(seconds * 1e9 / (size + 4096) * 2)))

            def timed(body, count=iterations):
                marks = []
                for _ in range(count):
                    mark = now_ns()
                    body()
                    marks.append(now_ns() - mark)
                return stats(marks)

            entry["h2d_pageable"] = timed(
                lambda: (lib.cuMemcpyHtoD_v2(device, c.cast(host, c.c_void_p), size),
                         lib.cuStreamSynchronize(None)))
            entry["d2h_pageable"] = timed(
                lambda: (lib.cuMemcpyDtoH_v2(c.cast(host, c.c_void_p), device, size),
                         lib.cuStreamSynchronize(None)))
            entry["d2d_small"] = timed(
                lambda: (lib.cuMemcpyDtoD_v2(device, device, size),
                         lib.cuStreamSynchronize(None)))
            if have_pinned:
                entry["h2d_pinned_async"] = timed(
                    lambda: (lib.cuMemcpyHtoDAsync_v2(device, pinned, size, None),
                             lib.cuStreamSynchronize(None)))
                entry["d2h_pinned_async"] = timed(
                    lambda: (lib.cuMemcpyDtoHAsync_v2(pinned, device, size, None),
                             lib.cuStreamSynchronize(None)))
                entry["h2d_pinned_async_enqueue_only"] = timed(
                    lambda: lib.cuMemcpyHtoDAsync_v2(device, pinned, size, None),
                    max(64, iterations))
                lib.cuMemFreeHost(pinned)
            entry["round_trip_pageable"] = timed(
                lambda: (lib.cuMemcpyHtoD_v2(device, c.cast(host, c.c_void_p), size),
                         lib.cuStreamSynchronize(None),
                         lib.cuMemcpyDtoH_v2(c.cast(host, c.c_void_p), device, size),
                         lib.cuStreamSynchronize(None)),
                max(16, iterations // 2))
        finally:
            lib.cuMemFree_v2(device)
        report[f"{size}"] = entry
    return report


NAFLL_GPC = 0x13_2A58
NAFLL_SIBLINGS = {"xbar": 0x13_6458, "sys": 0x13_6E58}
NAFLL_STEP_MHZ = 12.5


def nafll(bdf: str) -> dict:
    """The card's own GPC NAFLL word, straight out of BAR0.

    GP100 reports the delivered GPC frequency in NDIV (bits [12:4]) times the step the
    previous pass calibrated against nvidia-smi on this host (12.5 MHz, < 1.5 % error).
    GP104 drives its clocks from PMU FLL domains, so only the raw word is recorded
    there: the point of this reading is whether the card left its boot frequency
    between two stages of the same run.
    """
    import mmap
    path = f"/sys/bus/pci/devices/{bdf}/resource0"
    try:
        fd = os.open(path, os.O_RDONLY | os.O_SYNC)
    except OSError as error:
        return {"error": f"open: {error}"}
    try:
        with mmap.mmap(fd, 0x140000, prot=mmap.PROT_READ) as window:
            words = {}
            for name, offset in [("gpc", NAFLL_GPC)] + list(NAFLL_SIBLINGS.items()):
                raw = int.from_bytes(window[offset:offset + 4], "little")
                ndiv = (raw >> 4) & 0x1FF
                words[name + "_raw"] = f"0x{raw:08x}"
                words[name + "_mhz"] = (round(ndiv * NAFLL_STEP_MHZ, 1)
                                        if 1 <= ndiv <= 0x1FF else None)
    except (OSError, ValueError) as error:
        return {"error": f"read: {error}"}
    finally:
        os.close(fd)
    return words


def compute_and_read(cu: Cuda, fn_flops, fn_read, out_ptr, src_ptr, seconds=1.0) -> dict:
    """A compute-bound kernel and a read-only kernel, for the two clock domains.

    The FMA loop is pure SM issue: its rate follows the SM clock and nothing else. The
    read loop is pure memory traffic. Measured in the same run as the launch numbers,
    they say which of the two the token is actually made of.
    """
    lib = cu.lib
    found = {}
    if fn_flops is not None:
        iters = 2048
        grid = (1024, 1, 1)
        block = (256, 1, 1)
        threads = grid[0] * block[0]
        flops = 2.0 * threads * iters
        start, end = new_event(cu), new_event(cu)
        samples = []
        for _ in range(6):
            lib.cuEventRecord(start, None)
            launch_with_args(cu, fn_flops, grid, block, None,
                             c.c_uint64(out_ptr), c.c_uint32(iters))
            lib.cuEventRecord(end, None)
            lib.cuStreamSynchronize(None)
            samples.append(event_ms(cu, start, end))
        lib.cuEventDestroy_v2(start)
        lib.cuEventDestroy_v2(end)
        best = min(samples)
        found["flops"] = {
            "grid": list(grid), "block": list(block), "fma_per_thread": iters,
            "ms_median": round(statistics.median(samples), 4),
            "ms_best": round(best, 4),
            "gflops_median": round(flops / statistics.median(samples) / 1e6, 1),
            "gflops_best": round(flops / best / 1e6, 1),
        }
    if fn_read is not None:
        size = 256 << 20
        elements = size // 4
        grid = (1024, 1, 1)
        start, end = new_event(cu), new_event(cu)
        found["read"] = {"bytes": size, "grid": list(grid)}
        try:
            rounds = 0
            started = time.time()
            lib.cuEventRecord(start, None)
            while time.time() - started < seconds:
                launch_with_args(cu, fn_read, grid, (256, 1, 1), None,
                                 c.c_uint64(src_ptr), c.c_uint64(elements),
                                 c.c_uint64(out_ptr))
                rounds += 1
            lib.cuEventRecord(end, None)
            lib.cuStreamSynchronize(None)
            elapsed = time.time() - started
            found["read"].update({
                "rounds": rounds,
                "read_gbs": round(rounds * size / elapsed / 1e9, 1),
                "device_ms": round(event_ms(cu, start, end), 3),
            })
        finally:
            lib.cuEventDestroy_v2(start)
            lib.cuEventDestroy_v2(end)
    return found


def token_model(cu: Cuda, fn, kernels: int = 200, block: int = 32,
                shape=(4, 1, 1)) -> dict:
    """One synthetic token: `kernels` launches on one stream, one sync at the end.

    The event window around the whole batch says how much of the batch the device
    spent executing; the difference from the wall clock is host enqueue plus the gap
    the device idles between two kernels of the same stream.
    """
    lib = cu.lib
    lib.cuStreamSynchronize(None)
    for _ in range(32):
        lib.cuLaunchKernel(fn, *shape, block, 1, 1, 0, None, None, None)
    lib.cuStreamSynchronize(None)

    ev_start, ev_end = new_event(cu), new_event(cu)
    lib.cuEventRecord(ev_start, None)
    started = now_ns()
    for _ in range(kernels):
        lib.cuLaunchKernel(fn, *shape, block, 1, 1, 0, None, None, None)
    enqueued = now_ns()
    lib.cuEventRecord(ev_end, None)
    lib.cuStreamSynchronize(None)
    finished = now_ns()
    busy_ms = event_ms(cu, ev_start, ev_end)
    for event in (ev_start, ev_end):
        lib.cuEventDestroy_v2(event)
    wall_ns = finished - started
    return {
        "kernels": kernels, "grid": list(shape), "block": block,
        "wall_us_per_token": round(wall_ns / 1000, 1),
        "enqueue_us_per_token": round((enqueued - started) / 1000, 1),
        "device_busy_us_per_token": round(busy_ms * 1000, 1),
        "device_gap_us_per_token": round((wall_ns - busy_ms * 1e6) / 1000, 1),
        "device_busy_ns_per_kernel": round(busy_ms * 1e6 / kernels, 1),
        "wall_ns_per_kernel": round(wall_ns / kernels, 1),
        "device_idle_fraction": round(max(0.0, 1 - busy_ms * 1e6 / wall_ns), 4),
    }


def graph_metrics(cu: Cuda, fn, nodes: int = 64, repeats: int = 200) -> dict:
    lib = cu.lib
    stream = c.c_void_p()
    if lib.cuStreamCreate(c.byref(stream), 0):
        return {"error": "cuStreamCreate"}
    result = {}
    try:
        rc = lib.cuStreamBeginCapture(stream, 0)
        if rc:
            return {"error": f"cuStreamBeginCapture {cu.error_name(rc)}"}
        marks = []
        for _ in range(repeats):
            mark = now_ns()
            lib.cuStreamBeginCapture(stream, 0)
            for _ in range(nodes):
                lib.cuLaunchKernel(fn, 1, 1, 1, 32, 1, 1, 0, stream, None, None)
            graph = c.c_void_p()
            lib.cuStreamEndCapture(stream, c.byref(graph))
            marks.append(now_ns() - mark)
            lib.cuGraphDestroy(graph)
        result["capture_ns"] = stats(marks)

        lib.cuStreamBeginCapture(stream, 0)
        for _ in range(nodes):
            lib.cuLaunchKernel(fn, 1, 1, 1, 32, 1, 1, 0, stream, None, None)
        graph = c.c_void_p()
        if lib.cuStreamEndCapture(stream, c.byref(graph)):
            return {"error": "cuStreamEndCapture"}
        exec_graph = c.c_void_p()
        instantiate = getattr(lib, "cuGraphInstantiate_v2", None) or getattr(
            lib, "cuGraphInstantiateWithFlags", None)
        mark = now_ns()
        rc = instantiate(c.byref(exec_graph), graph, c.c_ulonglong(0)) if instantiate else -1
        result["instantiate_ns"] = now_ns() - mark
        result["instantiate_rc"] = rc
        if rc == 0:
            marks = []
            for _ in range(repeats * 4):
                mark = now_ns()
                lib.cuGraphLaunch(exec_graph, stream)
                marks.append(now_ns() - mark)
            lib.cuStreamSynchronize(stream)
            result["graph_launch_ns"] = stats(marks)
            ev_start, ev_end = new_event(cu), new_event(cu)
            lib.cuEventRecord(ev_start, stream)
            rounds = 200
            started = now_ns()
            for _ in range(rounds):
                lib.cuGraphLaunch(exec_graph, stream)
            lib.cuEventRecord(ev_end, stream)
            lib.cuStreamSynchronize(stream)
            elapsed = now_ns() - started
            result["graph_exec_ns_per_launch"] = round(elapsed / rounds, 1)
            result["graph_exec_wall_ns_per_node"] = round(elapsed / rounds / nodes, 1)
            result["graph_exec_device_us_per_launch"] = round(
                event_ms(cu, ev_start, ev_end) * 1000 / rounds, 1)
            lib.cuEventDestroy_v2(ev_start)
            lib.cuEventDestroy_v2(ev_end)
            lib.cuGraphExecDestroy(exec_graph)
        lib.cuGraphDestroy(graph)
    finally:
        lib.cuStreamDestroy_v2(stream)
    return result


# ------------------------------------------------------------------------ llama


PERF_LINE = re.compile(r"eval time =\s*([\d.,]+) ms /\s*(\d+) runs")
LOAD_LINE = re.compile(r"load time =\s*([\d.,]+) ms")
PROMPT_LINE = re.compile(r"prompt eval time =\s*([\d.,]+) ms /\s*(\d+) tokens")
# `strace -c` columns: %time, seconds, usecs/call, calls, errors, syscall.
STRACE_IOCTL = re.compile(
    r"^\s*([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(\d+)\s+(\d+)?\s*(\w+)\s*$")
STRACE_CALL = re.compile(r"<([\d.]+)>")
STRACE_REQUEST = re.compile(r"ioctl\([^,]+, (.+?),\s*(0x[0-9a-f]+|[^)]+)\)")
NODE_LINE = re.compile(r"graph|nodes|n_nodes", re.IGNORECASE)


def llama_command(binary: str, model: str, tokens: int, single: bool) -> list:
    command = [binary, "-m", model, "-p", "Once upon a time", "-n", str(tokens),
               "-c", "128", "-b", "16", "-ub", "16", "-t", "2", "-fa", "off",
               "-ngl", "all", "--no-warmup", "-no-cnv", "--no-display-prompt",
               "--seed", "42", "--temp", "0", "--verbose"]
    if single:
        command += ["--device", "CUDA0"]
    return command


def llama_env(binary: str) -> dict:
    # The device mask the caller set (the harness sets it to the staged cards, the
    # host runner sets it per card) is kept: the census must describe the same card.
    env = os.environ.copy()
    for name in list(env):
        if name.startswith("LLAMA_ARG_"):
            del env[name]
    env["LD_LIBRARY_PATH"] = os.path.dirname(os.path.abspath(binary)) + (
        ":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    env["LC_ALL"] = "C"
    return env


def perf_summary(text: str) -> dict:
    found = {}
    for key, pattern in (("load_ms", LOAD_LINE), ("prompt_ms", PROMPT_LINE),
                         ("decode_ms", PERF_LINE)):
        match = pattern.search(text)
        if match:
            found[key] = float(match.group(1).replace(",", "."))
            if key != "load_ms":
                found["decode_runs" if key == "decode_ms" else "prompt_tokens"] = \
                    int(match.group(2))
    if found.get("decode_ms") and found.get("decode_runs"):
        found["decode_tok_s"] = round(found["decode_runs"] * 1000 / found["decode_ms"], 3)
    if found.get("prompt_ms") and found.get("prompt_tokens"):
        found["prompt_tok_s"] = round(found["prompt_tokens"] * 1000 / found["prompt_ms"], 3)
    return found


def no_graphs_run(env: dict, binary: str, model: str, tokens: int, single: bool) -> dict:
    """llama's decode with CUDA graphs disabled.

    ggml-cuda captures one CUDA graph per token shape and replays it, so the graph run
    costs a graph launch per token while this run costs one launch per kernel. The
    difference between the two decodes is therefore `kernels_per_token` times the
    per-launch cost this driver charges, measured on a real token instead of a
    synthetic loop.
    """
    disabled = dict(env)
    disabled["GGML_CUDA_DISABLE_GRAPHS"] = "1"
    command = llama_command(binary, model, tokens, single)
    try:
        done = subprocess.run(command, env=disabled, capture_output=True, text=True,
                              timeout=300)
    except subprocess.SubprocessError as error:
        return {"error": f"llama without graphs: {error}"}
    text = done.stdout + done.stderr
    summary = {"rc": done.returncode, **perf_summary(text)}
    summary["perf_lines"] = [line.strip() for line in text.splitlines()
                             if "common_perf_print" in line][:8]
    if summary.get("decode_ms") and summary.get("decode_runs"):
        summary["decode_ms_per_token"] = round(
            summary["decode_ms"] / summary["decode_runs"], 4)
    return summary


def llama_stage(cu: Cuda, binary: str, model: str, tokens: int, do_strace: bool,
                trace_tokens: int) -> dict:
    """llama's own decode, plus an ioctl census of the same binary under strace."""
    result = {"binary": binary, "model": model, "tokens": tokens}
    if not (binary and os.path.isfile(binary) and model and os.path.isfile(model)):
        return {"error": "llama binary or model absent", **result}
    env = llama_env(binary)
    count = c.c_int()
    cu.lib.cuDeviceGetCount(c.byref(count))
    single = count.value == 1
    command = llama_command(binary, model, tokens, single)
    result["command"] = command
    try:
        done = subprocess.run(command, env=env, capture_output=True, text=True,
                              timeout=300)
    except subprocess.SubprocessError as error:
        result["error"] = f"llama: {error}"
        return result
    result["rc"] = done.returncode
    text = done.stdout + done.stderr
    result.update(perf_summary(text))
    result["graph_notes"] = [line.strip() for line in text.splitlines()
                             if NODE_LINE.search(line)][:20]
    result["perf_lines"] = [line.strip() for line in text.splitlines()
                            if "common_perf_print" in line][:12]
    result["tail"] = [line.strip() for line in text.splitlines()[-6:]]
    # Kernels per token: every graph node the scheduler reports is dispatched as its
    # own kernel, so the distinct node names of one ubatch are the launch count the
    # decode rate has to be divided by.
    nodes = re.findall(r"used by node '([^']+)'", text)
    result["graph_nodes"] = {
        "mentions": len(nodes),
        "distinct": len(set(nodes)),
        "sample": sorted(set(nodes))[:12],
    }
    for line in text.splitlines():
        if "reserving a graph for ubatch" in line:
            result["graph_reserve"] = line.strip()[:200]
            break
    if result.get("decode_ms") and result.get("decode_runs"):
        result["decode_ms_per_token"] = round(
            result["decode_ms"] / result["decode_runs"], 4)
        result["decode_ns_per_token"] = round(
            result["decode_ms"] * 1e6 / result["decode_runs"], 1)
    # The graph/no-graph pair is what separates the per-launch cost from the work.
    attempt(result, "no_graphs",
            lambda: no_graphs_run(env, binary, model, tokens, single))
    if not do_strace or not shutil.which("strace"):
        return result
    # ioctl census: which ioctl, how often, and how long the process spent in it.
    summary = subprocess.run(
        ["strace", "-f", "-c", "-e", "trace=ioctl", *llama_command(
            binary, model, tokens, single)],
        env=env, capture_output=True, text=True, timeout=600)
    census = []
    for line in summary.stderr.splitlines():
        match = STRACE_IOCTL.match(line)
        if match and match.group(6) == "ioctl":
            census.append({"seconds": float(match.group(2)), "usecs_per_call":
                           float(match.group(3)), "calls": int(match.group(4)),
                           "errors": int(match.group(5) or 0)})
    result["strace_census"] = {
        "ioctl": census,
        "seconds_total": round(sum(item["seconds"] for item in census), 6),
        "calls_total": sum(item["calls"] for item in census),
        "tail": [line for line in summary.stderr.splitlines()
                 if "ioctl" in line or "total" in line or "% time" in line][:12],
    }
    if result["strace_census"]["calls_total"] and result.get("decode_runs"):
        result["strace_census"]["ioctls_per_decoded_token"] = round(
            result["strace_census"]["calls_total"] / result["decode_runs"], 1)
        result["strace_census"]["seconds_per_decoded_token_ms"] = round(
            result["strace_census"]["seconds_total"] * 1000 / result["decode_runs"], 4)
    # Per-request breakdown over a few tokens only, to name the expensive call.
    try:
        with tempfile.TemporaryDirectory() as work:
            trace = os.path.join(work, "ioctl.trace")
            short = subprocess.run(
                ["strace", "-f", "-T", "-e", "trace=ioctl", "-o", trace,
                 *llama_command(binary, model, max(8, trace_tokens), single)],
                env=env, capture_output=True, text=True, timeout=600)
            requests = {}
            samples = []
            for line in open(trace, "r", errors="replace"):
                if "ioctl(" not in line:
                    continue
                time_match = STRACE_CALL.search(line)
                request = STRACE_REQUEST.search(line)
                if not time_match or not request:
                    continue
                key = request.group(1)[:56]
                entry = requests.setdefault(key, {"calls": 0, "seconds": 0.0,
                                                  "size": request.group(2)[:12]})
                entry["calls"] += 1
                entry["seconds"] += float(time_match.group(1))
                if len(samples) < 4:
                    samples.append(line.strip()[:200])
            top = sorted(requests.items(), key=lambda item: -item[1]["seconds"])[:12]
            result["strace_per_request"] = {
                "rc": short.returncode, "tokens": max(8, trace_tokens),
                "samples": samples,
                "top": [{"request": key, **value} for key, value in top]}
    except (subprocess.SubprocessError, OSError) as error:
        result["strace_per_request"] = {"error": str(error)}
    return result


# --------------------------------------------------------------------- RM probe

ESC = lambda nr, size: (3 << 30) | (size << 16) | (ord("F") << 8) | nr
ESC_RM_CONTROL = 0xC020462A
ESC_RM_ALLOC = 0xC030462B
ESC_RM_FREE = 0xC0104629
CMD_FB_GET_INFO_V2 = 0x2080_1303
CMD_PERF_GET_VIRTUAL_PSTATE_INFO = 0x2080_A026
FB_INDICES = {"BUS_WIDTH": 0xB, "RAM_TYPE": 0xD, "FBP_COUNT": 0x19, "FBP_MASK": 0x1A,
              "L2CACHE_SIZE": 0x1B, "LTC_COUNT": 0x22, "LTS_COUNT": 0x23,
              "RAM_SIZE_KB": 0x8, "HEAP_SIZE_KB": 0x9, "BAR1_KB": 0x5,
              "BAR1_AVAIL_KB": 0x1D, "FREE_KB": 0x16}
DOMAIN_GPCCLK = 0x1
DOMAIN_MCLK = 0x10

CTL_CANDIDATES = ("/dev/nvidiactl", "/dev/nvidia-rs-rmapi-ctl")


class Nvos54(c.Structure):
    _fields_ = [("client", c.c_uint32), ("object", c.c_uint32), ("cmd", c.c_uint32),
                ("flags", c.c_uint32), ("params", c.c_uint64), ("size", c.c_uint32),
                ("status", c.c_uint32)]


class Nvos64(c.Structure):
    _fields_ = [("root", c.c_uint32), ("parent", c.c_uint32), ("object", c.c_uint32),
                ("klass", c.c_uint32), ("params", c.c_uint64), ("rights", c.c_uint64),
                ("size", c.c_uint32), ("flags", c.c_uint32), ("status", c.c_uint32),
                ("pad", c.c_uint32)]


def _ioctl_struct(fd, request, block):
    """One ioctl on a ctypes structure, returning the mutated copy.

    `fcntl.ioctl` wants a writable buffer, and the copies are what a ctypes structure
    converts to and from without touching the driver's ABI.
    """
    buffer = bytearray(bytes(block))
    fcntl.ioctl(fd, request, buffer, True)
    return type(block).from_buffer(buffer)


def alloc_object(fd, client, parent, klass, params_ptr=0):
    block = Nvos64(client, parent, 0, klass, params_ptr, 0, 0, 0, 0xDDDDDDDD, 0)
    try:
        done = _ioctl_struct(fd, ESC_RM_ALLOC, block)
    except OSError:
        return None, None
    return done.object, done.status


def control(fd, client, object_, cmd, buffer, size):
    block = Nvos54(client, object_, cmd, 0, c.cast(buffer, c.c_void_p).value, size,
                   0xDDDDDDDD)
    try:
        done = _ioctl_struct(fd, ESC_RM_CONTROL, block)
    except OSError:
        return None
    return done.status


def fb_info_v2(fd, client, object_):
    request = c.create_string_buffer(1028)
    indices = list(FB_INDICES.values())
    n = len(indices)
    request[0:4] = n.to_bytes(4, "little")
    for i, index in enumerate(indices):
        request[4 + 8 * i:8 + 8 * i] = index.to_bytes(4, "little")
    status = control(fd, client, object_, CMD_FB_GET_INFO_V2, request, 1028)
    reply = {}
    if status == 0:
        for i, index in enumerate(indices):
            value = int.from_bytes(request[8 + 8 * i:12 + 8 * i], "little")
            reply[f"{index:#04x}"] = value
            for name, known in FB_INDICES.items():
                if known == index:
                    reply[name] = value
    return {"status": status, "entries": reply,
            "raw_nonzero": [i for i, b in enumerate(request.raw) if b][:24]}


def virtual_pstate(fd, client, object_, vp, index):
    request = c.create_string_buffer(532)
    request[0:4] = vp.to_bytes(4, "little")
    request[4] = index
    request[16:20] = (2).to_bytes(4, "little")
    request[20:24] = DOMAIN_GPCCLK.to_bytes(4, "little")
    request[36:40] = DOMAIN_MCLK.to_bytes(4, "little")
    status = control(fd, client, object_, CMD_PERF_GET_VIRTUAL_PSTATE_INFO, request,
                     532)
    reply = {"status": status, "virtual_pstate": vp, "index": index}
    if status == 0:
        reply["flags"] = int.from_bytes(request[8:12], "little")
        reply["pstate"] = int.from_bytes(request[12:16], "little")
        reply["count"] = int.from_bytes(request[16:20], "little")
        domains = {}
        for i in range(min(reply["count"], 8)):
            base = 20 + i * 16
            dom = int.from_bytes(request[base:base + 4], "little")
            freq = int.from_bytes(request[base + 8:base + 12], "little")
            domains[f"{dom:#06x}"] = freq
        reply["domains"] = domains
        reply["gpc_khz"] = domains.get(f"{DOMAIN_GPCCLK:#06x}")
        reply["mclk_khz"] = domains.get(f"{DOMAIN_MCLK:#06x}")
    return reply


def rm_probe() -> dict:
    """Both object models: the driver's own card list, and the stock RM sequence."""
    report = {"candidates": {}}
    for path in CTL_CANDIDATES:
        report["candidates"][path] = os.path.exists(path)
    ctl = next((path for path in CTL_CANDIDATES if os.path.exists(path)), None)
    if ctl is None:
        report["error"] = "no RM control node"
        return report
    try:
        fd = os.open(ctl, os.O_RDWR | os.O_CLOEXEC)
    except OSError as error:
        report["error"] = f"open {ctl}: {error}"
        return report
    report["node"] = ctl
    try:
        # Strategy A: our driver's own card table and a bare client handle.
        cards = bytearray(2048)
        try:
            fcntl.ioctl(fd, ESC(0xC8, len(cards)), cards, True)
            report["card_table_rc"] = 0
            report["card_table_raw"] = bytes(cards[:64]).hex()
        except OSError as error:
            report["card_table_rc"] = str(error)
        client, status = alloc_object(fd, 0, 0, 0)
        report["client"] = {"handle": client, "status": status}
        if client:
            report["client_as_object"] = {
                "fb_get_info_v2": fb_info_v2(fd, client, client),
                "pstate_max": virtual_pstate(fd, client, client, 0x0001_0000, 1),
                "pstate_base": virtual_pstate(fd, client, client, 0x0000_0800, 2),
            }
        # Strategy B: the stock RM sequence, once per GPU node that exists.
        nodes = [f"/dev/nvidia{index}" for index in range(4)]
        present = [path for path in nodes if os.path.exists(path)]
        report["gpu_nodes"] = present
        report["stock_sequence"] = {}
        for path in present:
            try:
                gpu_fd = os.open(path, os.O_RDWR | os.O_CLOEXEC)
            except OSError as error:
                report["stock_sequence"][path] = {"error": str(error)}
                continue
            try:
                entry = {}
                root, root_status = alloc_object(fd, 0, 0, 0)
                params = c.create_string_buffer(56)
                device, device_status = alloc_object(fd, root, root, 0x0080,
                                                     c.addressof(params))
                sub_params = c.create_string_buffer(4)
                sub, sub_status = alloc_object(fd, root, device, 0x2080,
                                               c.addressof(sub_params))
                entry.update({
                    "root": {"handle": root, "status": root_status},
                    "device": {"handle": device, "status": device_status},
                    "subdevice": {"handle": sub, "status": sub_status},
                })
                if sub:
                    entry["fb_get_info_v2"] = fb_info_v2(fd, root, sub)
                    entry["pstate_max"] = virtual_pstate(fd, root, sub, 0x0001_0000, 1)
                    entry["pstate_base"] = virtual_pstate(fd, root, sub, 0x0000_0800, 2)
                if device:
                    entry["device_as_object"] = {"fb_get_info_v2":
                                                 fb_info_v2(fd, root, device)}
                report["stock_sequence"][path] = entry
            finally:
                os.close(gpu_fd)
    finally:
        os.close(fd)
    return report


# ------------------------------------------------------------------------- main


def run(args) -> dict:
    report = {
        "where": "guest" if os.path.exists("/proc/cmdline") and
        "pascal_runtime_smoke_guest=1" in open("/proc/cmdline").read() else "host",
        "label": args.label,
        "pid": os.getpid(),
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    try:
        report["libraries"] = {
            "libcuda": next((line.split()[-1] for line in open("/proc/self/maps")
                             if "/libcuda.so" in line), None),
            "python": sys.version.split()[0],
        }
    except OSError:
        pass
    cu = Cuda()
    rc = cu.lib.cuInit(0)
    report["cuInit"] = rc
    if rc:
        report["cuInit_error"] = cu.error_name(rc)
        return report
    count = c.c_int()
    cu.lib.cuDeviceGetCount(c.byref(count))
    report["device_count"] = count.value
    # llama runs first, on a card the probe has not hammered yet: the first process
    # that reads the model and creates its context is not the one to time after a
    # probe has been driving the same card for a minute.
    if args.llama:
        try:
            report["llama"] = llama_stage(cu, os.path.abspath(args.llama),
                                          os.path.abspath(args.model), args.tokens,
                                          not args.no_strace, args.trace_tokens)
        except Exception as error:  # noqa: BLE001 - one stage must not lose the rest
            report["llama"] = {"error": f"{type(error).__name__}: {error}"}
        emit("llama", report["llama"])
    devices = []
    for ordinal in range(count.value):
        entry = device_identity(cu, ordinal)
        emit(f"identity.{ordinal}", {key: entry[key] for key in entry
                                     if key != "metrics"})
        ctx = c.c_void_p()
        if cu.lib.cuDevicePrimaryCtxRetain(c.byref(ctx), ordinal) == 0:
            cu.lib.cuCtxSetCurrent(ctx)
            try:
                attempt(entry, "metrics",
                        lambda o=ordinal, b=entry.get("bdf", ""): metrics(cu, args, b))
            finally:
                cu.lib.cuCtxSetCurrent(c.c_void_p())
                cu.lib.cuDevicePrimaryCtxRelease_v2(ordinal)
        devices.append(entry)
    report["devices"] = devices
    if not args.no_rm:
        try:
            report["rm"] = rm_probe()
        except Exception as error:  # noqa: BLE001
            report["rm"] = {"error": f"{type(error).__name__}: {error}"}
        emit("rm", report["rm"])
    emit("done", {"stages": [key for key in report]})
    return report


def attempt(report: dict, key: str, body):
    """Run one measurement group; a failure is reported under its own key."""
    try:
        report[key] = body()
    except Exception as error:  # noqa: BLE001 - a lost group must not lose the run
        report[key] = {"error": f"{type(error).__name__}: {error}"}
    emit(key, report[key])


def metrics(cu: Cuda, args, bdf: str = "") -> dict:
    """Everything that needs a current context, measured on device 0."""
    lib = cu.lib
    found = {}
    if bdf:
        attempt(found, "nafll_idle", lambda: nafll(bdf))
    cap_major = c.c_int(); cap_minor = c.c_int()
    lib.cuDeviceGetAttribute(c.byref(cap_major), CU_ATTR["COMPUTE_CAPABILITY_MAJOR"], 0)
    lib.cuDeviceGetAttribute(c.byref(cap_minor), CU_ATTR["COMPUTE_CAPABILITY_MINOR"], 0)
    target = f"sm_{cap_major.value}{cap_minor.value}"
    found["target"] = target
    module, jit = ptx_module(cu, target)
    found["ptx_jit"] = jit
    fn_nop = fn_copy = fn_flops = fn_read = None
    if module is not None:
        try:
            fn_nop = get_function(cu, module, "pd_nop")
            fn_copy = get_function(cu, module, "pd_copy")
            fn_flops = get_function(cu, module, "pd_flops")
            fn_read = get_function(cu, module, "pd_read")
        except RuntimeError as error:
            found["module_error"] = str(error)
    if fn_nop is None:
        # Without a JIT there is no kernel to launch; report that instead of a zero.
        found["launch"] = {"error": "no PTX module: the driver refused every PTX image",
                           "attempts": jit["attempts"]}
        attempt(found, "bandwidth", lambda: bandwidth(cu, None, seconds=0.5))
        attempt(found, "transfers", lambda: transfers(cu, seconds=0.2))
        return found
    for label, grid, block, batch, trips in (
            ("nop_1x1_b32", (1, 1, 1), (32, 1, 1), args.batch, 2000),
            ("nop_64x1_b32", (64, 1, 1), (32, 1, 1), args.batch, 1000),
            ("nop_256x1_b256", (256, 1, 1), (256, 1, 1), args.batch // 4, 500)):
        attempt(found.setdefault("launch", {}), label,
                lambda g=grid, b=block, n=batch, r=trips:
                launch_metrics(cu, fn_nop, g, b, n, r))
    attempt(found, "launch_slope", lambda: launch_slope(cu, fn_nop))
    # The token model runs while the card is still hot from the launch loops: a stock
    # GPU that has been idle for half a minute drops back to its idle clock, and a
    # five-millisecond batch is far too short to climb back, which is how one run of
    # this stage measured 22 us per kernel where another measured 4.
    if bdf:
        attempt(found, "nafll_before_token", lambda: nafll(bdf))
    attempt(found, "token_model", lambda: token_model(cu, fn_nop, kernels=args.kernels))
    if bdf:
        attempt(found, "nafll_after_token", lambda: nafll(bdf))
    attempt(found, "token_model_sync_each",
            lambda: token_model_sync_each(cu, fn_nop, min(4096, args.kernels * 4)))
    event = new_event(cu)
    lib.cuEventRecord(event, None)
    lib.cuStreamSynchronize(None)
    attempt(found, "call_costs", lambda: call_costs(cu, fn_nop, event, args.calls))
    lib.cuEventDestroy_v2(event)
    attempt(found, "sync", lambda: sync_costs(cu, fn_nop, args.calls))
    attempt(found, "graphs", lambda: graph_metrics(cu, fn_nop, nodes=64, repeats=100))
    attempt(found, "bandwidth", lambda: bandwidth(cu, fn_copy, seconds=2.0))
    if bdf:
        attempt(found, "nafll_under_load", lambda: nafll(bdf))
    # The compute and read kernels need their own buffers: the compute loop writes one
    # float per thread, the read loop walks a quarter of a gigabyte.
    src_ptr, out_ptr = c.c_uint64(), c.c_uint64()
    have_src = lib.cuMemAlloc_v2(c.byref(src_ptr), 256 << 20) == 0
    have_out = lib.cuMemAlloc_v2(c.byref(out_ptr), 4096) == 0
    try:
        if have_src:
            lib.cuMemsetD8_v2(src_ptr, 0x33, 256 << 20)
            lib.cuStreamSynchronize(None)
        if have_src and have_out:
            attempt(found, "compute_read",
                    lambda: compute_and_read(cu, fn_flops, fn_read, out_ptr.value,
                                             src_ptr.value))
    finally:
        if have_src:
            lib.cuMemFree_v2(src_ptr)
        if have_out:
            lib.cuMemFree_v2(out_ptr)
    # Transfers come last: a few thousand 4 KiB copies leave the card idle long enough
    # that the next stage would be timed at the idle clock.
    attempt(found, "transfers", lambda: transfers(cu, seconds=1.0))
    if bdf:
        attempt(found, "nafll_end", lambda: nafll(bdf))
    return found


def token_model_sync_each(cu: Cuda, fn, kernels: int) -> dict:
    """The other end: one launch, one full synchronisation, per kernel."""
    lib = cu.lib
    stream = c.c_void_p()
    lib.cuStreamCreate(c.byref(stream), 0)
    trips = []
    try:
        for _ in range(kernels):
            mark = now_ns()
            lib.cuLaunchKernel(fn, 1, 1, 1, 32, 1, 1, 0, stream, None, None)
            lib.cuStreamSynchronize(stream)
            trips.append(now_ns() - mark)
    finally:
        lib.cuStreamDestroy_v2(stream)
    return {"kernels": kernels, "iteration_ns": stats(trips),
            "ns_per_kernel_p50": stats(trips)["p50"]}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llama", default="/llama/llama-completion")
    parser.add_argument("--model", default="/payload/model.gguf")
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--trace-tokens", type=int, default=4)
    parser.add_argument("--label", default="")
    parser.add_argument("--batch", type=int, default=60000)
    parser.add_argument("--calls", type=int, default=8000)
    parser.add_argument("--kernels", type=int, default=200)
    parser.add_argument("--no-strace", action="store_true")
    parser.add_argument("--no-llama", action="store_true")
    parser.add_argument("--no-rm", action="store_true")
    parser.add_argument("--short", action="store_true")
    parser.add_argument("--out", default="")
    args = parser.parse_args(argv)
    if args.no_llama:
        args.llama = ""
    try:
        report = run(args)
    except Exception as error:  # noqa: BLE001 - the marker line must still be printed
        report = {"error": f"{type(error).__name__}: {error}"}
    text = json.dumps(report, separators=(",", ":"), default=str)
    if args.out:
        try:
            with open(args.out, "w") as stream:
                stream.write(text)
        except OSError:
            pass
    print(MARKER + text, file=sys.stderr, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
