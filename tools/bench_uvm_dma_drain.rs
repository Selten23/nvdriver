// SPDX-License-Identifier: MIT
// Standalone CPU-side UVM drain benchmark. No GPU/device access.
// Compile from this source with the exact baseline ledger copied beside it
// as ledger.rs (no --cfg batch); repeat with candidate ledger and --cfg batch.
// rustc --edition=2024 -C opt-level=3 -C overflow-checks=yes [--cfg batch] bench.rs
// CSV: live mappings, repetitions, total timed nanoseconds, drain invocations.
// Setup, DMA unmapping, mutex acquisition and physical GPU work are not timed.
#![allow(dead_code)]
#[path = "ledger.rs"]
mod ledger;
use ledger::{UvmCpuDmaLedger, UvmCpuDmaRecord, UvmCpuDmaSlot};
use std::{hint::black_box, time::Instant};
fn main() {
    for n in [1usize, 8, 16, 64, 1024, 16384, 65536, 262144] {
        let rounds = (131072 / n).max(1);
        let mut ledger = UvmCpuDmaLedger::new();
        let mut slots = Vec::with_capacity(n);
        let mut ns = 0u128;
        let mut calls = 0usize;
        for _ in 0..rounds {
            for i in 1..=n {
                let r = UvmCpuDmaRecord {
                    cpu_ptr: i * 4096,
                    page: i,
                    gpu_id: (i % 4) as u32,
                    dev: i % 4 + 1,
                    dma: (i as u64) * 4096,
                };
                match ledger.insert_reusing(&mut slots, r) {
                    Ok(()) => (),
                    Err(None) => {
                        let idx = slots.len();
                        slots.push(UvmCpuDmaSlot::new_pending(r));
                        assert!(ledger.link_appended(&mut slots, idx));
                    }
                    Err(Some(_)) => panic!("duplicate"),
                }
            }
            let mut count = 0;
            let mut sum = 0u64;
            let now = Instant::now();
            #[cfg(not(batch))]
            loop {
                calls += 1;
                match ledger.pop_any(&mut slots) {
                    Some(r) => {
                        count += 1;
                        sum = sum.wrapping_add(black_box(r.dma));
                    }
                    None => break,
                }
            }
            #[cfg(batch)]
            {
                let mut out = [UvmCpuDmaRecord::default(); 16];
                loop {
                    calls += 1;
                    let k = ledger.pop_batch(&mut slots, &mut out);
                    if k == 0 {
                        break;
                    }
                    for r in &out[..k] {
                        count += 1;
                        sum = sum.wrapping_add(black_box(r.dma));
                    }
                }
            }
            ns += now.elapsed().as_nanos();
            assert_eq!(count, n);
            assert_eq!(sum, (n as u64) * (n as u64 + 1) / 2 * 4096);
            assert_eq!(ledger.live_count(), 0);
        }
        println!("{n},{rounds},{ns},{calls}");
    }
}
