#!/bin/sh
# Stock reference pass for the perf decomposition: bind 580.196.07, run the same
# probe the guest runs (once per card, by CUDA ordinal), then restore vfio-pci.
#
#   sh pd-stock.sh OUTDIR [--probe PATH]
set -u

BDFS="0000:02:00.0 0000:03:00.0"
PROBE=/var/tmp/nvdriver-eval.fWGmQp/pd-probe.py
LLAMA=/srv/llm/llama.cpp/b12359-cuda/llama-completion
MODEL=/var/tmp/nvdriver-eval.fWGmQp/pascal-sync-c575fbe.Ld1T4d/pr453-e8a0ad25-physical.COY8dZ/gp100/root/payload/model.gguf

OUT=${1:?usage: pd-stock.sh OUTDIR [--probe PATH] [--ordinals "0 1"]}
shift
ORDINALS="0 1"
while [ "$#" -gt 0 ]; do
    case "$1" in
        --probe) PROBE=$2; shift 2 ;;
        --ordinals) ORDINALS=$2; shift 2 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done
mkdir -p "$OUT"

driver_of() {
    d=$(readlink -f "/sys/bus/pci/devices/$1/driver" 2>/dev/null)
    [ -n "$d" ] && basename "$d" || echo none
}
qemu_count() {
    c=$(pgrep -c qemu-system 2>/dev/null)
    printf '%s' "${c:-0}"
}
restore() {
    echo "=== restore ===" >> "$OUT/restore.log"
    sudo -n rmmod nvidia_drm 2>/dev/null
    sudo -n rmmod nvidia_modeset 2>/dev/null
    for b in $BDFS; do
        if [ "$(driver_of "$b")" = nvidia ]; then
            for attempt in 1 2 3; do
                sudo -n sh -c "echo $b > /sys/bus/pci/drivers/nvidia/unbind" >> "$OUT/restore.log" 2>&1
                [ "$(driver_of "$b")" != nvidia ] && break
                sleep 2
            done
        fi
    done
    sudo -n rmmod nvidia_uvm 2>/dev/null
    sudo -n rmmod nvidia >> "$OUT/restore.log" 2>&1
    for b in $BDFS; do
        sudo -n sh -c "echo $b > /sys/bus/pci/drivers/vfio-pci/bind" >> "$OUT/restore.log" 2>&1
        echo "$b -> $(driver_of "$b")" >> "$OUT/restore.log"
    done
    echo "qemu: $(qemu_count)" >> "$OUT/restore.log"
    echo "nvidia_rs: $(lsmod | grep -c '^nvidia_rs' || true)" >> "$OUT/restore.log"
}
trap restore EXIT INT TERM

bogus=0
for b in $BDFS; do
    [ "$(cat /sys/bus/pci/devices/$b/vendor)" = 0x10de ] || { echo "REFUSED: $b not NVIDIA"; bogus=1; }
    [ "$(driver_of "$b")" = vfio-pci ] || { echo "REFUSED: $b on $(driver_of "$b")"; bogus=1; }
done
[ "$(qemu_count)" = 0 ] || { echo "REFUSED: qemu running"; bogus=1; }
[ "$bogus" = 0 ] || exit 2

for b in $BDFS; do
    echo "$b" | sudo -n tee /sys/bus/pci/drivers/vfio-pci/unbind >/dev/null
done
sudo -n modprobe nvidia && echo "modprobe nvidia rc=0"
sudo -n modprobe nvidia_uvm && echo "modprobe nvidia_uvm rc=0"
cat /proc/driver/nvidia/version | tee "$OUT/version.txt"
for b in $BDFS; do echo "$b -> $(driver_of "$b")"; done | tee "$OUT/bound.txt"
timeout 30 nvidia-smi --query-gpu=index,name,pci.bus_id,clocks.max.sm,clocks.max.mem,memory.total --format=csv,noheader | tee "$OUT/nvidia-smi.txt"

for ordinal in $ORDINALS; do
    echo "=== CUDA_VISIBLE_DEVICES=$ordinal ==="
    # Sample the live clocks while the probe drives the card: a stock number is only
    # comparable if the stock driver actually left its idle P-state.
    (
        while :; do
            timeout 10 nvidia-smi --query-gpu=index,pci.bus_id,clocks.sm,clocks.mem,utilization.gpu,utilization.memory \
                --format=csv,noheader 2>/dev/null | sed "s/^/$(date -Is) /"
            sleep 2
        done
    ) >> "$OUT/clock-samples.txt" 2>/dev/null &
    sampler=$!
    sudo -n env CUDA_VISIBLE_DEVICES="$ordinal" LC_ALL=C \
        python3 "$PROBE" --llama "$LLAMA" --model "$MODEL" --label "stock-cuda$ordinal" \
        --out "$OUT/pd-stock-cuda$ordinal.json" \
        > "$OUT/pd-stock-cuda$ordinal.stdout" 2> "$OUT/pd-stock-cuda$ordinal.stderr"
    echo "probe rc=$?"
    kill "$sampler" 2>/dev/null
    wait "$sampler" 2>/dev/null
    sed 's/^CLOCK_PROBE //' "$OUT/pd-stock-cuda$ordinal.stderr" \
        | tail -n 1 > "$OUT/pd-stock-cuda$ordinal.marker.json"
    wc -c "$OUT/pd-stock-cuda$ordinal.marker.json"
done
echo "done"
