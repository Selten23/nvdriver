#!/bin/sh
# Stage (and optionally launch) one perf-decomposition run from the perf-decompose
# worktree: our line (ed038cc3) plus the clock-parity harness options, with the
# decomposition probe staged as the clock probe.
#
#   sh pd-run.sh <tag> <gp100|gp104|dual> [launch] [extra prepare options...]
set -eu

w=/var/tmp/nvdriver-eval.fWGmQp/perf-decompose
old=/var/tmp/nvdriver-eval.fWGmQp/pascal-sync-c575fbe.Ld1T4d/pr453-e8a0ad25-physical.COY8dZ
qemu=/var/tmp/nvdriver-eval.fWGmQp/qemu-edu-local/bin/qemu-system-x86_64
llama=/srv/llm/llama.cpp/b12359-cuda
module="$w/kernel-open/nvidia_rs.ko"
probe=/var/tmp/nvdriver-eval.fWGmQp/pd-probe.py

tag=${1:?tag required}
card=${2:?card required}
shift 2
out=/tmp/pd-$tag
test ! -e "$out" || { echo "refusing: $out exists" >&2; exit 1; }
test -f "$module" || { echo "no module at $module" >&2; exit 1; }
test -f "$probe" || { echo "no probe at $probe" >&2; exit 1; }
sha=$(sha256sum "$module" | cut -d' ' -f1)

gp100_fw="$old/gp100/root/kmods/nvidia-rs/580.178.04/gp100.fw"
gp104_fw="$old/gp104/root/kmods/nvidia-rs/580.178.04/gp10x.fw"
case "$card" in
    gp100) cards=gp100; bdfs=0000:02:00.0; fws=$gp100_fw ;;
    gp104) cards=gp104; bdfs=0000:03:00.0; fws=$gp104_fw ;;
    dual)  cards="gp100 gp104"; bdfs="0000:02:00.0 0000:03:00.0"
           fws="$gp100_fw $gp104_fw" ;;
    *) echo "card must be gp100, gp104 or dual" >&2; exit 2 ;;
esac
bdf_args=
fw_args=
for b in $bdfs; do bdf_args="$bdf_args --host-bdf $b"; done
for f in $fws; do fw_args="$fw_args --firmware $f"; done

launch=0
extra=
for a in "$@"; do
    if [ "$a" = launch ]; then launch=1; else extra="$extra $a"; fi
done

# shellcheck disable=SC2086
python3 "$w/tools/vm/prepare_pascal_runtime.py" $cards \
    --expected-sha256 "$sha" $bdf_args --out "$out" \
    --qemu "$qemu" --module "$module" $fw_args \
    --cuda-smoke "$old/gp100/root/bin/cuda-smoke.py" \
    --clock-probe "$probe" \
    --model "$old/gp100/root/payload/model.gguf" \
    --llama-dir "$llama" \
    --perf-stage --perf-tokens 64 \
    --clock-timeout 600 --smoke-timeout 900 --model-timeout 400 --guest-timeout 1800 $extra

{
    printf 'tree=%s\nmodule=%s\nsha256=%s\ncard=%s\nbdf=%s\nfirmware=%s\nprobe=%s\n' \
        "$w" "$module" "$sha" "$cards" "$bdfs" "$fws" "$probe"
    printf 'probe_sha256=%s\n' "$(sha256sum "$probe" | cut -d' ' -f1)"
    printf 'head=%s\n' "$(git -C "$w" rev-parse HEAD 2>/dev/null || echo unknown)"
    printf 'base=%s\n' ed038cc3
} > "$out/source.txt"
echo "staged $out (sha256 $sha)"

if [ "$launch" = 1 ]; then
    {
        printf 'started=%s\n' "$(date -Is)"
        printf 'loadavg=%s\n' "$(cat /proc/loadavg)"
        printf 'wall_before=%s\n' "$(date +%s.%N)"
        ps -eo comm= | sort | uniq -c | sort -rn | head -8
    } >> "$out/source.txt"
    s=$(date +%s.%N)
    rc=0
    sudo -n timeout -k 10s 2400s sh "$out/launch.sh" > "$out/host.log" 2>&1 || rc=$?
    e=$(date +%s.%N)
    wall=$(awk -v a="$s" -v b="$e" 'BEGIN{printf "%.1f", b-a}')
    {
        printf 'launch_rc=%s\nwall_s=%s\nfinished=%s\n' "$rc" "$wall" "$(date -Is)"
        printf 'loadavg_after=%s\n' "$(cat /proc/loadavg)"
    } >> "$out/source.txt"
    echo "launch rc=$rc wall=${wall}s"
    tail -5 "$out/host.log" || true
fi
