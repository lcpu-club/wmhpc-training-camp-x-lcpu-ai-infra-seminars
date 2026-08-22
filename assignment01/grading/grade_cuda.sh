#!/usr/bin/env bash
# CUDA 题自动评测，产出 cuda_report.json 供 seminars-infra-judger 的 wmhpc1 adapter 消费。
# 用法: bash grading/grade_cuda.sh [输出目录，默认当前目录]
# 环境变量: ARCH=sm_80 指定编译架构（默认 native）；CUDA_CASE_TIMEOUT 单目标运行超时秒数（默认 120）
#
# 判定沿用 cuda/common.h 的约定：退出码只表达正确性，性能不影响通过与否。
# 报告格式: {"version":1,"items":[{"name","status","weight","cases_total","cases_passed"}]}
#   status ∈ pass / fail / compile_error / not_attempted
set -u

OUTDIR="${1:-.}"
OUTDIR="$(cd "$OUTDIR" && pwd)"
GRADING_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
A1="$(dirname "$GRADING_DIR")"
ARCH="${ARCH:-native}"
CASE_TIMEOUT="${CUDA_CASE_TIMEOUT:-120}"
LOGTMP="$(mktemp -d)"
trap 'rm -rf "$LOGTMP"' EXIT

items=()
add_item() { # name status weight cases_total cases_passed
    items+=("$(printf '{"name":"%s","status":"%s","weight":%s,"cases_total":%s,"cases_passed":%s}' \
        "$1" "$2" "$3" "$4" "$5")")
    echo "[$2] $1 ($5/$4)"
}

cd "$A1/cuda"

while read -r target weight; do
    case "$target" in ''|\#*) continue ;; esac
    if [ ! -f "$target.cu" ]; then
        add_item "$target" not_attempted "$weight" 1 0
        continue
    fi
    if ! make "bin/$target" ARCH="$ARCH" >"$LOGTMP/build.log" 2>&1; then
        echo "--- $target 编译失败，最后几行："
        tail -5 "$LOGTMP/build.log"
        add_item "$target" compile_error "$weight" 1 0
        continue
    fi
    if timeout "$CASE_TIMEOUT" "./bin/$target" >"$LOGTMP/run.log" 2>&1; then
        add_item "$target" pass "$weight" 1 1
    else
        echo "--- $target 运行未通过，最后几行："
        tail -5 "$LOGTMP/run.log"
        add_item "$target" fail "$weight" 1 0
    fi
done < "$GRADING_DIR/cuda_targets.txt"

# 压轴 2.9 saxpy：judge_saxpy.sh 自带 7 个测试点，按通过点数给部分分
SAXPY_WEIGHT=3
(cd m2_first_kernel && ARCH="$ARCH" bash judge_saxpy.sh saxpy.cu) >"$LOGTMP/saxpy.log" 2>&1
cat "$LOGTMP/saxpy.log"
if grep -q '找不到' "$LOGTMP/saxpy.log"; then
    add_item "m2_first_kernel/saxpy" not_attempted "$SAXPY_WEIGHT" 7 0
elif grep -q '编译失败' "$LOGTMP/saxpy.log"; then
    add_item "m2_first_kernel/saxpy" compile_error "$SAXPY_WEIGHT" 7 0
else
    npass="$(grep -c 'PASS' "$LOGTMP/saxpy.log" || true)"
    ntotal="$(grep -c '^n=' "$LOGTMP/saxpy.log" || true)"
    [ "$ntotal" -eq 0 ] && ntotal=7
    [ "$npass" -gt "$ntotal" ] && npass="$ntotal"
    status=fail
    [ "$npass" -eq "$ntotal" ] && status=pass
    add_item "m2_first_kernel/saxpy" "$status" "$SAXPY_WEIGHT" "$ntotal" "$npass"
fi

{
    printf '{"version":1,"items":['
    first=1
    for item in "${items[@]}"; do
        [ "$first" -eq 1 ] || printf ','
        printf '%s' "$item"
        first=0
    done
    printf ']}\n'
} >"$OUTDIR/cuda_report.json"
echo "cuda_report.json -> $OUTDIR"
