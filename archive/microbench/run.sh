#!/usr/bin/env bash
# Run the Phase-0 microbenchmark + cost-model analysis.
#
# Default: build, prefer the faithful ggml IQ3_XXS harness (build/mb_ggml) when
# it was built, otherwise fall back to the dense layout-only proxy
# (build/mb_proxy). Results + calibrated cost model go to microbench/results/.
#
# Usage:
#   ./run.sh [--approach auto|ggml|proxy|both] [--out-dir DIR] [--quick]
#            [--ggml-root PATH] [--no-build] [harness options...]
#
# Any unrecognized option is passed through to the harness (mb_ggml / mb_proxy),
# e.g. --rows 1,2,4,8 --layers 4 --modes scattered,bundle --threads 1,4,8.
set -euo pipefail
cd "$(dirname "$0")"

approach="auto"
out_dir="results"
quick=0
no_build=0
ggml_root="${GGML_ROOT:-}"
pass_args=()

while [ $# -gt 0 ]; do
    case "$1" in
        --approach)
            [ $# -ge 2 ] || { echo "run.sh: --approach needs a value" >&2; exit 2; }
            approach="$2"; shift 2 ;;
        --out-dir|--out)
            [ $# -ge 2 ] || { echo "run.sh: $1 needs a value" >&2; exit 2; }
            out_dir="$2"; shift 2 ;;
        --quick)
            quick=1; shift ;;
        --ggml-root)
            [ $# -ge 2 ] || { echo "run.sh: --ggml-root needs a value" >&2; exit 2; }
            ggml_root="$2"; shift 2 ;;
        --no-build)
            no_build=1; shift ;;
        --help|-h)
            awk 'NR > 1 { if ($0 !~ /^#/) exit; sub(/^# ?/, ""); print }' "$0"
            exit 0 ;;
        *)
            pass_args+=("$1"); shift ;;
    esac
done

if [ "$no_build" -eq 0 ]; then
    if [ -n "$ggml_root" ]; then
        GGML_ROOT="$ggml_root" ./build.sh
    else
        ./build.sh
    fi
fi

have_ggml=0
if [ -x build/mb_ggml ]; then have_ggml=1; fi
have_proxy=0
if [ -x build/mb_proxy ]; then have_proxy=1; fi

if [ "$have_proxy" -eq 0 ] && [ "$have_ggml" -eq 0 ]; then
    echo "run.sh: no harness built; run ./build.sh first" >&2
    exit 1
fi

run_ggml=0
run_proxy=0
case "$approach" in
    auto)
        if [ "$have_ggml" -eq 1 ]; then run_ggml=1; else run_proxy=1; fi ;;
    ggml)
        if [ "$have_ggml" -eq 1 ]; then
            run_ggml=1
        else
            echo "run.sh: faithful harness build/mb_ggml not available." >&2
            echo "         Set GGML_ROOT (or GGML_INCLUDE_DIR + GGML_LIB_DIR) and rebuild," >&2
            echo "         or use --approach proxy / --approach auto." >&2
            exit 1
        fi ;;
    proxy)
        if [ "$have_proxy" -eq 1 ]; then run_proxy=1; else echo "run.sh: build/mb_proxy missing" >&2; exit 1; fi ;;
    both)
        if [ "$have_ggml" -eq 1 ]; then run_ggml=1; else echo "run.sh: ggml not available; running proxy only" >&2; fi
        if [ "$have_proxy" -eq 1 ]; then run_proxy=1; fi ;;
    *)
        echo "run.sh: unknown --approach '$approach' (want auto|ggml|proxy|both)" >&2
        exit 2 ;;
esac

mkdir -p "$out_dir"

default_args=(
    --rows 1,2,4,8,16,32
    --layers 4
    --experts 8
    --threads auto
    --modes scattered,bundle,bundle-hot
    --bundles 32
    --bundle-k 16
    --bundle-m 4
    --seed 1234
    --iters 0
    --warmup 2
    --target-ms 200
    --bw-probe-mb 256
)
if [ "$quick" -eq 1 ]; then
    default_args+=(--iters 2 --warmup 1 --bw-probe-mb 32)
fi

csvs=()
if [ "$run_ggml" -eq 1 ]; then
    echo "== running faithful ggml IQ3_XXS harness =="
    ./build/mb_ggml "${default_args[@]}" "${pass_args[@]}" --out "$out_dir/ggml.csv"
    csvs+=("$out_dir/ggml.csv")
    echo "wrote $out_dir/ggml.csv"
fi
if [ "$run_proxy" -eq 1 ]; then
    echo "== running dense layout-only proxy harness =="
    ./build/mb_proxy "${default_args[@]}" "${pass_args[@]}" --out "$out_dir/proxy.csv"
    csvs+=("$out_dir/proxy.csv")
    echo "wrote $out_dir/proxy.csv"
fi

echo "== calibrating cost model =="
python3 analyze.py "${csvs[@]}" --md "$out_dir/cost_model.md" --json "$out_dir/cost_model.json"
echo "wrote $out_dir/cost_model.md"
echo "wrote $out_dir/cost_model.json"
echo
echo "Done. Inspect $out_dir/cost_model.md and attach the CSV to reports/phase-0-microbench.md."
