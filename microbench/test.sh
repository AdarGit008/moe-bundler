#!/usr/bin/env bash
# Build and run the microbench unit/integration tests (no benchmark measurements).
set -euo pipefail
cd "$(dirname "$0")"

./build.sh

echo "== core unit tests =="
./build/mb_core_test

echo "== analyze.py tests =="
python3 tests/test_analyze.py

tmpdir="$(mktemp -d build/test.XXXXXX)"
trap 'rm -rf "$tmpdir"' EXIT

check_csv() {
    local csv="$1" approach="$2"
    python3 - "$csv" "$approach" <<'PY'
import csv, math, sys
path, approach = sys.argv[1], sys.argv[2]
rows = list(csv.DictReader(open(path)))
bench = [r for r in rows if r["kind"] == "bench"]
assert bench, "no bench rows"
assert all(r["approach"] == approach for r in rows), "approach column mismatch"
def cks(rows_, mode, nrows):
    m = [r for r in rows_ if r["kind"] == "bench" and r["mode"] == mode
         and int(r["rows"]) == nrows and int(r["threads"]) == 1]
    assert len(m) == 1, (mode, nrows, len(m))
    return float(m[0]["checksum"])
for r in (1, 4):
    a, b = cks(rows, "scattered", r), cks(rows, "bundle", r)
    assert abs(a - b) <= 1e-6 * max(1.0, abs(a)), (r, a, b)
    assert math.isfinite(a) and a != 0.0
assert cks(rows, "bundle-hot", 1) != cks(rows, "scattered", 1)
kinds = {r["kind"] for r in rows}
assert {"bench", "bandwidth", "overhead"} <= kinds, kinds
# rounds sanity
def rounds(mode):
    m = [r for r in rows if r["kind"] == "bench" and r["mode"] == mode][0]
    return float(m["rounds_per_layer"])
assert rounds("scattered") == 0.0
assert rounds("bundle-hot") == 1.0
assert 1.0 <= rounds("bundle") <= 8.0
PY
}

echo "== proxy smoke test (tiny shapes; layout invariance + CSV sanity) =="
./build/mb_proxy --layers 1 --rows 1,4 --experts 8 --threads 1,2 \
    --modes scattered,bundle,bundle-hot --bundles 32 --bundle-k 16 --bundle-m 1 \
    --iters 2 --warmup 1 --bw-probe-mb 8 --out "$tmpdir/proxy.csv"
check_csv "$tmpdir/proxy.csv" proxy
python3 analyze.py "$tmpdir/proxy.csv" --md "$tmpdir/proxy.md" --json "$tmpdir/proxy.json"
test -s "$tmpdir/proxy.md" && test -s "$tmpdir/proxy.json"

if [ -x build/mb_ggml ]; then
    echo "== ggml (faithful IQ3_XXS) smoke test =="
    ./build/mb_ggml --layers 1 --rows 1,4 --experts 8 --threads 1,2 \
        --modes scattered,bundle,bundle-hot --bundles 32 --bundle-k 16 --bundle-m 1 \
        --iters 2 --warmup 1 --bw-probe-mb 8 --out "$tmpdir/ggml.csv"
    check_csv "$tmpdir/ggml.csv" ggml
    python3 analyze.py "$tmpdir/ggml.csv" --md "$tmpdir/ggml.md" --json "$tmpdir/ggml.json"
    test -s "$tmpdir/ggml.md" && test -s "$tmpdir/ggml.json"
else
    echo "== ggml faithful harness not built; skipping ggml smoke test =="
fi

echo "ALL TESTS PASSED"
