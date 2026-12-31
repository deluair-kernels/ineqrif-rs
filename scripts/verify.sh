#!/usr/bin/env bash
# Local CI verification suite for ineqrif-rs.
# 100% local execution — zero GitHub Actions hosted CI workflows.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "=== [1/6] Zero GitHub Actions Hosted CI Gate ==="
if [ -d ".github/workflows" ] && find ".github/workflows" -maxdepth 1 \( -name '*.yml' -o -name '*.yaml' \) | grep -q .; then
    echo "FAIL: Hosted GitHub Actions workflows found under .github/workflows/" >&2
    exit 1
fi
if [ -x "$HOME/dotfiles/bin/gh-actions-cost-guard" ]; then
    "$HOME/dotfiles/bin/gh-actions-cost-guard" "$ROOT_DIR"
fi
echo "  [PASS] Zero hosted CI workflows present."

echo "=== [2/6] Git Hygiene Gate ==="
if [ -d ".git" ]; then
    BAD_FILES="$(git ls-files | grep -E '(^\.status$|^\.prompt\.txt$|^\.runner\.sh$|^\.run\.log$|^\.events\.jsonl$|^\.last\.md$|\.DONE$)' || true)"
    if [ -n "$BAD_FILES" ]; then
        echo "FAIL: Runner artifacts tracked in git:" >&2
        echo "$BAD_FILES" >&2
        exit 1
    fi
fi
echo "  [PASS] Repository hygiene clean."

echo "=== [3/6] Rust Release Build & Unit/Invariant Tests (-D warnings) ==="
RUSTFLAGS="-D warnings" cargo test --release
RUSTFLAGS="-D warnings" cargo build --release --bins

echo "=== [4/6] CLI Subcommand Smoke Test ==="
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR" benchmarks/reference_bin' EXIT
./target/release/ineqrif-bench --export-stata-csv "$TMP_DIR/sample.csv"
./target/release/ineqrif ineq "$TMP_DIR/sample.csv" --y y --w w --group cat >/dev/null
./target/release/ineqrif oaxaca "$TMP_DIR/sample.csv" --y log_y --x x1,x2 --group grp --w w --ref pooled >/dev/null
./target/release/ineqrif rif "$TMP_DIR/sample.csv" --y log_y --x x1,x2 --fe fe1,fe2 --stat q50 --w w >/dev/null
./target/release/ineqrif dfl-oaxaca "$TMP_DIR/sample.csv" --y y --x x1,x2 --group grp --stat gini --w w >/dev/null
./target/release/ineqrif mobility "$TMP_DIR/sample.csv" --parent p_inc --child c_inc --w w >/dev/null
./target/release/ineqrif binscatter "$TMP_DIR/sample.csv" --x x1 --y log_y --controls x2 --w w --bins auto >/dev/null
cat > "$TMP_DIR/tracts.csv" <<'EOF'
g1,g2,g3
90,10,5
20,80,15
40,40,60
EOF
./target/release/ineqrif segregation "$TMP_DIR/tracts.csv" --groups g1,g2,g3 >/dev/null
echo "  [PASS] All 7 CLI subcommands succeeded."

echo "=== [5/6] Cross-Language Parity & Benchmark Regeneration (Rust vs C -O3 vs Python/SciPy vs Stata) ==="
if command -v uv >/dev/null 2>&1; then
    uv run --with numpy --with scipy python3 benchmarks/check.py
else
    python3 benchmarks/check.py
fi

echo "=== [6/6] Verify benchmarks/results.json Integrity ==="
test -s benchmarks/results.json
python3 -c '
import json
d = json.load(open("benchmarks/results.json"))
assert d["parity"]["rust_vs_c_o3"].startswith("PASS")
assert d["parity"]["rust_vs_python_numpy_scipy"].startswith("PASS")
assert d["host"]["timed_runs"] >= 7
assert len(d["workloads"]) >= 5
print("  [PASS] benchmarks/results.json validated:", len(d["workloads"]), "workloads,", d["host"]["timed_runs"], "timed runs.")
'

echo "=== ALL LOCAL VERIFICATION GATES PASSED ==="
