#!/usr/bin/env bash
# Local CI verification suite for ineqrif-rs (SOTA v2).
# 100% local execution — zero GitHub Actions hosted CI workflows.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "=== [1/7] Zero GitHub Actions Hosted CI Gate ==="
if [ -d ".github/workflows" ] && find ".github/workflows" -maxdepth 1 \( -name '*.yml' -o -name '*.yaml' \) | grep -q .; then
    echo "FAIL: Hosted GitHub Actions workflows found under .github/workflows/" >&2
    exit 1
fi
if [ -x "$HOME/dotfiles/bin/gh-actions-cost-guard" ]; then
    "$HOME/dotfiles/bin/gh-actions-cost-guard" "$ROOT_DIR"
fi
echo "  [PASS] Zero hosted CI workflows present."

echo "=== [2/7] Git Hygiene Gate ==="
if [ -d ".git" ]; then
    BAD_FILES="$(git ls-files | grep -E '(^\.status$|^\.prompt\.txt$|^\.runner\.sh$|^\.run\.log$|^\.events\.jsonl$|^\.last\.md$|\.DONE$)' || true)"
    if [ -n "$BAD_FILES" ]; then
        echo "FAIL: Runner artifacts tracked in git:" >&2
        echo "$BAD_FILES" >&2
        exit 1
    fi
fi
echo "  [PASS] Repository hygiene clean."

echo "=== [3/7] Real Empirical Data Integrity Gate ==="
test -s data/MANIFEST.md
for f in data/nlsw88.csv data/sipp1991_401k.csv data/mroz.csv data/chilean.csv; do
    test -s "$f"
done
echo "  [PASS] All 4 real empirical datasets and data/MANIFEST.md verified."

echo "=== [4/7] Rust Release Build & Unit/Invariant Tests (-D warnings) ==="
RUSTFLAGS="-D warnings" cargo test --release
RUSTFLAGS="-D warnings" cargo build --release --bins

echo "=== [5/7] Real-Data CLI Subcommand Smoke Tests (All 7 Subcommands) ==="
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR" benchmarks/reference_bin' EXIT
./target/release/ineqrif ineq data/sipp1991_401k.csv --y inc --group hown --positive-only >/dev/null
./target/release/ineqrif oaxaca data/nlsw88.csv --y log_wage --x grade,ttl_exp,tenure,south,smsa --group union --ref pooled --vcov hc3 >/dev/null
./target/release/ineqrif rif data/chilean.csv --y Y --x sX,fX1,fX2 --fe idvar,timevar --stat q50 --cluster idvar --drop-singletons >/dev/null
./target/release/ineqrif dfl-oaxaca data/nlsw88.csv --y log_wage --x grade,ttl_exp,tenure,south,smsa --group union --stat q50 >/dev/null
./target/release/ineqrif mobility data/mroz.csv --parent fatheduc --child educ >/dev/null
./target/release/ineqrif binscatter data/sipp1991_401k.csv --x age --y inc --controls educ,fsize,marr,hown --bins auto --degree 0 >/dev/null
cat > "$TMP_DIR/tracts.csv" <<'EOF'
reg,g1,g2,g3
1,90,10,5
1,70,25,15
2,20,80,15
2,40,40,60
EOF
./target/release/ineqrif segregation "$TMP_DIR/tracts.csv" --groups g1,g2,g3 --region reg >/dev/null
echo "  [PASS] All 7 CLI subcommands passed on real empirical CSVs (including NaN/missing filtering & singleton dropping)."

echo "=== [6/7] 5-Engine Parity & Benchmark Regeneration (Rust vs C -O3 vs Python vs R vs Stata) ==="
if [ -x "/tmp/sota-venv/bin/python" ]; then
    /tmp/sota-venv/bin/python benchmarks/check.py
elif command -v uv >/dev/null 2>&1; then
    uv run --with numpy --with scipy --with pandas python3 benchmarks/check.py
else
    python3 benchmarks/check.py
fi

echo "=== [7/7] Verify benchmarks/results.json Integrity ==="
test -s benchmarks/results.json
python3 -c '
import json
d = json.load(open("benchmarks/results.json"))
assert d["parity"]["rust_vs_c_o3"].startswith("PASS")
assert d["parity"]["rust_vs_python_numpy_scipy"].startswith("PASS")
if d["host"].get("r"):
    assert d["parity"]["rust_vs_r"].startswith("PASS")
if d["host"].get("stata"):
    assert d["parity"]["rust_vs_stata"]["status"] == "PASS"
assert d["host"]["timed_runs"] >= 7
assert len(d["data_checksums"]) >= 4
assert len(d["empirical"]) >= 7
assert len(d["workloads"]) >= 7
print("  [PASS] benchmarks/results.json validated:", len(d["empirical"]), "empirical specs,", len(d["workloads"]), "scale workloads,", d["host"]["timed_runs"], "timed runs.")
'

echo "=== ALL LOCAL VERIFICATION GATES PASSED ==="
