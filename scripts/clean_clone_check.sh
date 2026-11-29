#!/usr/bin/env bash
# Reproducibility check: copy what would be committed (tracked + untracked, not ignored) into a
# temp dir, build a fresh venv there (your .venv is untouched), run the pipeline, compare results.
#   scripts/clean_clone_check.sh
set -euo pipefail
src="$(cd "$(dirname "$0")/.." && pwd)"
tmp="$(mktemp -d)"
echo "clean copy in $tmp"
(cd "$src" && git ls-files -co --exclude-standard -z | rsync -a --from0 --files-from=- ./ "$tmp"/)
cd "$tmp"
if command -v uv >/dev/null; then
  uv venv -q .venv && uv pip install -q --python .venv/bin/python \
    -r requirements.txt -r requirements-dev.txt -e .
else
  python3 -m venv .venv && .venv/bin/python -m pip install -q \
    -r requirements.txt -r requirements-dev.txt -e .
fi
make data bench report readme
make lint test
for p in index run04 run09 run_comma benchmark; do test -s "site/$p.html" || { echo "missing $p"; exit 1; }; done
ls app/data/*.result.json >/dev/null
if [ -f "$src/site/benchmark.json" ]; then
  cmp -s site/benchmark.json "$src/site/benchmark.json" \
    && echo "benchmark.json identical to the working copy" \
    || echo "benchmark.json differs from the working copy (check numerically)"
fi
echo "clean-clone check passed in $tmp"
