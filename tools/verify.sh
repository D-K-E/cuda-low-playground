#!/usr/bin/env bash
# Kit self-test: every solution passes (or is skipped on this GPU), every fresh stub compiles and fails.
# Builds stubs into build/stubs, so your own drills/NN_* files are never read or touched.
set -uo pipefail
cd "$(dirname "$0")/.."
python3 tools/gen_stubs.py --out build/stubs >/dev/null || exit 1
bad=0
for f in drills/solutions/[0-9][0-9]_*; do
  n=$(basename "$f" | cut -c1-2)
  out=$(bash tools/run.sh drills/solutions "$n" 2>&1); rc=$?
  if [ $rc -ne 0 ]; then echo "SOLUTION $n FAILED (exit $rc)"; echo "$out" | tail -n 15; bad=1; continue; fi
  if echo "$out" | grep -q SKIPPED; then echo "solution $n skipped: $(echo "$out" | grep SKIPPED)"; continue; fi
  out=$(bash tools/run.sh build/stubs "$n" 2>&1); rc=$?
  case $rc in
    1|2) echo "ok $n" ;;
    0) echo "STUB $n PASSES (it should fail)"; bad=1 ;;
    *) echo "STUB $n DOES NOT COMPILE (exit $rc)"; echo "$out" | tail -n 15; bad=1 ;;
  esac
done
[ $bad -eq 0 ] && echo "verify: all good" || { echo "verify: problems above"; exit 1; }
