#!/bin/bash
# Preflight in a GPU job: is what groot-interp needs from vla-unlearning there, and do the tests pass?
#   bash slurm/check.sh [--quick]      # --quick: without the tests (seconds)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$GI_PROJECT_DIR"
fail() { echo "CHECK FAILED: $1" >&2; exit 1; }
commit() { echo "$(git -C "$1" log -1 --format='%h %cd' --date=short 2>/dev/null || echo unknown)$(git -C "$1" diff --quiet 2>/dev/null || echo ' + uncommitted changes')"; }

echo "groot-interp $(commit "$GI_PROJECT_DIR"); vla-unlearning $(commit "$VLU_REPO") at $VLU_REPO; runs $VLU_RUNS_DIR"
nvidia-smi -L || true
[ -x "$MAIN_PY" ] || fail "no GR00T environment at $MAIN_PY (run vla-unlearning's scripts/setup_cluster.sh)"
HEAD=$(git -C "$GR00T_DIR" rev-parse HEAD)
[ "$HEAD" = "$GR00T_COMMIT" ] || fail "Isaac-GR00T is at $HEAD, not the pinned $GR00T_COMMIT that head.py copies"
[ -f "$VLU_DATA_DIR/libero_goal_no_noops_1.0.0_lerobot/meta/stats.json" ] || fail "LIBERO-Goal or its statistics missing in $VLU_DATA_DIR"
NPROC=$(ulimit -u)
[ "$NPROC" = unlimited ] || [ "$NPROC" -ge 1000 ] || fail "only $NPROC processes+threads allowed (ulimit -u): decoding the demos needs more"
"$MAIN_PY" -c "import torch; assert torch.cuda.is_available(), 'no GPU'; import groot_interp.das, groot_interp.scrub, vlu.data, vlu.model
print('torch', torch.__version__, torch.cuda.get_device_name(0), f'{torch.cuda.get_device_properties(0).total_memory / 2**30:.0f} GiB')" ||
    fail "groot_interp or vlu does not import in the GR00T environment"
if [ "${1:-}" != --quick ]; then
    LOG=$(mktemp)
    for t in tests/test_interp.py tests/check_groot_head.py; do
        if "$MAIN_PY" "$t" > "$LOG" 2>&1; then echo "PASS $t"; else tail -40 "$LOG"; fail "$t"; fi
    done
    rm -f "$LOG"
fi
echo "checks passed"
