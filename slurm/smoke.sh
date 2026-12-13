#!/bin/bash
# The smoke test, inside a GPU job (bash slurm/submit.sh smoke): the checks, then the real model and data through
# every tool. Few frames and steps, but DAS at its default batch and its most expensive site (dit.31), so the
# GPU memory and the time per step are those of a real run. Its effects are meaningless.
#   smoke.sh [--run R --node N]     # default: the base model
# The results go to the run _interp_smoke (the base model) or to <node>/interp/_smoke (a trained node), both
# deleted at the start.
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh" || exit 2
cd "$GI_PROJECT_DIR"
bash slurm/check.sh || exit 1
fail() { echo "SMOKE FAILED: $1"; exit 1; }

RUN=_interp_smoke NODE=
while [ $# -gt 0 ]; do
    case "$1" in --run) RUN="$2" ;; --node) NODE="$2" ;; *) fail "unknown option $1" ;; esac
    shift 2
done
[ -n "$NODE" ] || RUN=_interp_smoke   # the base model is the same in every run
NODE="${NODE#/}" NODE="${NODE%/}"
OUT="$VLU_RUNS_DIR/$RUN${NODE:+/$NODE}/interp/_smoke"
case "$OUT" in */interp/_smoke) rm -rf "$OUT" ;; *) fail "refusing to delete $OUT" ;; esac
mkdir -p "$(dirname "$OUT")"
COMMON=(--run "$RUN" --node "$NODE" --out "$OUT" --tasks A,B --train-frames 16 --test-frames 8)
DAS=("${COMMON[@]}" --sites dit.31 --dims 16 --steps 30 --log-every 10)
BASIS="$OUT/das/dit.31_k16.pt"

echo "=== $(date)  DAS"
"$MAIN_PY" -u -m groot_interp.das "${DAS[@]}" 2>&1 | tee "$OUT.log.tmp"; [ "${PIPESTATUS[0]}" = 0 ] || fail "das"
echo "=== $(date)  the same command again: it must find its work done"
"$MAIN_PY" -u -m groot_interp.das "${DAS[@]}" 2>&1 | grep "already done: dit.31 k=16 das" || fail "a rerun does not resume"
echo "=== $(date)  a saved basis, and causal scrubbing with it"
"$MAIN_PY" -u -m groot_interp.das "${COMMON[@]}" --basis "$BASIS" 2>&1 | grep '"kind": "transfer"' || fail "das --basis"
"$MAIN_PY" -u -m groot_interp.scrub "${COMMON[@]}" --claim image=frame --claim dit.31:comp=frame --basis "$BASIS" --resamples 1 || fail "scrub"
echo "=== $(date)  summary"
grep "^probe: .*check vs get_action\|^WARNING\|^peak GPU" "$OUT.log.tmp"
# dit.31 is the slowest site, so this is an upper bound (training only).
sed -n 's/^dit.31 k=16 step \([0-9]*\): .*(\([0-9.]*\)s)$/\1 \2/p' "$OUT.log.tmp" | tail -1 | awk \
    '{printf "%.2f s per training step: at most %.1f h for a default das run (7 sites x 3 dims x 1000 steps)\n", $2/$1, 21000*$2/$1/3600}'
rm -f "$OUT.log.tmp"
echo "=== $(date)  smoke test passed"
