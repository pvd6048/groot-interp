#!/bin/bash
# One groot-interp job; slurm/submit.sh submits it with the resources of a slice.
#   job.sbatch smoke|das|scrub [options of the tool]
set -uo pipefail
DIR="${SLURM_SUBMIT_DIR:-$PWD}"
[ -f "$DIR/slurm/env.sh" ] || { echo "submit with slurm/submit.sh"; exit 2; }
source "$DIR/slurm/env.sh" || exit 2
cd "$GI_PROJECT_DIR"
TOOL="$1"; shift
echo "=== $(date)  $TOOL $*  job ${SLURM_JOB_ID:-none} on $(hostname)"
if [ "$TOOL" = smoke ]; then exec bash slurm/smoke.sh "$@"; fi
bash slurm/check.sh --quick || exit 1
"$MAIN_PY" -u -m "groot_interp.$TOOL" "$@"
STATUS=$?
echo "=== $(date)  $TOOL $([ "$STATUS" = 0 ] && echo finished || echo "FAILED (exit $STATUS)")"
exit "$STATUS"
