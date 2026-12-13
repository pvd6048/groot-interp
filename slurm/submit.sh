#!/bin/bash
# Submit a job. SLICE is small (default: 24 GB, enough for every tool), medium or large.
#   bash slurm/submit.sh smoke [SLICE] [--run R --node N]     # first: checks + every tool at full size, briefly
#   bash slurm/submit.sh das   [SLICE] --run R --node N [options of groot_interp.das]
#   bash slurm/submit.sh scrub [SLICE] --run R --node N --claim ... [options of groot_interp.scrub]
# smoke without --run/--node uses the base model, so it needs no trained node. The log is
# groot-interp-<tool>-<job>.out in this repo. A das job that ran out of time continues when submitted again.
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
USAGE="usage: bash slurm/submit.sh smoke|das|scrub [small|medium|large] [--run R --node N ...]"
TOOL="${1:-}"
case "$TOOL" in smoke|das|scrub) shift ;; *) echo "$USAGE" >&2; exit 2 ;; esac
SLICE=small
if [ $# -gt 0 ] && [[ "$1" != --* ]]; then SLICE="$1"; shift; fi
case "$SLICE" in
    small)  GRES=1g.24gb CPUS=6  MEM=24G TIME=1-00:00:00 ;;
    medium) GRES=2g.48gb CPUS=12 MEM=48G TIME=2-00:00:00 ;;
    large)  GRES=4g.96gb CPUS=24 MEM=96G TIME=2-00:00:00 ;;
    *) echo "unknown slice '$SLICE'. $USAGE" >&2; exit 2 ;;
esac
[ "$TOOL" = smoke ] && TIME=02:00:00
source "$DIR/slurm/env.sh"

# Find out now, not after queueing, if the node has no weights on this machine.
RUN= NODE= WEIGHTS=final HAVE_NODE=0 ARGS=("$@")
for ((n = 0; n < ${#ARGS[@]}; n++)); do
    value="${ARGS[n+1]:-}"
    case "${ARGS[n]}" in
        --run) RUN="$value" ;; --node) NODE="$value"; HAVE_NODE=1 ;; --weights) WEIGHTS="$value" ;;
        --run=*) RUN="${ARGS[n]#*=}" ;; --node=*) NODE="${ARGS[n]#*=}"; HAVE_NODE=1 ;; --weights=*) WEIGHTS="${ARGS[n]#*=}" ;;
    esac
done
if [ "$TOOL" != smoke ] && { [ -z "$RUN" ] || [ "$HAVE_NODE" = 0 ]; }; then echo "--run and --node are needed. $USAGE" >&2; exit 2; fi
if [ "$TOOL" = smoke ] && [ -n "$NODE" ] && [ -z "$RUN" ]; then echo "--node needs --run. $USAGE" >&2; exit 2; fi
NODE="${NODE#/}" NODE="${NODE%/}"
if [ -n "$NODE" ]; then
    FILE=weights; [ "$WEIGHTS" = final ] || FILE="$WEIGHTS"
    if [ ! -f "$VLU_RUNS_DIR/$RUN/$NODE/$FILE.safetensors" ]; then
        echo "no weights at $VLU_RUNS_DIR/$RUN/$NODE/$FILE.safetensors. Trained nodes on this machine:" >&2
        FOUND=$(cd "$VLU_RUNS_DIR" 2>/dev/null && find . -name weights.safetensors -not -path './_archive/*' -printf '%h\n' | sort | sed 's|^\./|  --run |; s|\(--run [^/]*\)/|\1 --node |')
        echo "${FOUND:-  none}" >&2
        exit 1
    fi
fi

cd "$DIR"
exec sbatch --job-name="groot-interp-$TOOL" --output="groot-interp-$TOOL-%j.out" --partition="gpu_$SLICE" --qos="gpu_$SLICE" \
    --gres="gpu:$GRES:1" --cpus-per-gpu="$CPUS" --mem-per-gpu="$MEM" --time="$TIME" --export=ALL slurm/job.sbatch "$TOOL" "$@"
