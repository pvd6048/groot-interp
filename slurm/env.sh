# Paths and environment of every groot-interp job. Source it; do not run it.
#   source slurm/env.sh
#
# groot-interp has no setup of its own: it runs in the GR00T environment, on the dataset and on the trained
# nodes of a vla-unlearning clone, whose slurm/env.sh this sources (it sets MAIN_PY, VLU_RUNS_DIR, ...).
# The clone is expected next to this repo; if it is elsewhere, put this in slurm/env.local.sh (git-ignored):
#   export VLU_REPO=/path/to/vla-unlearning

GI_PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export GI_PROJECT_DIR
[ -f "$GI_PROJECT_DIR/slurm/env.local.sh" ] && source "$GI_PROJECT_DIR/slurm/env.local.sh"
export VLU_REPO="${VLU_REPO:-$(dirname "$GI_PROJECT_DIR")/vla-unlearning}"
if [ ! -f "$VLU_REPO/slurm/env.sh" ]; then
    echo "no vla-unlearning clone at $VLU_REPO: set VLU_REPO in $GI_PROJECT_DIR/slurm/env.local.sh" >&2
    return 1
fi
source "$VLU_REPO/slurm/env.sh"
export PYTHONPATH="$GI_PROJECT_DIR:$PYTHONPATH"

# Slurm copies the login node's soft limit of 200 processes+threads per user into the job. Decoding the demo
# videos starts one thread per CPU; past the limit that fails as "Cannot allocate memory: avcodec_open2(libdav1d)".
ulimit -S -u "$(ulimit -H -u)" 2>/dev/null || true
