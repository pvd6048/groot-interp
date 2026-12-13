# groot-interp

Causal analyses of how GR00T N1.6 represents and uses the **goal** on LIBERO-Goal: Distributed
Alignment Search (DAS) and causal scrubbing, on the checkpoints of
[vla-unlearning](https://github.com/pvd6048/vla-unlearning) (continual learning and unlearning runs).

The causal variable is the goal: LIBERO-Goal tasks share one scene, so the instruction alone says what
to do. The probe set pairs early frames of every task with every task's instruction; "frame i, goal Y"
is the model's own counterfactual (actions on frame i with instruction Y). Held-out demos are the test
split. The frozen VLM's output is cached once per (frame, instruction), so only the action head runs,
and its sampler is checked against GR00T's own `get_action` at start-up (fails above 10%).

```
groot_interp/
  head.py    the action head on cached VL features, with activation patching at a site
             (image / text VL tokens, DiT residual, DiT attention update), at every denoising step
  probe.py   the probe set: frames x instructions, VLM output cache, check against get_action
  das.py     DAS: a learned k-dim subspace that carries the goal (with full-swap and random controls)
  scrub.py   causal scrubbing: score hypotheses "this activation depends only on the frame / the goal"
tests/       known-answer checks on a fake GR00T-shaped action head (CPU); head.py against GR00T's own code
slurm/       cluster jobs: submit.sh (smoke, das, scrub), check.sh (preflight)
```

## Setup

Needs a vla-unlearning clone on its `main` branch (it provides `vlu`: GR00T loading, demos, the run
tree) set up as its README says; tested against `main` at `2798e83`. Nothing else to install. Put this
repo next to that clone, or set `VLU_REPO` in `slurm/env.local.sh` (see `slurm/env.sh`).

The trained nodes must be on the machine: `<VLU_RUNS_DIR>/<run>/<node>/weights.safetensors`.

## Running on the cluster

```bash
bash slurm/submit.sh smoke                                 # first, once: checks + every tool on the base model
bash slurm/submit.sh das --run goal_s0 --node LA/LB/LC     # options of the tools as below
bash slurm/submit.sh scrub --run goal_s0 --node LA/LB/LC --claim image=frame
```

Jobs go to a 24 GB slice (`gpu_small`); `medium` or `large` after the tool's name picks a bigger one. A
node without weights is refused before queueing, with the list of those that exist. A `das` job that ran
out of time continues from its last finished basis when the same command is submitted again.

## Running by hand (on a GPU)

```bash
source slurm/env.sh          # MAIN_PY, VLU_RUNS_DIR, PYTHONPATH with vlu and groot_interp
# DAS: is there a k-dim subspace at a site that carries the goal? (effect/IIA on held-out demos,
# plus the full-swap ceiling (kind "full", source "same") and a random-subspace control per site)
$MAIN_PY -m groot_interp.das --run goal_s0 --node LA/LB/LC --sites image,dit.0,dit.7,dit.15,dit.31 --dims 1,4,16
# the same subspace on the unlearned model: is goal B still represented / swappable there?
$MAIN_PY -m groot_interp.das --run goal_s0 --node LA/LB/LC/UB-ga --basis $VLU_RUNS_DIR/goal_s0/LA/LB/LC/interp/final/das/dit.7_k4.pt
# Causal scrubbing: "the instruction reaches the actions only through the text tokens"
$MAIN_PY -m groot_interp.scrub --run goal_s0 --node LA/LB/LC --claim image=frame
# "the DAS subspace holds all of the goal at dit.7"
$MAIN_PY -m groot_interp.scrub --run goal_s0 --node LA/LB/LC --claim dit.7:comp=frame \
    --basis $VLU_RUNS_DIR/goal_s0/LA/LB/LC/interp/final/das/dit.7_k4.pt
```

Tasks default to the ones the node has seen (the probe tasks A–E for the base model); `--tasks`
overrides. Results are appended to `<node>/interp/<weights>/das.jsonl` and `scrub.jsonl`; learned bases
go to `<node>/interp/<weights>/das/<site>_k<k>.pt`. Sites: `image`, `text` (VL tokens; `text` is only swapped whole), `dit.K`
(residual after DiT block K), `dit.K.attn` (its attention update; K % 4 = 0 attends to text, 2 to
images, odd blocks self-attend). Check `gap` first: near 0 means the node barely acts differently per
goal, and then nothing else in the row means anything.

Read a DAS `effect` against the `full` row with source `same` at the same site, not against 1: blocks after
the site read the instruction again, so even swapping the whole activation may not reach 1. A saved basis is
never replaced by one with other settings (seed, source, steps, tasks, ...) unless you pass `--overwrite`.

## Tests

```bash
VLU_REPO=/path/to/vla-unlearning python tests/test_interp.py   # torch only, CPU, seconds
$MAIN_PY tests/check_groot_head.py                             # GR00T's environment, no checkpoint or data
```

`VLU_REPO` defaults to `../vla-unlearning`. `test_interp.py` reuses that repo's GR00T stand-ins
(`tests/stubs.py`) and drives the tools on a fake action head with a planted goal subspace, so the right
answers are known. `check_groot_head.py` compares `head.py` with GR00T's own action-head code at random
weights. Neither can check anything that needs the real checkpoint or data: `slurm/submit.sh smoke` does.
