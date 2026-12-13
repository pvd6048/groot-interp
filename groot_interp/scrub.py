"""Causal scrubbing (Chan et al. 2022) of hypotheses about how the goal reaches GR00T N1.6's actions.

A hypothesis is a list of claims, each "this activation only depends on <feature> of the input":
    SITE[:PART]=PRESERVE
        SITE      image, text, dit.K or dit.K.attn (groot_interp/head.py)
        PART      all (default); sub or comp: only the component inside / outside a DAS subspace
                  (from --basis, a file written by groot_interp.das for that site)
        PRESERVE  what the claim says the activation depends on; it is resampled from an input that
                  agrees on it and only on it:
                  frame  same frame and noise, another goal's instruction (claim: the goal does not matter here)
                  task   another frame of the same task, same instruction (claim: only the goal matters here)
                  none   a random other input (claim: nothing about the input matters; plain resampling ablation)
Each claim is resampled independently, and a hypothesis is scored by how much of the model's behaviour
survives (on the base frame with its own instruction, test demos by default):
    recovered_loss = (L_ablate - L_scrub) / (L_ablate - L_clean)   L: action MSE to the demo chunk
    recovered_pred = 1 - D_scrub / D_ablate                         D: action MSE to the clean prediction
where "ablate" resamples the same activations with PRESERVE=none. 1 means the hypothesis explains
the behaviour it touches; 0 means it is no better than destroying those activations. recovered_loss
is only meaningful when ablating clearly raises the loss (L_ablate - L_clean well above zero; check it
per task); recovered_pred is always defined and is the main number.
DAS and scrubbing answer different questions about a subspace: DAS whether swapping it in is
sufficient to change the goal, scrubbing its complement (SITE:comp=frame) whether it holds all of it.

Examples (the goal is the variable; LIBERO-Goal frames look alike across goals):
    # Does the instruction reach the actions only through the text tokens (not the image tokens,
    # which attend to the instruction inside the LLM)?
    python -m groot_interp.scrub --run goal_s0 --node LA/LB/LC --claim image=frame
    # Does a DAS subspace at dit.7 carry all of the goal there? (the rest of the residual is resampled
    # from the same frame under another goal)
    python -m groot_interp.scrub --run goal_s0 --node LA/LB/LC --claim dit.7:comp=frame \\
        --basis runs/goal_s0/LA/LB/LC/interp/final/das/dit.7_k4.pt
    # ... and does it carry only the goal? (the subspace is resampled from another frame of the same task)
    python -m groot_interp.scrub ... --claim dit.7:sub=task --basis ...

The input is the observation (frame and instruction). The sampler's noisy action chunk is shared: a
resampled DiT activation is computed on the resampled observation with the scrubbed run's own noisy
actions at that denoising step (groot_interp/head.py).
Simplification: every claim takes its activation from an unscrubbed pass on its resampled input (the
resampled inputs are not themselves scrubbed upstream, as full causal scrubbing would do for nested
claims). For claims at a single site, or claims about separate paths, this is the same thing.

Writes one line per hypothesis to <node dir>/interp/<weights>/scrub.jsonl.
"""

import argparse
from dataclasses import dataclass
import json

import numpy as np
import torch

from groot_interp.das import load_basis
from groot_interp.head import Patch, Site
from groot_interp.probe import Probe, add_probe_args, clean_actions, load, out_dir, run

PRESERVE = ("frame", "task", "none")
CHUNK = 64


@dataclass(frozen=True)
class Claim:
    site: Site
    part: str
    preserve: str

    @classmethod
    def parse(cls, text: str) -> "Claim":
        where, eq, preserve = text.partition("=")
        site, _, part = where.partition(":")
        part = part or "all"
        if not eq or preserve not in PRESERVE or part not in ("all", "sub", "comp"):
            raise ValueError(f"bad claim {text!r}: expected SITE[:all|sub|comp]=frame|task|none")
        site = Site.parse(site)
        if site.kind == "text" and part != "all":
            raise ValueError(f"bad claim {text!r}: the text site can only be resampled whole (instructions differ in length)")
        return cls(site, part, preserve)

    def __str__(self) -> str:
        return f"{self.site}" + (f":{self.part}" if self.part != "all" else "") + f"={self.preserve}"


def resample(probe: Probe, i: torch.Tensor, preserve: str, rng: np.random.Generator):
    """Source (frame j, instruction t) per base frame i (which runs with its own instruction), agreeing
    with it on `preserve` only. Sources come from the same split as i."""
    own, test = probe.own.cpu().numpy(), probe.test.cpu().numpy()
    T = len(probe.tasks)
    js, ts = [], []
    for a in i.tolist():
        if preserve == "frame":
            j, t = a, (own[a] + rng.integers(1, T)) % T
        else:
            pool = (test == test[a]) & (np.arange(len(own)) != a)
            if preserve == "task":
                pool &= own == own[a]
            j = rng.choice(np.nonzero(pool)[0])
            t = own[j]
        js.append(j)
        ts.append(t)
    return torch.tensor(js, device=i.device), torch.tensor(ts, device=i.device)


def scrubbed(head, probe: Probe, claims, bases: dict, i: torch.Tensor, rng, ablate: bool = False):
    """Actions on (frame i, own instruction) with every claim's activation resampled."""
    patches = []
    for c in claims:
        j, t = resample(probe, i, "none" if ablate else c.preserve, rng)
        basis = bases.get(c.site) if c.part != "all" else None
        patches.append(Patch(c.site, probe.obs(j, t), c.part, basis))
    return run(head, probe, i, probe.own[i], patches=patches)[0]


def _mse(a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return ((a - b).square() * mask).sum(dim=(1, 2)) / mask.sum(dim=(1, 2)).clamp_min(1)


@torch.no_grad()
def score(head, probe: Probe, clean, claims, bases, idx: torch.Tensor, resamples: int, seed: int) -> dict:
    dims = probe.dims
    sums = {k: torch.zeros(len(probe.tasks), dtype=torch.float64) for k in
            ("L_clean", "L_scrub", "L_ablate", "D_scrub", "D_ablate", "n")}
    for r in range(resamples):
        rng = np.random.default_rng([seed, r])
        for i in idx.split(CHUNK):
            gt, mask = probe.action[i, :, :dims], probe.action_mask[i, :, :dims]
            c = clean[i, probe.own[i]]
            s = scrubbed(head, probe, claims, bases, i, rng)
            a = scrubbed(head, probe, claims, bases, i, rng, ablate=True)
            values = {"L_clean": _mse(c, gt, mask), "L_scrub": _mse(s, gt, mask), "L_ablate": _mse(a, gt, mask),
                      "D_scrub": _mse(s, c, mask), "D_ablate": _mse(a, c, mask), "n": torch.ones(len(i), device=i.device)}
            task = probe.own[i].cpu()
            for k, v in values.items():
                sums[k].index_add_(0, task, v.double().cpu())

    def summary(sel) -> dict:
        m = {k: float(v[sel].sum() / sums["n"][sel].sum()) for k, v in sums.items() if k != "n"}
        m["recovered_loss"] = (m["L_ablate"] - m["L_scrub"]) / (m["L_ablate"] - m["L_clean"]) if m["L_ablate"] != m["L_clean"] else float("nan")
        m["recovered_pred"] = 1 - m["D_scrub"] / m["D_ablate"] if m["D_ablate"] > 0 else float("nan")
        return m

    every = torch.ones(len(probe.tasks), dtype=torch.bool)
    per_task = {}
    for t, letter in enumerate(probe.tasks):
        sel = torch.zeros_like(every)
        sel[t] = True
        if sums["n"][t] > 0:
            per_task[letter] = summary(sel)
    return {**summary(every), "per_task": per_task}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_probe_args(parser)
    parser.add_argument("--claim", action="append", required=True, help="SITE[:all|sub|comp]=frame|task|none (repeatable: one hypothesis)")
    parser.add_argument("--basis", action="append", default=[], help="DAS file (groot_interp.das) for :sub / :comp claims at its site")
    parser.add_argument("--split", choices=("test", "train", "all"), default="test")
    parser.add_argument("--resamples", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    claims = [Claim.parse(c) for c in args.claim]
    bases = {}
    for path in args.basis:
        saved = load_basis(path)
        site = Site.parse(saved["site"])
        if site in bases:
            raise ValueError(f"two --basis files for {site}: {bases[site][1]} and {path}")
        bases[site] = (saved["basis"], path)
    for c in claims:
        if c.part != "all" and c.site not in bases:
            raise ValueError(f"claim {c} needs --basis with a DAS file for site {c.site}")

    tasks = [t for t in args.tasks.split(",") if t] or None
    node, model, probe = load(args.run, args.node, args.weights, tasks, args.train_frames, args.test_frames, args.early)
    head = model.action_head
    dev = probe.noise.device
    clean = clean_actions(head, probe)
    idx = probe.indices(None if args.split == "all" else args.split == "test").to(dev)
    result = score(head, probe, clean, claims, {s: b.to(dev) for s, (b, _) in bases.items()}, idx, args.resamples, args.seed)
    row = {"hypothesis": [str(c) for c in claims], "bases": {str(s): str(p) for s, (_, p) in bases.items()},
           "node": str(node), "weights": args.weights, "split": args.split, "resamples": args.resamples,
           "seed": args.seed, "early": args.early, "train_frames": args.train_frames, "test_frames": args.test_frames,
           "action_horizon": probe.noise.shape[1], "tasks": probe.tasks, **result}
    out = out_dir(node, args)
    with (out / "scrub.jsonl").open("a") as f:
        f.write(json.dumps(row) + "\n")
    print(json.dumps({k: v for k, v in row.items() if k != "per_task"}, indent=2))
    for letter, m in result["per_task"].items():
        print(f"  task {letter}: recovered_loss {m['recovered_loss']:.3f}  recovered_pred {m['recovered_pred']:.3f}")


if __name__ == "__main__":
    main()
