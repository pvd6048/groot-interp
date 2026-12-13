"""Distributed Alignment Search (Geiger et al. 2023) for the goal variable of GR00T N1.6 on LIBERO-Goal.

Question: is there a k-dimensional subspace of an activation (a site, groot_interp/head.py) that
carries the goal, i.e. replacing just that subspace with its value under another goal makes the
policy act for that goal?

Interchange intervention, for base pair (frame i, instruction X) and source pair (frame j, instruction Y):
    h <- h + (h_src - h) Q Q^T            Q: (D, k), orthonormal columns, learned
run at the site on every token and denoising step (h_src is computed on the source observation with
the same noisy actions, groot_interp/head.py). The target is the model's own counterfactual,
the actions of (frame i, instruction Y) with frame i's sampling noise. Q is trained to minimise
    sum ||a_int - a_cf||^2 / sum ||a_base - a_cf||^2      (actions in the normalized space, valid dims)
Sources (--source): "other" (default), a frame of task Y from another demo, so the subspace must carry
the goal without the frame; "same", frame i itself, so only the instruction differs.

Reported on held-out demos (and on the training frames), per site and k:
    effect   1 - sum||a_int - a_cf||^2 / sum||a_base - a_cf||^2   (1: acts fully for goal Y; 0: no change)
    iia      share of pairs whose intervened actions are closer to a_cf than to a_base
    pair_effect  effect per (X -> Y), e.g. how well B can be swapped in or out
    gap      mean ||a_base - a_cf||^2 / mean ||a_base||^2: how differently the model acts per goal at all;
             near 0 (e.g. the base model) makes the other numbers meaningless
with two controls: the whole activation swapped (kind "full") and a random k-dim subspace. The ceiling is
the full swap with source "same"; with --source other a second "full" row uses those sources, and is lower
where the activation also carries the frame. Even the ceiling can be below 1 at a DiT site: later blocks
read the text and image tokens again, and those still carry goal X.

    python -m groot_interp.das --run goal_s0 --node LA/LB/LC --sites image,dit.0,dit.7,dit.15,dit.31 --dims 1,4,16
    # a subspace learned on one checkpoint, evaluated on another (e.g. after unlearning B)
    python -m groot_interp.das --run goal_s0 --node LA/LB/LC/UB-ga --basis runs/goal_s0/LA/LB/LC/interp/final/das/dit.7_k4.pt

Writes <node dir>/interp/<weights>/das/<site>_k<k>.pt (basis, metrics, settings) and one line per result
to <node dir>/interp/<weights>/das.jsonl. Rerunning the same command carries on after the last finished
basis. A basis trained with other settings is never overwritten unless --overwrite is given.
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn.utils import parametrizations

from groot_interp.head import Patch, Site
from groot_interp.probe import Probe, add_probe_args, clean_actions, load, out_dir, run, site_dim

EVAL_CHUNK = 64
# What identifies a row of das.jsonl: a rerun skips the rows that are already there.
ROW_ID = ("site", "k", "kind", "basis_file", "node", "weights", "tasks", "source", "seed", "early", "train_frames",
          "test_frames", "action_horizon", "steps", "batch", "lr")


class Subspace(nn.Module):
    """A (D, k) matrix with orthonormal columns (PyTorch's orthogonal parametrization)."""

    def __init__(self, dim: int, k: int, seed: int):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.lin = nn.Linear(k, dim, bias=False)
        with torch.no_grad():
            self.lin.weight.copy_(torch.linalg.qr(torch.randn(dim, k, generator=gen))[0])
        with torch.random.fork_rng(devices=[]):  # it completes the basis to (D, D) with global random numbers
            torch.manual_seed(seed)
            parametrizations.orthogonal(self.lin, "weight")

    def forward(self) -> torch.Tensor:
        return self.lin.weight


def random_basis(dim: int, k: int, seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return torch.linalg.qr(torch.randn(dim, k, generator=gen))[0]


def source_frames(probe: Probe, i: torch.Tensor, y: torch.Tensor, mode: str, rng: np.random.Generator) -> torch.Tensor:
    """Source frame per pair: i itself ("same") or a random frame of task y from the same split as i ("other")."""
    if mode == "same":
        return i
    own, test = probe.own.cpu().numpy(), probe.test.cpu().numpy()
    pools = {}
    out = []
    for a, b in zip(i.tolist(), y.tolist()):
        key = (b, test[a])
        if key not in pools:
            pools[key] = np.nonzero((own == b) & (test == test[a]))[0]
        out.append(rng.choice(pools[key]))
    return torch.tensor(out, device=i.device)


def all_pairs(probe: Probe, test: bool, mode: str, seed: int):
    """Every frame of the split with every other goal: (i, x, y, j)."""
    i_list, y_list = [], []
    for i in probe.indices(test).tolist():
        for y in range(len(probe.tasks)):
            if y != int(probe.own[i]):
                i_list.append(i)
                y_list.append(y)
    dev = probe.own.device
    i, y = torch.tensor(i_list, device=dev), torch.tensor(y_list, device=dev)
    return i, probe.own[i], y, source_frames(probe, i, y, mode, np.random.default_rng(seed))


def random_pairs(probe: Probe, idx: torch.Tensor, n: int, mode: str, rng: np.random.Generator):
    i = idx[torch.from_numpy(rng.integers(len(idx), size=n)).to(idx.device)]
    x = probe.own[i]
    shift = torch.from_numpy(rng.integers(1, len(probe.tasks), size=n)).to(idx.device)
    y = (x + shift) % len(probe.tasks)  # uniform over the other goals
    return i, x, y, source_frames(probe, i, y, mode, rng)


def intervened(head, probe, site, i, x, y, j, part, basis):
    return run(head, probe, i, x, patches=[Patch(site, probe.obs(j, y), part, basis)])[0]


@torch.no_grad()
def evaluate(head, probe: Probe, clean, site: Site, part: str, basis, pairs) -> dict:
    i_all, x_all, y_all, j_all = pairs
    T = len(probe.tasks)
    num, den, closer, count = (torch.zeros(T, T, dtype=torch.float64) for _ in range(4))
    base_sq = 0.0
    for sl in torch.arange(len(i_all)).split(EVAL_CHUNK):
        i, x, y, j = i_all[sl], x_all[sl], y_all[sl], j_all[sl]
        a = intervened(head, probe, site, i, x, y, j, part, basis)
        cf, base = clean[i, y], clean[i, x]
        n = (a - cf).square().sum(dim=(1, 2)).double().cpu()
        d = (base - cf).square().sum(dim=(1, 2)).double().cpu()
        c = ((a - cf).flatten(1).norm(dim=1) < (a - base).flatten(1).norm(dim=1)).double().cpu()
        base_sq += float(base.square().sum())
        for k in range(len(i)):
            xk, yk = int(x[k]), int(y[k])
            num[xk, yk] += n[k]
            den[xk, yk] += d[k]
            closer[xk, yk] += c[k]
            count[xk, yk] += 1
    letters = probe.tasks
    pair_effect = {f"{letters[a]}->{letters[b]}": float(1 - num[a, b] / den[a, b])
                   for a in range(T) for b in range(T) if count[a, b] > 0 and den[a, b] > 0}
    return {
        "effect": float(1 - num.sum() / den.sum()),
        "iia": float(closer.sum() / count.sum()),
        "gap": float(den.sum() / base_sq),
        "pairs": int(count.sum()),
        "pair_effect": pair_effect,
    }


def train_basis(head, probe: Probe, clean, site: Site, k: int, args, log_prefix: str) -> torch.Tensor:
    """The learned (D, k) basis. Each step's batch runs in parts of args.micro_batch pairs, whose gradients
    add up to the whole batch's (up to round-off): the size of the parts only sets the GPU memory."""
    dev = probe.noise.device
    sub = Subspace(site_dim(head, probe, site), k, seed=args.seed).to(dev)
    opt = torch.optim.Adam(sub.parameters(), lr=args.lr)
    rng = np.random.default_rng([args.seed, k])
    train = probe.indices(test=False)
    running, t0 = 0.0, time.time()
    for step in range(1, args.steps + 1):
        i, x, y, j = random_pairs(probe, train, args.batch, args.source or "other", rng)
        scale = (clean[i, x] - clean[i, y]).square().sum().clamp_min(1e-8)
        basis = sub()
        leaf = basis.detach().requires_grad_()  # collects the parts' gradients
        loss = 0.0
        for part in torch.arange(len(i), device=dev).split(args.micro_batch):
            a = intervened(head, probe, site, i[part], x[part], y[part], j[part], "sub", leaf)
            part_loss = (a - clean[i[part], y[part]]).square().sum() / scale
            part_loss.backward()
            loss += float(part_loss)
        if not np.isfinite(loss):
            raise RuntimeError(f"{log_prefix} step {step}: the loss is {loss}")
        opt.zero_grad(set_to_none=True)
        basis.backward(leaf.grad)
        opt.step()
        running += loss
        if step % args.log_every == 0:
            print(f"{log_prefix} step {step}: loss {running / args.log_every:.4f} ({time.time() - t0:.1f}s)", flush=True)
            running = 0.0
    return sub().detach().float()


def save(path, basis, site, k, metrics, probe: Probe, settings: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save({"site": str(site), "k": k, "basis": basis.cpu(), "metrics": metrics, "settings": settings,
                "probe": probe.meta}, tmp)
    tmp.replace(path)


def load_basis(path) -> dict:
    """A file written by save()."""
    saved = torch.load(path, map_location="cpu")
    if "settings" not in saved:
        raise ValueError(f"{path} is from an older version, which sampled only the demo chunk's 16 action steps "
                         "instead of the model's own 50: train it again (--overwrite)")
    return saved


def finished(path: Path, settings: dict) -> bool:
    """Is the basis of these settings at `path`? An error if it holds one trained with other settings."""
    if not path.exists():
        return False
    old = load_basis(path)["settings"]
    changed = [f"{key} {old.get(key)} -> {settings.get(key)}" for key in {**old, **settings} if old.get(key) != settings.get(key)]
    if changed:
        raise ValueError(f"{path} was trained with other settings ({', '.join(changed)}): move it away, or give "
                         "--overwrite to replace it")
    return True


def row_id(row: dict) -> str:
    return json.dumps([row.get(key) for key in ROW_ID])


def read_rows(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text().splitlines() if path.exists() else []:
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:  # cut off when a job was killed
            print(f"skipping an unreadable line of {path}", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_probe_args(parser)
    parser.add_argument("--sites", default="image,dit.0,dit.3,dit.7,dit.15,dit.23,dit.31")
    parser.add_argument("--dims", default="1,4,16", help="subspace sizes k")
    parser.add_argument("--source", choices=("other", "same"), default=None,
                        help="default: other; with --basis, the source the basis was trained with")
    parser.add_argument("--basis", action="append", default=[], help="evaluate a saved basis instead of training (repeatable)")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--micro-batch", type=int, default=16, help="pairs per backward pass: fewer need less GPU memory, the gradient is the same")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--overwrite", action="store_true", help="train again, replacing the saved bases of these sites and dims")
    args = parser.parse_args()
    # Read everything the user typed before the slow part, so that mistakes fail at once.
    sites = [Site.parse(s) for s in args.sites.split(",")]
    dims = [int(k) for k in args.dims.split(",")]
    saved_bases = [(path, load_basis(path)) for path in args.basis]

    tasks = [t for t in args.tasks.split(",") if t] or None
    node, model, probe = load(args.run, args.node, args.weights, tasks, args.train_frames, args.test_frames, args.early)
    head = model.action_head
    out = out_dir(node, args)
    log = out / "das.jsonl"

    common = {"tasks": probe.tasks, "seed": args.seed, "early": args.early, "train_frames": args.train_frames,
              "test_frames": args.test_frames, "action_horizon": probe.noise.shape[1]}
    written = {row_id(row) for row in read_rows(log)}

    def report(row: dict, metrics) -> None:
        """Append `row` with metrics() (computed only if needed), unless the file already has it."""
        row = {**common, **row, "node": str(node), "weights": args.weights}
        if row_id(row) in written and not args.overwrite:
            print(f"already done: {row['site']} k={row['k']} {row['kind']} (source {row['source']})", flush=True)
            return
        row.update(metrics())
        with log.open("a") as f:
            f.write(json.dumps(row) + "\n")
        written.add(row_id(row))
        print(json.dumps({k: v for k, v in row.items() if k != "pair_effect"}), flush=True)

    def test_pairs(source: str):
        return all_pairs(probe, True, source, args.seed)

    if args.basis:  # evaluate saved bases on this checkpoint
        clean = clean_actions(head, probe)
        for path, saved in saved_bases:
            site, basis, trained = Site.parse(saved["site"]), saved["basis"].to(probe.noise.device), saved["settings"]
            source = args.source or trained["source"]
            report({"site": str(site), "k": site_dim(head, probe, site), "kind": "full", "source": "same"},  # this node's ceiling
                   lambda: evaluate(head, probe, clean, site, "all", None, test_pairs("same")))
            report({"site": str(site), "k": saved["k"], "kind": "transfer", "source": source, "basis_file": str(path),
                    "basis_tasks": trained["tasks"], "basis_source": trained["source"]},
                   lambda: evaluate(head, probe, clean, site, "sub", basis, test_pairs(source)))
        return

    source = args.source or "other"
    training = {"steps": args.steps, "batch": args.batch, "lr": args.lr}
    settings = {**common, "source": source, **training}
    site_dims = {site: site_dim(head, probe, site) for site in sites}  # fails for a block the DiT does not have
    done = {(site, k): not args.overwrite and finished(out / "das" / f"{site}_k{k}.pt", settings)
            for site in sites if site.kind != "text" for k in dims}
    clean = clean_actions(head, probe)
    for site in sites:
        dim = site_dims[site]
        for src in dict.fromkeys(("same", source)):  # "same" is the ceiling
            report({"site": str(site), "k": dim, "kind": "full", "source": src},
                   lambda: evaluate(head, probe, clean, site, "all", None, test_pairs(src)))
        if site.kind == "text":
            print("text: only swapped whole (instructions differ in length), no subspaces", flush=True)
            continue
        for k in dims:
            rand = random_basis(dim, k, seed=args.seed + 1).to(probe.noise.device)
            report({"site": str(site), "k": k, "kind": "random", "source": source},
                   lambda: evaluate(head, probe, clean, site, "sub", rand, test_pairs(source)))
            path = out / "das" / f"{site}_k{k}.pt"
            if not done[site, k]:
                basis = train_basis(head, probe, clean, site, k, args, log_prefix=f"{site} k={k}")
                metrics = {"test": evaluate(head, probe, clean, site, "sub", basis, test_pairs(source)),
                           "train": evaluate(head, probe, clean, site, "sub", basis, all_pairs(probe, False, source, args.seed))}
                save(path, basis, site, k, metrics, probe, settings)
            metrics = load_basis(path)["metrics"]
            report({"site": str(site), "k": k, "kind": "das", "source": source, **training},
                   lambda: {**metrics["test"], "train_effect": metrics["train"]["effect"]})
    if torch.cuda.is_available():
        print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)


if __name__ == "__main__":
    main()
