"""Known-answer checks of DAS and causal scrubbing (groot_interp/) on a fake action head with GR00T
N1.6's calling conventions (state/action encoders and decoder taking an embodiment id, an alternating
x-text / self / x-image / self DiT with masked cross-attention, blocks with attn1).
Needs only torch (runs on CPU).   VLU_REPO=/path/to/vla-unlearning python tests/test_interp.py

The fake is built so the answers are known:
  * image features do not depend on the instruction, text features only on the instruction;
  * the instruction enters only through block 0's cross-attention and block 0 has no MLP, so after
    block 0 every difference between goals lies in a known (T-1)-dim subspace U of the residual.
"""
from pathlib import Path
import sys
from types import SimpleNamespace
import zlib

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vlu_env  # noqa: F401  first: vlu from VLU_REPO + its GR00T stand-ins (vlu.data is imported by build_probe)

import numpy as np
import torch
from torch import nn

import groot_interp.probe as probe_mod
from groot_interp.das import all_pairs, evaluate, random_basis, source_frames, train_basis
from groot_interp.head import Patch, Site, interchange
from groot_interp.probe import Probe, build_probe, clean_actions, run, site_dim
from groot_interp.scrub import Claim, resample, score
from vlu.tasks import instruction

probe_mod.AMP, probe_mod.CACHE_DTYPE = False, torch.float32  # exact fp32 on CPU
torch.set_num_threads(1)  # the fake is tiny: with more threads the tests spend minutes synchronising them
torch.manual_seed(0)
D_VL, D, H, A, DIMS, S_DIM, M = 12, 16, 4, 6, 3, 5, 3
TASKS = ["A", "B", "C", "D", "E"]
T, TRAIN, TEST = len(TASKS), 12, 4
TEXT_LEN = [2, 3, 4, 2, 3]
H_MODEL = 7  # the action steps the model samples, more than the demo chunk's H (GR00T: 50 vs 16)


class Attn(nn.Module):
    def __init__(self, cross: bool):
        super().__init__()
        self.q, self.kv = nn.Linear(D, D), nn.Linear(D_VL if cross else D, D)

    def forward(self, x, encoder_hidden_states=None, attention_mask=None):
        if encoder_hidden_states is None:
            return torch.tanh(self.q(x)) + self.kv(x).mean(dim=1, keepdim=True)
        m = attention_mask[..., None].to(x.dtype)
        pooled = (self.kv(encoder_hidden_states) * m).sum(dim=1, keepdim=True) / m.sum(dim=1, keepdim=True)
        return torch.tanh(self.q(x)) + pooled


class Block(nn.Module):
    def __init__(self, cross: bool, mlp: bool = True):
        super().__init__()
        self.attn1 = Attn(cross)
        self.ff = nn.Sequential(nn.Linear(D, D), nn.Tanh(), nn.Linear(D, D))
        if not mlp:
            nn.init.zeros_(self.ff[2].weight), nn.init.zeros_(self.ff[2].bias)

    def forward(self, h, attention_mask=None, encoder_hidden_states=None, encoder_attention_mask=None, temb=None):
        h = h + self.attn1(h, encoder_hidden_states, encoder_attention_mask)
        return h + self.ff(h)


class DiT(nn.Module):  # AlternateVLDiT's control flow
    def __init__(self):
        super().__init__()
        self.transformer_blocks = nn.ModuleList([Block(True, mlp=False), Block(False), Block(True), Block(False)])
        self.temb = nn.Embedding(1000, D)
        self.out = nn.Linear(D, D)

    def forward(self, hidden_states, encoder_hidden_states, timestep, image_mask, backbone_attention_mask, **_):
        h = hidden_states
        image, text = image_mask & backbone_attention_mask, ~image_mask & backbone_attention_mask
        for idx, block in enumerate(self.transformer_blocks):
            if idx % 2:
                h = block(h, temb=timestep)
            else:
                h = block(h, encoder_hidden_states=encoder_hidden_states, encoder_attention_mask=text if idx % 4 == 0 else image)
        return self.out(h)


class Embodied(nn.Module):  # (x, [timesteps,] embodiment_id) like GR00T's per-embodiment MLPs
    def __init__(self, i, o, temb=None):
        super().__init__()
        self.lin, self.temb = nn.Linear(i, o), temb

    def forward(self, x, *args):
        out = self.lin(x)
        if self.temb is not None:
            out = out + self.temb(args[0])[:, None]
        return out[:, None] if out.ndim == 2 else out


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = DiT()
        self.state_encoder = Embodied(S_DIM, D)
        self.action_encoder = Embodied(A, D, temb=nn.Embedding(1000, D))
        self.action_decoder = Embodied(D, A)
        self.vlln = nn.LayerNorm(D_VL)
        self.config = SimpleNamespace(add_pos_embed=False, use_alternate_vl_dit=True, action_horizon=H_MODEL)
        self.num_inference_timesteps, self.num_timestep_buckets = 3, 1000


def make_probe() -> Probe:
    n = T * (TRAIN + TEST)
    own = torch.arange(T).repeat_interleave(TRAIN + TEST)
    test = torch.tensor(([False] * TRAIN + [True] * TEST) * T)
    instr = 2 * torch.randn(T, max(TEXT_LEN), D_VL)
    text_mask = torch.arange(max(TEXT_LEN))[None] < torch.tensor(TEXT_LEN)[:, None]
    instr[~text_mask] = 100.0  # padding must be masked out
    action_mask = torch.zeros(n, H, A)
    action_mask[..., :DIMS] = 1
    return Probe(
        tasks=TASKS, frames=[(TASKS[o], k, 0) for k, o in enumerate(own.tolist())], own=own, test=test,
        image=torch.randn(n, 1, M, D_VL).expand(n, T, M, D_VL).clone(),
        text=instr[None].expand(n, T, -1, -1).clone(), text_mask=text_mask,
        state=torch.randn(n, S_DIM), embodiment_id=torch.zeros(n, dtype=torch.long),
        action=torch.randn(n, H, A) * action_mask, action_mask=action_mask, noise=torch.randn(n, H_MODEL, A),
    )


head, probe = Head().eval().requires_grad_(False), make_probe()
clean = clean_actions(head, probe)
N = len(probe.frames)
i_all = torch.arange(N)
other = (probe.own + 1) % T
close = lambda a, b, tol=1e-5: float((a - b).abs().max()) < tol  # noqa: E731

# Planted goal subspace after block 0: span of kv(text_t) - kv(text_0), masked means (bias cancels).
kv = head.model.transformer_blocks[0].attn1.kv
pooled = torch.stack([kv(probe.text[0, t, :TEXT_LEN[t]]).mean(dim=0) for t in range(T)])
U = torch.linalg.qr((pooled[1:] - pooled[0]).T)[0]  # (D, T-1)


def test_parsing():
    assert Site.parse("image") == Site("image") and str(Site.parse("dit.7.attn")) == "dit.7.attn"
    assert Site.parse("dit.12") == Site("resid", 12)
    for bad in ("dit", "dit.x", "vl.image", "dit.3.ff"):
        try:
            Site.parse(bad)
        except ValueError:
            continue
        raise AssertionError(bad)
    c = Claim.parse("dit.3:comp=frame")
    assert (c.site, c.part, c.preserve) == (Site("resid", 3), "comp", "frame") and str(c) == "dit.3:comp=frame"
    assert Claim.parse("image=task").part == "all"
    for bad in ("image", "image=goal", "dit.1:half=frame", "text:sub=task"):
        try:
            Claim.parse(bad)
        except ValueError:
            continue
        raise AssertionError(bad)
    try:
        Patch(Site("text"), torch.zeros(1), part="sub", basis=torch.eye(2))
    except ValueError:
        pass
    else:
        raise AssertionError("text sub-patch accepted")


def test_interchange():
    h, src, q = torch.randn(7, D), torch.randn(7, D), torch.linalg.qr(torch.randn(D, 4))[0]
    sub, comp = interchange(h, src, "sub", q), interchange(h, src, "comp", q)
    assert close(sub + comp, h + src)  # the two parts are complementary
    assert close(sub @ q, src @ q) and close(sub - sub @ q @ q.T, h - h @ q @ q.T)
    assert close(interchange(h, src, "sub", torch.eye(D)), src) and close(interchange(h, src, "comp", torch.eye(D)), h)
    assert close(interchange(h, src, "all", None), src)
    with torch.autocast("cpu", dtype=torch.bfloat16):  # the projection stays in fp32 under autocast
        assert torch.equal(interchange(h, src, "sub", q), sub) and torch.equal(interchange(h, src, "comp", q), comp)


def test_masking_and_hooks():
    noisy = Probe(**{**probe.__dict__, "text": probe.text.clone()})
    noisy.text[:, ~probe.text_mask] = -55.0
    assert close(clean_actions(head, noisy), clean)  # text padding has no effect
    for block in head.model.transformer_blocks:
        assert not block._forward_hooks and not block.attn1._forward_hooks  # run() leaves no hooks behind


def test_known_swaps():
    """Swapping everything that carries the goal from (frame i, goal Y) gives exactly the counterfactual."""
    want = clean[i_all, other]
    for site in (Site("text"), Site("attn", 0), Site("resid", 0), Site("resid", 3)):
        got = run(head, probe, i_all, probe.own, patches=[Patch(site, probe.obs(i_all, other))])[0]
        assert close(got, want), site
        # a patch from the base observation itself is a no-op
        assert close(run(head, probe, i_all, probe.own, patches=[Patch(site, probe.obs(i_all, probe.own))])[0], clean[i_all, probe.own])
    # the image tokens do not depend on the instruction: swapping them in from another goal changes nothing
    got = run(head, probe, i_all, probe.own, patches=[Patch(Site("image"), probe.obs(i_all, other))])[0]
    assert close(got, clean[i_all, probe.own])
    # the planted subspace alone carries the goal after block 0
    site = Site("resid", 0)
    got = run(head, probe, i_all, probe.own, patches=[Patch(site, probe.obs(i_all, other), "sub", U)])[0]
    assert close(got, want, 1e-4)
    assert float((clean[i_all, other] - clean[i_all, probe.own]).abs().mean()) > 0.05  # the goal matters at all


def test_das():
    site = Site("resid", 0)
    assert site_dim(head, probe, site) == D and site_dim(head, probe, Site("image")) == D_VL
    pairs = all_pairs(probe, True, "same", 0)
    assert len(pairs[0]) == T * TEST * (T - 1) and bool((pairs[2] != pairs[1]).all()) and bool((pairs[3] == pairs[0]).all())
    full = evaluate(head, probe, clean, site, "all", None, pairs)
    planted = evaluate(head, probe, clean, site, "sub", U, pairs)
    rand = evaluate(head, probe, clean, site, "sub", random_basis(D, T - 1, 1), pairs)
    assert full["effect"] > 0.999 and planted["effect"] > 0.999 and planted["iia"] == 1.0, (full, planted)
    assert rand["effect"] < 0.8, rand
    assert set(planted["pair_effect"]) == {f"{a}->{b}" for a in TASKS for b in TASKS if a != b}
    args = SimpleNamespace(seed=0, lr=0.05, batch=32, micro_batch=32, source="same", steps=300, log_every=100)
    q = train_basis(head, probe, clean, site, T - 1, args, "test")
    # --seed fixes the basis whatever ran before (a resumed run trains the same ones), and the parts of a batch
    # only change the memory, not the result
    short = SimpleNamespace(**{**vars(args), "steps": 10})
    torch.manual_seed(1)
    first = train_basis(head, probe, clean, site, 2, short, "seed")
    torch.manual_seed(2)
    assert torch.equal(first, train_basis(head, probe, clean, site, 2, short, "seed"))
    # at the default lr: Adam turns the round-off of a zero gradient (a rotation inside the subspace) into a full
    # step, so at this test's 0.05 the two drift apart by ~1e-2 although their gradients agree to 1e-7
    short.lr, parts = 1e-3, []
    for short.micro_batch in (32, 5):
        parts.append(train_basis(head, probe, clean, site, 2, short, "micro-batches"))
    assert close(parts[0] @ parts[0].T, parts[1] @ parts[1].T, 2e-4)
    learned = evaluate(head, probe, clean, site, "sub", q, pairs)
    # 1: the planted subspace; a random one gives (T-1)/D = 0.25. DAS need not recover all of U, only the
    # directions the rest of the network reads, so this is not expected to reach 1.
    overlap = float((U.T @ q).square().sum() / (T - 1))
    print(f"DAS: learned effect {learned['effect']:.4f} iia {learned['iia']:.3f}, overlap with planted {overlap:.3f}; "
          f"random effect {rand['effect']:.3f}")
    assert learned["effect"] > 0.98 and overlap > 0.5, (learned, overlap)
    assert close(q.T @ q, torch.eye(T - 1), 1e-4)
    # "other" sources: a frame of the goal's task from the same split
    j = source_frames(probe, pairs[0], pairs[2], "other", np.random.default_rng(0))
    assert bool((probe.own[j] == pairs[2]).all()) and bool((probe.test[j] == probe.test[pairs[0]]).all())


def test_resample():
    rng, idx = np.random.default_rng(0), probe.indices(True)
    j, t = resample(probe, idx, "frame", rng)
    assert bool((j == idx).all()) and bool((t != probe.own[idx]).all())
    j, t = resample(probe, idx, "task", rng)
    assert bool((j != idx).all()) and bool((probe.own[j] == probe.own[idx]).all()) and bool((t == probe.own[idx]).all())
    j, t = resample(probe, idx, "none", rng)
    assert bool((j != idx).all()) and bool((t == probe.own[j]).all()) and bool(probe.test[j].all())


def test_scrub():
    idx = probe.indices(True)
    site0 = Site("resid", 0)

    def rec(*claims, bases=None):
        return score(head, probe, clean, [Claim.parse(c) for c in claims], bases or {}, idx, 2, 0)

    true_hyps = [("text=task",), ("image=frame",), ("text=task", "image=frame"), ("dit.0:comp=frame",)]
    for hyp in true_hyps:
        r = rec(*hyp, bases={site0: U})
        assert r["recovered_pred"] > 0.999 and abs(r["recovered_loss"] - 1) < 1e-3 and r["D_scrub"] < 1e-8, (hyp, r)
    false = rec("text=frame")  # "the instruction does not matter"
    assert false["recovered_pred"] < 0.3, false
    rand = rec("dit.0:comp=frame", bases={site0: random_basis(D, T - 1, 3)})
    assert rand["recovered_pred"] < 0.9, rand
    print(f"scrub: false hypothesis recovered {false['recovered_pred']:.3f}, random-subspace {rand['recovered_pred']:.3f}")
    assert set(false["per_task"]) == set(TASKS)


# --- Probe building, against a fake GR00T that keeps GR00T's token order ---------------------------
IMG_ID, PAD_ID = 99, 0


class FakeGr00t(nn.Module):
    """prepare_input / backbone / get_action like Gr00tN1d6: prompt = [instruction tokens, image tokens,
    end token], right-padded; the image tokens see the instruction (causal LLM, instruction first)."""

    def __init__(self, head):
        super().__init__()
        self.action_head, self.embed = head, nn.Embedding(100, D_VL)
        self.backbone = self._backbone

    @property
    def device(self):
        return torch.device("cpu")

    def prepare_input(self, inputs):
        return inputs, inputs

    def _backbone(self, inputs):
        ids, mask = inputs["input_ids"], inputs["attention_mask"].bool()
        h = self.embed(ids)
        image = ids == IMG_ID
        text_mean = (h * (mask & ~image)[..., None]).sum(1, keepdim=True) / (mask & ~image).sum(1)[:, None, None]
        h = h + image[..., None] * (inputs["pixels"][:, None] + text_mean)  # image tokens: frame + instruction
        return {"backbone_features": h, "backbone_attention_mask": mask, "image_mask": image}

    @torch.no_grad()
    def get_action(self, inputs):  # Gr00tN1d6.get_action -> get_action_with_features, GR00T's token order
        head = self.action_head
        out = self.backbone(inputs)
        vl = head.vlln(out["backbone_features"])
        state = head.state_encoder(inputs["state"], inputs["embodiment_id"])
        actions = torch.randn((len(vl), head.config.action_horizon, A), dtype=vl.dtype, device=vl.device)
        n = head.num_inference_timesteps
        for step in range(n):
            ts = torch.full((len(vl),), int(step / n * head.num_timestep_buckets))
            sa = torch.cat([state, head.action_encoder(actions, ts, inputs["embodiment_id"])], dim=1)
            o = head.model(hidden_states=sa, encoder_hidden_states=vl, timestep=ts, image_mask=out["image_mask"],
                           backbone_attention_mask=out["backbone_attention_mask"])
            actions = actions + (1.0 / n) * head.action_decoder(o, inputs["embodiment_id"])[:, -actions.shape[1]:]
        return {"action_pred": actions}


def test_build_probe():
    import vlu.data

    episodes = {letter: [40 + 3 * e for e in range(10)] for letter in TASKS[:3]}  # 10 demos per task

    def load_demos(mcfg, letters):
        return {l: SimpleNamespace(letter=l, episodes=[[0] * n for n in episodes[l]],
                                   index=[(e, s) for e, n in enumerate(episodes[l]) for s in range(n - H + 1)]) for l in letters}

    def make_sample(processor, mcfg, demos, episode, step, text=None):
        return {"key": (demos.letter, episode, step), "text": text}

    def collate(samples):
        rows = [[1 + sum(map(ord, w)) % 90 for w in s["text"].split()] + [IMG_ID] * M + [98] for s in samples]
        width = max(map(len, rows))
        gens = [torch.Generator().manual_seed(zlib.crc32(repr(s["key"]).encode())) for s in samples]
        act_mask = torch.zeros(len(samples), H, A)
        act_mask[..., :DIMS] = 1
        return {"inputs": {
            "input_ids": torch.tensor([r + [PAD_ID] * (width - len(r)) for r in rows]),
            "attention_mask": torch.tensor([[1] * len(r) + [0] * (width - len(r)) for r in rows]),
            "pixels": torch.stack([torch.randn(D_VL, generator=g) for g in gens]),
            "state": torch.stack([torch.randn(S_DIM, generator=g) for g in gens]),
            "action": torch.stack([torch.randn(H, A, generator=g) for g in gens]) * act_mask,
            "action_mask": act_mask, "embodiment_id": torch.zeros(len(samples), dtype=torch.long)}}

    vlu.data.load_demos, vlu.data.make_sample = load_demos, make_sample
    model = FakeGr00t(Head()).eval()
    tasks = TASKS[:3]
    p = build_probe(model, SimpleNamespace(collator=collate), {}, tasks, train_per_task=6, test_per_task=3, early=0.5, chunk=4)
    assert p.meta["check_vs_get_action"] < 1e-5, p.meta  # cache + [image; text] order == GR00T's own sampler
    assert len(p.frames) == 3 * 9 and p.image.shape == (27, 3, M, D_VL)
    for (letter, e, s), o, t in zip(p.frames, p.own.tolist(), p.test.tolist()):
        assert tasks[o] == letter and (e % 5 == 4) == t and s < 0.5 * episodes[letter][e]
    lengths = [len(instruction(letter).split()) + 1 for letter in tasks]
    assert p.text_mask.sum(1).tolist() == lengths  # instruction tokens + end token, padding masked
    assert not close(p.image[:, 0], p.image[:, 1])  # image tokens depend on the instruction
    assert p.dims == DIMS
    # our sampler on the cache == GR00T's get_action on the raw batch, for every frame (own instruction),
    # with get_action's noise replaced by the frame's probe noise
    assert p.noise.shape == (27, H_MODEL, A) and p.action.shape == (27, H, A)
    ours = clean_actions(model.action_head, p)[torch.arange(len(p.frames)), p.own]
    randn = torch.randn
    for n, (letter, e, s) in enumerate(p.frames):
        inputs = collate([make_sample(None, None, SimpleNamespace(letter=letter), e, s, text=instruction(letter))])["inputs"]
        torch.randn = lambda *a, **k: p.noise[n : n + 1].clone()
        try:
            ref = model.get_action(inputs)["action_pred"][:, :H, :DIMS]
        finally:
            torch.randn = randn
        assert close(ours[n : n + 1], ref, 1e-5), n
    with torch.no_grad():
        model.action_head.action_decoder.lin.bias.fill_(float("nan"))
    try:
        build_probe(model, SimpleNamespace(collator=collate), {}, tasks, train_per_task=6, test_per_task=3, early=0.5, chunk=4)
    except RuntimeError:
        pass
    else:
        raise AssertionError("NaN actions passed the check against get_action")


def test_command_line():
    """das.main (train, then evaluate the saved basis) and scrub.main (with it), on the fake probe."""
    import json

    import groot_interp.das as das
    import groot_interp.scrub as scrub
    from vlu.nodes import Node

    node = Node.from_path("cli", "LA/LB")
    fake_load = lambda *a, **k: (node, SimpleNamespace(action_head=head), probe)  # noqa: E731
    das.load = scrub.load = fake_load
    common = ["--run", "cli", "--node", "LA/LB"]
    train = ["das", *common, "--sites", "image,dit.0", "--dims", "4", "--source", "same", "--steps", "150", "--lr", "0.05"]
    sys.argv = train
    das.main()
    out = node.dir / "interp" / "final"
    read = lambda: [json.loads(line) for line in (out / "das.jsonl").read_text().splitlines()]  # noqa: E731
    rows = read()
    assert [(r["site"], r["kind"]) for r in rows] == [("image", "full"), ("image", "random"), ("image", "das"),
                                                    ("dit.0", "full"), ("dit.0", "random"), ("dit.0", "das")]
    best = rows[-1]
    assert best["effect"] > 0.95 and rows[0]["effect"] < 0.01, rows  # image tokens carry no goal in the fake
    basis_file = out / "das" / "dit.0_k4.pt"
    # the same command again adds nothing; a job killed before the last basis was saved redoes just that one
    das.main()
    assert read() == rows
    basis, others = torch.load(basis_file)["basis"], (out / "das" / "image_k4.pt").stat().st_mtime_ns
    basis_file.unlink()
    (out / "das.jsonl").write_text("\n".join(json.dumps(r) for r in rows[:-1]) + "\n")
    torch.manual_seed(123)
    das.main()
    assert read() == rows and torch.equal(torch.load(basis_file)["basis"], basis)
    assert (out / "das" / "image_k4.pt").stat().st_mtime_ns == others
    # other settings never replace a saved basis silently
    sys.argv = [*train, "--seed", "1"]
    try:
        das.main()
    except ValueError as e:
        assert "seed 0 -> 1" in str(e), e
    else:
        raise AssertionError("a basis of another seed was accepted or replaced")
    assert torch.equal(torch.load(basis_file)["basis"], basis) and read() == rows
    # transfer: evaluated with the sources the basis was trained with, next to this node's ceiling
    sys.argv = ["das", *common, "--basis", str(basis_file)]
    das.main()
    transfer = read()[-1]
    assert transfer["kind"] == "transfer" and transfer["source"] == "same" and abs(transfer["effect"] - best["effect"]) < 1e-6
    assert len(read()) == len(rows) + 1  # the ceiling at dit.0 was there already
    # text is only swapped whole; with other-frame sources the same-frame ceiling is reported too
    sys.argv = ["das", *common, "--sites", "text", "--dims", "4"]
    das.main()
    text_rows = [json.loads(line) for line in (out / "das.jsonl").read_text().splitlines()][-2:]
    assert [(r["site"], r["kind"], r["source"]) for r in text_rows] == [("text", "full", "same"), ("text", "full", "other")]
    assert text_rows[0]["effect"] > 0.999 and text_rows[0]["seed"] == 0, text_rows
    sys.argv = ["scrub", *common, "--claim", "dit.0:comp=frame", "--basis", str(basis_file), "--resamples", "1"]
    scrub.main()
    row = json.loads((out / "scrub.jsonl").read_text().splitlines()[-1])
    # A learned basis swaps the goal in almost perfectly, but need not hold all of it (scrubbing its complement
    # tests completeness): well above a random subspace (~0.16), below the planted one (1.0).
    assert row["hypothesis"] == ["dit.0:comp=frame"] and 0.7 < row["recovered_pred"] < 0.999, row


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok {name}")
