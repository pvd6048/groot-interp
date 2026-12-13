"""head.py against GR00T's real action-head code (Gr00tN1d6ActionHead, pinned Isaac-GR00T), with a small
random-weight head: the fake of test_interp.py cannot notice a change of GR00T's own code. Needs GR00T's
environment, no checkpoint and no data; uses the GPU if there is one (seconds). slurm/check.sh runs it.
    $MAIN_PY tests/check_groot_head.py
"""
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gr00t.configs.model.gr00t_n1d6 import Gr00tN1d6Config
from gr00t.model.gr00t_n1d6.gr00t_n1d6 import Gr00tN1d6ActionHead
from gr00t.model.modules.embodiment_conditioned_mlp import CategorySpecificLinear
import torch
from transformers.feature_extraction_utils import BatchFeature

from groot_interp.das import Subspace
from groot_interp.head import DIT_BLOCK_KIND, VL, Obs, Patch, Site, sample_actions
from groot_interp.probe import shrink

DEV = "cuda" if torch.cuda.is_available() else "cpu"
B, M, S, D_VL, A, HORIZON, BLOCKS = 3, 10, 6, 64, 12, 20, 8

torch.manual_seed(0)
config = Gr00tN1d6Config(
    backbone_embedding_dim=D_VL, hidden_size=32, input_embedding_dim=48, max_state_dim=9, max_action_dim=A,
    action_horizon=HORIZON, max_num_embodiments=4,
    diffusion_model_cfg={**Gr00tN1d6Config().diffusion_model_cfg, "num_layers": BLOCKS, "num_attention_heads": 4,
                         "attention_head_dim": 12, "output_dim": 32})
head = Gr00tN1d6ActionHead(config).to(DEV).eval().requires_grad_(False)
with torch.no_grad():  # GR00T initialises these layers to ~0: the actions would be the noise, whatever the DiT does
    for m in head.modules():
        if isinstance(m, CategorySpecificLinear):
            m.W.normal_(std=m.W.shape[1] ** -0.5)
emb = torch.tensor([1, 2, 1], device=DEV)
state = torch.randn(B, 1, 9, device=DEV)

# A prompt in GR00T's order: instruction tokens, image tokens, end tokens, then padding; instructions of
# different lengths, so the rows are padded and the image tokens sit at different positions.
LEN = [2, 4, 3]
WIDTH = M + S + 2
raw, valid, is_image = torch.randn(B, WIDTH, D_VL, device=DEV), torch.zeros(B, WIDTH, dtype=torch.bool), torch.zeros(B, WIDTH, dtype=torch.bool)
for b, n in enumerate(LEN):
    is_image[b, n : n + M] = True
    valid[b, : n + M + 2] = True
valid, is_image = valid.to(DEV), is_image.to(DEV)


def split(features):
    """[image; text] as build_probe caches them."""
    images = torch.stack([features[b][is_image[b]] for b in range(B)])
    texts = [features[b][valid[b] & ~is_image[b]] for b in range(B)]
    text = torch.nn.utils.rnn.pad_sequence(texts, batch_first=True, padding_value=77.0)  # must be masked out
    mask = torch.arange(text.shape[1], device=DEV)[None] < torch.tensor([len(t) for t in texts], device=DEV)[:, None]
    return VL(images, text, mask)


def autocast(on):
    return torch.autocast(DEV, dtype=torch.bfloat16, enabled=on)


def relative(a, b, noise):
    """|a - b| relative to what the network added to the noise in b."""
    return float((a.float() - b.float()).norm() / (b.float() - noise[:, : b.shape[1]].float()).norm())


def test_sampler_equals_get_action():
    for amp, tol in ((False, 1e-5), (True, 0.05)):
        with torch.no_grad(), autocast(amp):
            backbone = BatchFeature(data={"backbone_features": raw.clone(), "backbone_attention_mask": valid, "image_mask": is_image})
            torch.manual_seed(1)
            ref = head.get_action(backbone, BatchFeature(data={"state": state, "embodiment_id": emb}))["action_pred"]
            torch.manual_seed(1)
            noise = torch.randn(ref.shape, dtype=ref.dtype, device=DEV)
            ours, _ = sample_actions(head, Obs(split(head.vlln(raw)), state), emb, noise)
        assert ref.shape == (B, HORIZON, A)
        err = relative(ours, ref, noise)
        print(f"  sampler vs GR00T's get_action on {DEV}, bf16 autocast {amp}: {err:.1e} relative")
        assert err < tol, err


def test_horizon_matters():
    """Why the probe samples the model's action_horizon: fewer action tokens give other first steps."""
    noise = torch.randn(B, HORIZON, A, device=DEV)
    obs = Obs(split(head.vlln(raw)), state)
    full, short = sample_actions(head, obs, emb, noise)[0][:, :8], sample_actions(head, obs, emb, noise[:, :8])[0]
    print(f"  first 8 of {HORIZON} action steps vs sampling only 8: {relative(short, full, noise):.2f} relative")
    assert relative(short, full, noise) > 1e-3


def test_block_kinds():
    """Which blocks read the text and the image tokens (DIT_BLOCK_KIND, the README's site table)."""
    noise, vl = torch.randn(B, HORIZON, A, device=DEV), split(head.vlln(raw))
    sites = [Site("attn", k) for k in range(BLOCKS)]
    steps1 = head.num_inference_timesteps
    head.num_inference_timesteps = 1
    try:
        for changed, kind in (("image", "x-image"), ("text", "x-text")):
            other = VL(vl.image + (changed == "image"), vl.text + (changed == "text"), vl.text_mask)
            base = sample_actions(head, Obs(vl, state), emb, noise, record=sites)[1]
            new = sample_actions(head, Obs(other, state), emb, noise, record=sites)[1]
            first = next(k for k in range(BLOCKS) if not torch.equal(base[sites[k]], new[sites[k]]))
            assert DIT_BLOCK_KIND[first % 4] == kind, (changed, first)
            # with the residual before the block held at its base value, only blocks of this kind still differ
            for k in range(1, BLOCKS):
                hold = [Patch(Site("resid", k - 1), Obs(vl, state))]
                held = sample_actions(head, Obs(other, state), emb, noise, patches=hold, record=[sites[k]])[1][sites[k]]
                assert torch.equal(held, base[sites[k]]) == (DIT_BLOCK_KIND[k % 4] != kind), (changed, k)
    finally:
        head.num_inference_timesteps = steps1


def test_patches_and_gradient():
    noise = torch.randn(B, HORIZON, A, device=DEV)
    vl, vl2 = split(head.vlln(raw)), split(head.vlln(raw.flip(-1)))
    base, source = Obs(vl, state), Obs(vl2, state)
    for amp in (False, True):
        with autocast(amp):
            clean, target = sample_actions(head, base, emb, noise)[0], sample_actions(head, source, emb, noise)[0]
            # nothing after the last block reads the observation, so swapping its residual is the whole swap
            last = sample_actions(head, base, emb, noise, patches=[Patch(Site("resid", BLOCKS - 1), source)])[0]
            assert relative(last, target, noise) < 1e-5 and relative(clean, target, noise) > 1e-2, (relative(last, target, noise), relative(clean, target, noise))
            for site in (Site("image"), Site("text"), Site("resid", 2), Site("attn", 4)):  # patching in itself: no change
                assert torch.equal(sample_actions(head, base, emb, noise, patches=[Patch(site, base)])[0], clean), site
        sub = Subspace(48, 4, seed=0).to(DEV)
        with autocast(amp):
            a = sample_actions(head, base, emb, noise, patches=[Patch(Site("resid", 2), source, "sub", sub())])[0]
        (a.float() - target.float()).square().sum().backward()
        grad = sub.lin.parametrizations.weight.original.grad
        assert grad is not None and bool(torch.isfinite(grad).all()) and float(grad.abs().sum()) > 0
    assert all(p.grad is None for p in head.parameters())


def test_shrink_changes_nothing():
    """bf16 linear weights (probe.shrink) give the same bits as autocast on fp32 ones, gradients included.
    Last test: it changes the head."""
    noise = torch.randn(B, HORIZON, A, device=DEV)
    base, source = Obs(split(head.vlln(raw)), state), Obs(split(head.vlln(raw.flip(-1))), state)

    def result():
        basis = Subspace(48, 4, seed=0)().detach().to(DEV).requires_grad_()
        with autocast(True):
            a = sample_actions(head, base, emb, noise, patches=[Patch(Site("resid", 2), source, "sub", basis)])[0]
        a.float().square().sum().backward()
        return a.detach(), basis.grad

    before = result()
    model = SimpleNamespace(backbone=object(), action_head=head)
    shrink(model)
    assert model.backbone is None and head.model.transformer_blocks[0].attn1.to_q.weight.dtype == torch.bfloat16
    after = result()
    assert torch.equal(before[0], after[0]) and torch.equal(before[1], after[1])


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok {name}", flush=True)
