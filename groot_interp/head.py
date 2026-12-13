"""GR00T N1.6's action head as a function of cached VL features, with activation patching.

The VLM is frozen in every analysis here, so its output is computed once per (frame, instruction)
(groot_interp/probe.py) and only the action head is run: its 4-step Euler sampler, written out like
Gr00tN1d6ActionHead.get_action_with_features (pinned Isaac-GR00T) but with gradients enabled, so a
DAS subspace can be trained through it. probe.build_probe checks it against GR00T's get_action.

VL features are passed as [image tokens; text tokens]. The DiT's cross-attention has no positional
embedding on its keys (positional_embeddings=None), so the order does not change the output, and the
image tokens sit at the same positions whatever the instruction's length.

Sites (where an activation is read or replaced):
    image        VL features of the image tokens (after the VL layer norm), every token
    text         VL features of the non-image tokens; only swapped whole (instructions differ in length)
    dit.K        the DiT's residual stream after block K, every state and action token
    dit.K.attn   block K's attention update (x-text, x-image or self, by K % 4), before the residual add

A patch takes a site's activation from a source input: an observation (VL features and robot state).
At a DiT site the source activation is recomputed at every denoising step by running the DiT on the
source observation with the patched run's own noisy actions and timestep. The noisy action chunk is
treated as the sampler's state, not as input: a source differs from the base run only in what it
observes and is told, never in where the denoising currently is. (A separate clean run of the
source would also carry its own goal through its denoising trajectory into every site.)
"""

from dataclasses import dataclass
import re

import torch

DIT_BLOCK_KIND = ("x-text", "self", "x-image", "self")  # GR00T N1.6 AlternateVLDiT, by block index % 4
_SITE = re.compile(r"image|text|dit\.(\d+)(\.attn)?")


@dataclass(frozen=True)
class Site:
    kind: str  # "image", "text", "resid" or "attn"
    block: int | None = None

    @classmethod
    def parse(cls, text: str) -> "Site":
        m = _SITE.fullmatch(text)
        if not m:
            raise ValueError(f"bad site {text!r}: expected image, text, dit.K or dit.K.attn")
        if text in ("image", "text"):
            return cls(text)
        return cls("attn" if m.group(2) else "resid", int(m.group(1)))

    def __str__(self) -> str:
        if self.block is None:
            return self.kind
        return f"dit.{self.block}" + (".attn" if self.kind == "attn" else "")

    @property
    def in_dit(self) -> bool:
        return self.block is not None


@dataclass
class VL:
    """VL features of a batch: image (B, M, D), text (B, S, D) with text_mask (B, S) (False = padding)."""

    image: torch.Tensor
    text: torch.Tensor
    text_mask: torch.Tensor


@dataclass
class Obs:
    """What the action head is conditioned on, besides the noisy actions: VL features and robot state."""

    vl: VL
    state: torch.Tensor


@dataclass
class Patch:
    """Replace (part of) a site's activation with its value on the source observation.

    part "all": the whole activation. "sub": only its component in span(basis) (basis: (D, k),
    orthonormal columns); the rest stays. "comp": the component outside span(basis) comes from the source.
    """

    site: Site
    source: Obs
    part: str = "all"
    basis: torch.Tensor | None = None

    def __post_init__(self):
        if self.part not in ("all", "sub", "comp"):
            raise ValueError(f"bad part {self.part!r}")
        if (self.part == "all") != (self.basis is None):
            raise ValueError("parts sub and comp need a basis, part all takes none")
        if self.site.kind == "text" and self.part != "all":
            raise ValueError("the text site can only be swapped whole")


def interchange(h: torch.Tensor, source: torch.Tensor, part: str, basis: torch.Tensor | None) -> torch.Tensor:
    """h with `part` of it taken from `source` (see Patch). Computed in fp32, returned in h's dtype."""
    if part == "all":
        return source.to(h.dtype)
    with torch.autocast(h.device.type, enabled=False):  # autocast would run the projection in bf16
        diff = source.float() - h.float()
        proj = (diff @ basis.to(diff.dtype)) @ basis.T.to(diff.dtype)
        out = h.float() + proj if part == "sub" else source.float() - proj
        return out.to(h.dtype)


class _Captured(Exception):
    """Ends a source pass once the activation it is run for has been kept."""


class _Hooks:
    """Forward hooks on DiT blocks (resid) or their attn1 (attn). In a source pass (`capture` = patch
    number) they keep that patch's activation; in the main pass (`capture` = None) they patch, and
    keep the activations of the `record` sites."""

    def __init__(self, head, patches: list[Patch], record: list[Site]):
        blocks = head.model.transformer_blocks
        for site in list(record) + [p.site for p in patches]:
            if site.block >= len(blocks):
                raise ValueError(f"site {site}: the DiT has {len(blocks)} blocks")
        self.patches, self.capture = patches, None
        self.captured: list[torch.Tensor | None] = [None] * len(patches)
        self.records: dict[Site, list[torch.Tensor]] = {site: [] for site in record}
        self.handles = []
        for site in {*record, *(p.site for p in patches)}:
            module = blocks[site.block] if site.kind == "resid" else blocks[site.block].attn1
            self.handles.append(module.register_forward_hook(lambda _m, _i, out, site=site: self._fire(site, out)))

    def _fire(self, site: Site, output):
        out = output[0] if isinstance(output, tuple) else output
        if self.capture is not None:
            if self.patches[self.capture].site == site:
                self.captured[self.capture] = out
                raise _Captured
            return None
        for k, p in enumerate(self.patches):
            if p.site == site:
                out = interchange(out, self.captured[k], p.part, p.basis)
        if site in self.records:
            self.records[site].append(out.detach())
        return (out, *output[1:]) if isinstance(output, tuple) else out

    def stacked(self) -> dict[Site, torch.Tensor]:
        return {site: torch.stack(outs) for site, outs in self.records.items()}  # (steps, B, P, D)

    def remove(self):
        for handle in self.handles:
            handle.remove()


def _encoder(vl: VL, dtype):
    """[image; text] features with the masks AlternateVLDiT takes."""
    ones = torch.ones(vl.image.shape[:2], dtype=torch.bool, device=vl.image.device)
    enc = torch.cat([vl.image, vl.text.to(vl.image.dtype)], dim=1).to(dtype)
    return enc, torch.cat([ones, vl.text_mask], dim=1), torch.cat([ones, torch.zeros_like(vl.text_mask)], dim=1)


def _dit(head, state_features, action_features, encoder, timesteps):
    enc, vl_mask, image_mask = encoder
    sa = torch.cat([state_features, action_features], dim=1)
    if head.config.use_alternate_vl_dit:
        return head.model(hidden_states=sa, encoder_hidden_states=enc, timestep=timesteps,
                          image_mask=image_mask, backbone_attention_mask=vl_mask)
    return head.model(hidden_states=sa, encoder_hidden_states=enc, timestep=timesteps, encoder_attention_mask=vl_mask)


def sample_actions(head, obs: Obs, embodiment_id, noise, patches=(), record=()):
    """GR00T's action sampler (Euler, head.num_inference_timesteps steps) from the initial noise
    (B, H, max_action_dim), with `patches` applied and the activations of the DiT sites in `record`
    kept. Returns (actions (B, H, max_action_dim), {site: (steps, B, P, D)})."""
    vl = obs.vl
    for p in patches:
        if p.site.kind == "image":
            vl = VL(interchange(vl.image, p.source.vl.image, p.part, p.basis), vl.text, vl.text_mask)
        elif p.site.kind == "text":
            vl = VL(vl.image, p.source.vl.text, p.source.vl.text_mask)
    dtype = next(head.parameters()).dtype
    dit_patches = [p for p in patches if p.site.in_dit]
    encoder = _encoder(vl, dtype)
    batch, horizon = noise.shape[:2]
    steps = head.num_inference_timesteps
    dt = 1.0 / steps
    hooks = _Hooks(head, dit_patches, list(record))
    try:
        state_features = head.state_encoder(obs.state, embodiment_id)
        sources = [(head.state_encoder(p.source.state, embodiment_id), _encoder(p.source.vl, dtype)) for p in dit_patches]
        actions = noise
        for i in range(steps):
            t = int(i / steps * head.num_timestep_buckets)
            timesteps = torch.full((batch,), t, device=noise.device)
            action_features = head.action_encoder(actions, timesteps, embodiment_id)
            if head.config.add_pos_embed:
                pos = torch.arange(action_features.shape[1], device=noise.device)
                action_features = action_features + head.position_embedding(pos)[None]
            for k, (src_state, src_encoder) in enumerate(sources):  # source passes, same noisy actions
                hooks.capture = k
                try:
                    _dit(head, src_state, action_features, src_encoder, timesteps)
                except _Captured:
                    pass
            hooks.capture = None
            out = _dit(head, state_features, action_features, encoder, timesteps)
            velocity = head.action_decoder(out, embodiment_id)[:, -horizon:]
            actions = actions + dt * velocity
    finally:
        hooks.remove()
    return actions, hooks.stacked()
