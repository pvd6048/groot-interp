"""The probe set of the causal analyses: LIBERO-Goal frames, each paired with every task's instruction.

In LIBERO-Goal every task shares one scene, so the instruction is the only thing that says which goal
to pursue. The causal variable studied here is therefore the goal: frame i of task X can be run
with the instruction of any task Y, and the model's actions on (frame i, instruction Y) are the
counterfactual "frame i, but goal Y".

Frames come from the first `early` fraction of each demo (default 0.3): there the scene still looks
the same for every goal, so the swapped instruction stays close to the training distribution.
Every TEST_EVERY-th demo of a task is held out; DAS is trained on frames of the other demos and
reported on the held-out ones.

The frozen VLM's output (after the VL layer norm) is cached for every (frame, instruction) pair, in
bf16. The instruction precedes the images in the prompt and the LLM is causal, so the image tokens'
features depend on the instruction too; both are cached per pair. Each frame gets fixed sampling
noise (shared by all its instructions), so "same frame, other instruction" differs only in the
instruction.
"""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from groot_interp.head import VL, Obs, Site, sample_actions
from vlu.tasks import PROBE_TASKS, instruction

SEED = 2468
TEST_EVERY = 5  # every 5th demo of a task (by position) is held out
CACHE_DTYPE = torch.bfloat16
CHECK_WARN, CHECK_FAIL = 0.02, 0.1  # relative action error of the cached path vs GR00T's get_action
AMP = True  # run the action head under bf16 autocast, as in training (the tests turn it off)


@dataclass
class Probe:
    tasks: list[str]  # T task letters; instruction index t means instruction(tasks[t])
    frames: list[tuple[str, int, int]]  # N frames: (task letter, episode, step)
    own: torch.Tensor  # (N,) index in tasks of each frame's own task
    test: torch.Tensor  # (N,) bool, frame of a held-out demo
    image: torch.Tensor  # (N, T, M, D) VL features of the image tokens, per instruction
    text: torch.Tensor  # (N, T, S, D) VL features of the non-image tokens, padded
    text_mask: torch.Tensor  # (T, S) False = padding
    state: torch.Tensor  # (N, ...) processed state
    embodiment_id: torch.Tensor  # (N,)
    action: torch.Tensor  # (N, H, A) demo action chunk (normalized, as the model predicts it)
    action_mask: torch.Tensor  # (N, H, A)
    noise: torch.Tensor  # (N, H_model, A) initial sampling noise of each frame; H_model >= H, see build_probe
    meta: dict = field(default_factory=dict)

    @property
    def dims(self) -> int:
        """Valid action dimensions (7 for LIBERO); the rest of max_action_dim is padding."""
        return int(self.action_mask[0, 0].sum())

    def indices(self, test: bool | None = None) -> torch.Tensor:
        if test is None:
            return torch.arange(len(self.frames))
        return torch.nonzero(self.test == test).flatten()

    def obs(self, i: torch.Tensor, t: torch.Tensor) -> Obs:
        """The observations (frame i, instruction t)."""
        return Obs(VL(self.image[i, t], self.text[i, t], self.text_mask[t]), self.state[i])


def run(head, probe: Probe, i: torch.Tensor, t: torch.Tensor, patches=(), record=()):
    """Actions (B, H, dims) of the pairs (frame i, instruction t), with frame i's noise, and the
    recorded DiT activations. The model samples H_model steps; as in GR00T's decode_action, only the
    first H (the demo chunk's length) are used."""
    dev = probe.noise.device
    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=AMP):
        actions, recorded = sample_actions(head, probe.obs(i, t), probe.embodiment_id[i], probe.noise[i], patches, record)
    return actions[:, : probe.action.shape[1], : probe.dims].float(), recorded


@torch.no_grad()
def clean_actions(head, probe: Probe, chunk: int = 64) -> torch.Tensor:
    """(N, T, H, dims): actions of every (frame, instruction) pair without intervention."""
    n, t = len(probe.frames), len(probe.tasks)
    i_all, t_all = torch.arange(n).repeat_interleave(t), torch.arange(t).repeat(n)
    out = [run(head, probe, i, t)[0] for i, t in zip(i_all.split(chunk), t_all.split(chunk))]
    return torch.cat(out).reshape(n, t, *out[0].shape[1:])


@torch.no_grad()
def site_dim(head, probe: Probe, site: Site) -> int:
    if not site.in_dit:
        return probe.image.shape[-1]
    one = torch.zeros(1, dtype=torch.long)
    return run(head, probe, one, one, record=[site])[1][site].shape[-1]


# --- Building the probe set from GR00T (GPU) ---------------------------------------------------------


def pick_frames(demos, test: bool, n: int, early: float) -> list[tuple[int, int]]:
    """n evenly spread (episode, step) of the held-out (test) or training demos, from the first
    `early` fraction of each demo."""
    episodes = {e for e in range(len(demos.episodes)) if (e % TEST_EVERY == TEST_EVERY - 1) == test}
    cand = [(e, s) for e, s in demos.index if e in episodes and s < early * len(demos.episodes[e])]
    if not cand:
        raise ValueError(f"no {'test' if test else 'train'} frames of task {demos.letter}")
    picks = np.unique(np.linspace(0, len(cand) - 1, n).round().astype(int))
    return [cand[p] for p in picks]


@torch.no_grad()
def _encode(model, inputs: dict):
    """The VL features (after the VL layer norm) of a collated batch, split into image and non-image tokens."""
    backbone_inputs, action_inputs = model.prepare_input(inputs)
    with torch.autocast(model.device.type, dtype=torch.bfloat16, enabled=AMP):
        out = model.backbone(backbone_inputs)
        vl = model.action_head.vlln(out["backbone_features"])
    valid = out["backbone_attention_mask"].bool()
    image = out["image_mask"].bool() & valid
    images = [vl[b][image[b]].to(CACHE_DTYPE) for b in range(len(vl))]
    texts = [vl[b][valid[b] & ~image[b]].to(CACHE_DTYPE) for b in range(len(vl))]
    return images, texts, action_inputs


@torch.no_grad()
def _check(model, inputs: dict, images, texts) -> float:
    """Relative difference between GR00T's get_action and our cached-feature sampler on one batch
    with the same initial noise, on the action steps the analyses use (the demo chunk's). Large values
    mean the action head no longer matches head.py."""
    torch.manual_seed(SEED)
    with torch.autocast(model.device.type, dtype=torch.bfloat16, enabled=AMP):
        ref = model.get_action(inputs)["action_pred"].float()
    torch.manual_seed(SEED)
    noise = torch.randn(ref.shape, dtype=ref.dtype, device=ref.device)
    _, action_inputs = model.prepare_input(inputs)
    text = torch.nn.utils.rnn.pad_sequence(texts, batch_first=True)
    lengths = torch.tensor([len(t) for t in texts], device=text.device)
    vl = VL(torch.stack(images), text, torch.arange(text.shape[1], device=text.device)[None] < lengths[:, None])
    with torch.autocast(model.device.type, dtype=torch.bfloat16, enabled=AMP):
        ours, _ = sample_actions(model.action_head, Obs(vl, action_inputs["state"]), action_inputs["embodiment_id"], noise)
    steps, dims = action_inputs["action"].shape[1], int(action_inputs["action_mask"][0, 0].sum())
    ref, ours = ref[:, :steps, :dims], ours[:, :steps, :dims].float()
    return float((ours - ref).norm() / ref.norm().clamp_min(1e-8))


def build_probe(model, processor, mcfg, tasks: list[str], train_per_task: int, test_per_task: int,
                early: float, chunk: int = 16) -> Probe:
    from vlu.data import load_demos, make_sample  # GR00T data code, only needed here

    device = model.device
    frames, own, test = [], [], []
    images, texts = [], []  # per frame: list over instructions; in RAM, so that the GPU holds the cache only once
    acts = {"state": [], "embodiment_id": [], "action": [], "action_mask": []}
    check = None
    for ti, letter in enumerate(tasks):
        demos = load_demos(mcfg, letters=(letter,))[letter]
        picks = [(e, s, False) for e, s in pick_frames(demos, False, train_per_task, early)]
        picks += [(e, s, True) for e, s in pick_frames(demos, True, test_per_task, early)]
        for start in range(0, len(picks), chunk):
            part = picks[start : start + chunk]
            per_instr = []
            for t_letter in tasks:
                samples = [make_sample(processor, mcfg, demos, e, s, text=instruction(t_letter)) for e, s, _ in part]
                inputs = dict(processor.collator(samples)["inputs"])
                img, txt, action_inputs = _encode(model, inputs)
                per_instr.append((img, txt))
                if t_letter == letter:
                    for k in acts:
                        acts[k].append(action_inputs[k])
                    if check is None:  # first batch: stop before encoding the rest if it fails
                        check = _check(model, inputs, img, txt)
                        if not check <= CHECK_FAIL:  # written so that NaN fails too
                            raise RuntimeError(
                                f"cached-feature sampler differs from GR00T's get_action by {check:.3f} (relative): "
                                "re-check groot_interp/head.py against the pinned GR00T action head")
            for b, (e, s, is_test) in enumerate(part):
                frames.append((letter, e, s))
                own.append(ti)
                test.append(is_test)
                images.append(torch.stack([img[b] for img, _ in per_instr]).cpu())
                texts.append([txt[b].cpu() for _, txt in per_instr])
        print(f"probe: task {letter}, {sum(1 for p in picks if not p[2])} train + {sum(1 for p in picks if p[2])} test frames", flush=True)
        del demos

    text_len = [len(feats) for feats in texts[0]]  # per instruction
    if any([len(f) for f in row] != text_len for row in texts) or len({im.shape for im in images}) != 1:
        raise ValueError("image or text token counts vary between frames; the cache assumes they do not")
    s_max = max(text_len)
    image = torch.empty(len(frames), *images[0].shape, dtype=CACHE_DTYPE, device=device)
    for n, feats in enumerate(images):
        image[n] = feats
    text = torch.zeros(len(frames), len(tasks), s_max, images[0].shape[-1], dtype=CACHE_DTYPE, device=device)
    for n, row in enumerate(texts):
        for t, feats in enumerate(row):
            text[n, t, : len(feats)] = feats
    text_mask = torch.arange(s_max, device=device)[None] < torch.tensor(text_len, device=device)[:, None]
    action = torch.cat(acts["action"]).float()
    gen = torch.Generator().manual_seed(SEED)
    # get_action denoises config.action_horizon steps (50 in the released checkpoint), more than the demo
    # chunk (16 for LIBERO). The action tokens attend to each other, so sample the model's own length.
    horizon = model.action_head.config.action_horizon
    if horizon < action.shape[1]:
        raise ValueError(f"the model samples {horizon} action steps, fewer than the demo chunk's {action.shape[1]}")
    noise = torch.randn((len(action), horizon, action.shape[2]), generator=gen).to(device)

    if check > CHECK_WARN:
        print(f"WARNING: cached-feature sampler differs from GR00T's get_action by {check:.3f} (relative)", flush=True)
    print(f"probe: {len(frames)} frames x {len(tasks)} instructions, {images[0].shape[1]} image + up to {s_max} "
          f"text tokens; check vs get_action: {check:.4f} relative", flush=True)
    return Probe(
        tasks=list(tasks), frames=frames, own=torch.tensor(own, device=device), test=torch.tensor(test, device=device),
        image=image, text=text, text_mask=text_mask,
        state=torch.cat(acts["state"]), embodiment_id=torch.cat(acts["embodiment_id"]),
        action=action, action_mask=torch.cat(acts["action_mask"]).float(), noise=noise,
        meta={"seed": SEED, "action_horizon": horizon, "early": early, "test_every": TEST_EVERY, "check_vs_get_action": check,
              "train_per_task": train_per_task, "test_per_task": test_per_task},
    )


def shrink(model) -> None:
    """Free the GPU memory the analyses do not need once the probe set is built: the VLM, and the fp32
    copies of the action head's linear weights. Autocast casts those to bf16 at every use anyway, and for
    DAS keeps one bf16 copy per block and denoising step for the backward pass (up to ~10 GB), so holding
    them in bf16 changes memory but not one bit of the output (tests/check_groot_head.py)."""
    model.backbone = None
    if AMP:
        for module in model.action_head.modules():
            if isinstance(module, torch.nn.Linear):
                module.to(torch.bfloat16)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load(run: str, node_path: str, weights: str, tasks: list[str] | None, train_per_task: int,
         test_per_task: int, early: float):
    """(node, model, probe) for the command-line tools; only the model's action head is left usable.
    tasks=None: the tasks the node has seen (all of the probe tasks A–E for the base model)."""
    from vlu.model import build_processor, gr00t_config, load_model, modality_configs
    from vlu.nodes import Node

    torch.backends.cuda.matmul.allow_tf32 = True
    node = Node.from_path(run, node_path)
    tasks = tasks or node.seen_tasks() or list(PROBE_TASKS)
    if len(tasks) < 2:
        raise ValueError(f"need at least two tasks to swap goals, got {tasks}")
    config = gr00t_config()
    processor = build_processor(config)
    processor.eval()
    model = load_model(config, node.weights_file(weights)).eval()
    model.requires_grad_(False)
    probe = build_probe(model, processor, modality_configs(config), tasks, train_per_task, test_per_task, early)
    probe.meta.update(node=str(node), weights=weights)
    shrink(model)
    return node, model, probe


def out_dir(node, args) -> Path:
    path = Path(args.out) if args.out else node.dir / "interp" / args.weights
    path.mkdir(parents=True, exist_ok=True)
    return path


def add_probe_args(parser) -> None:
    parser.add_argument("--run", required=True)
    parser.add_argument("--node", required=True, help='op path, e.g. LA/LB/LC; "" = base model')
    parser.add_argument("--weights", default="final")
    parser.add_argument("--out", default="", help="folder for the results (default: <node dir>/interp/<weights>)")
    parser.add_argument("--tasks", default="", help="task letters, e.g. A,B,C (default: the tasks the node has seen)")
    parser.add_argument("--train-frames", type=int, default=64, help="probe frames per task from training demos")
    parser.add_argument("--test-frames", type=int, default=32, help="probe frames per task from held-out demos")
    parser.add_argument("--early", type=float, default=0.3, help="frames from this first fraction of each demo")
