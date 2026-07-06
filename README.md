# lerobot_policy_pi05_mem
Implementing MEM from Physical Intelligence using LeRobot codebase

## How to use

> **Prerequisite:** [LeRobot](https://github.com/huggingface/lerobot) must be installed.

Install the package:

```bash
pip install -e .
```

The policy is registered under the name **`pi05_mem`**, and can be imported directly:

```python
from lerobot_policy_pi05_mem.modeling_pi05_mem import PI05MemPolicy
```

## History grid

![History grid](media/history_grid.png)

## Where the frame history comes from

The temporal vision tower always consumes `n_obs_steps` frames per camera,
spaced `stride` frames apart (defaults: 6 frames, stride 15 → offsets
`[-75, -60, -45, -30, -15, 0]`). Who assembles that history differs between
training and inference:

- **Training** — `observation_delta_indices` on the config is picked up by
  LeRobot's dataset factory, so the *dataloader* delivers images as
  `(B, T, C, H, W)`. Near an episode start, out-of-range offsets are clamped
  to the first frame.
- **Inference / eval** — environments only ever return the current frame, and
  `lerobot-eval` does no history stacking of its own. `PI05MemPolicy`
  therefore keeps an internal per-camera buffer of the last
  `(n_obs_steps-1)·stride + 1` frames (on CPU) and rebuilds the
  `(B, T, C, H, W)` history on every `select_action` /
  `predict_action_chunk` call. Until the buffer warms up, missing history is
  padded by repeating the oldest frame — matching the dataset's
  episode-start clamping. `reset()` clears the buffer between episodes.

> **Caveat:** at inference the stride is counted in *policy calls* (env
> steps), while in training it is counted in *dataset frames*. The two match
> only when the eval env's control rate equals the training dataset's fps.
> If they differ, the history spans a different wall-clock window than the
> model was trained on.

## Interleaved temporal attention

The SigLIP vision tower runs over a short frame history. Tokens from all frames
are concatenated, given a per-frame temporal position encoding (zero vector for
the current frame), and processed by the encoder stack:

```
tokens: [f0_p0 .. f0_pP | f1_p0 .. f1_pP | ... | fT-1_p0 .. fT-1_pP]   (T·P tokens)
        + SigLIP spatial PE (per-frame identical)
        + temporal PE (per-frame vector; current frame = zero vector)
                          │
        ┌─────────────────▼─────────────────┐
layer 0 │  spatial attn only                │   within-frame
layer 1 │  spatial attn only                │   within-frame
layer 2 │  spatial attn only                │   within-frame
layer 3 │  spatial attn  +  temporal attn   │ ◄── interleaved layer
layer 4 │  spatial attn only                │
layer 5 │  spatial attn only                │
layer 6 │  spatial attn only                │
layer 7 │  spatial attn  +  temporal attn   │ ◄── interleaved layer
  ...   │           ...                     │
        └─────────────────┬─────────────────┘
                          │  post_layernorm
                          ▼
             keep only last frame's patches  →  (B, P, D)
```

Every `temporal_layer_interval`-th layer (default 4) is an **interleaved
layer**: one LayerNorm, the *same* attention weights run twice with different
masks, and both branches are summed into the residual stream:

```
        hidden_states ────────────────────────────┐ (residual)
              │                                   │
         layer_norm1                              │
              │                                   │
      ┌───────┴────────┐                          │
      ▼                ▼                          │
  self_attn        self_attn                      │
  (spatial mask)   (temporal mask)                │
      │                │                          │
      └───────►  +  ◄──┘                          │
                 │                                │
                 + ◄──────────────────────────────┘
                 │
            layer_norm2 → MLP → + residual   (unchanged from SigLIP)
```

The two masks route information in orthogonal directions: spatial attention
moves information *within* a frame (all patches of the same timestep), while
temporal attention moves it *along time* through a single patch position,
causally — the current frame can read past frames at the same position, never
the reverse. After the last layer, only the current frame's patches are handed
to the rest of PI05. See the mask visualizations below.

## Attention masks

<p align="center">
  <img src="media/block_spatial_mask.png" width="49%" alt="Block spatial mask">
  <img src="media/same_patch_temporal_causal_mask.png" width="49%" alt="Same patch temporal causal mask">
</p>
