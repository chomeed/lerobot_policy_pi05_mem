# lerobot_policy_pi05_mem
Implementing MEM from Physical Intelligence using LeRobot codebase

## History grid

![History grid](media/history_grid.png)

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

The two masks route information in orthogonal directions (toy case, T=3 frames
× P=4 patches; ■ = can attend, · = blocked; rows = query, cols = key):

```
 SPATIAL (every layer)               TEMPORAL (interleaved layers)
 "my own frame, all patches"         "my patch position, past+current frames"

        f0   f1   f2                       f0   f1   f2
      p0123 p0123 p0123                  p0123 p0123 p0123
f0 p0 ■■■■ ···· ····                f0 p0 ■··· ···· ····
   p1 ■■■■ ···· ····                   p1 ·■·· ···· ····
   p2 ■■■■ ···· ····                   p2 ··■· ···· ····
   p3 ■■■■ ···· ····                   p3 ···■ ···· ····
f1 p0 ···· ■■■■ ····                f1 p0 ■··· ■··· ····
   p1 ···· ■■■■ ····                   p1 ·■·· ·■·· ····
   p2 ···· ■■■■ ····                   p2 ··■· ··■· ····
   p3 ···· ■■■■ ····                   p3 ···■ ···■ ····
f2 p0 ···· ···· ■■■■                f2 p0 ■··· ■··· ■···
   p1 ···· ···· ■■■■                   p1 ·■·· ·■·· ·■··
   p2 ···· ···· ■■■■                   p2 ··■· ··■· ··■·
   p3 ···· ···· ■■■■                   p3 ···■ ···■ ···■
 (block-diagonal:                    (causal diagonal stripes:
  frames never mix)                   patch p ↔ patch p, t_k ≤ t_q)
```

Spatial attention moves information *within* a frame; temporal attention moves
it *along time* through a single patch position, causally (frame `f2` can read
`f0`/`f1` at the same position, never the reverse). After the last layer, only
the current frame's patches are handed to the rest of PI05.

## Attention masks

<p align="center">
  <img src="media/block_spatial_mask.png" width="49%" alt="Block spatial mask">
  <img src="media/same_patch_temporal_causal_mask.png" width="49%" alt="Same patch temporal causal mask">
</p>
