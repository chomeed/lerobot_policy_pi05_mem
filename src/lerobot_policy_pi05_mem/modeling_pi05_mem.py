import math

import torch
from transformers import SiglipVisionModel
from transformers.modeling_outputs import BaseModelOutputWithPooling
from lerobot.policies.pi05.modeling_pi05 import PI05Policy
from .configuration_pi05_mem import PI05MemConfig


def make_same_patch_temporal_causal_additive_mask(
    num_frames: int,
    patches_per_frame: int,
    device,
    dtype,
):
    """
    Token order assumed:
        [frame0_patch0, ..., frame0_patchP, frame1_patch0, ...]

    Allows token (t_q, p_q) to attend to token (t_k, p_k) iff:
        p_k == p_q and t_k <= t_q

    Returns additive mask: 0 for allowed, -inf-like for blocked.
    Shape: [1, 1, T*P, T*P]
    """
    T = num_frames
    P = patches_per_frame

    q_idx = torch.arange(T * P, device=device)
    k_idx = torch.arange(T * P, device=device)

    q_frame = q_idx // P
    q_patch = q_idx % P

    k_frame = k_idx // P
    k_patch = k_idx % P

    allowed = (
        (k_patch[None, :] == q_patch[:, None]) &
        (k_frame[None, :] <= q_frame[:, None])
    )

    mask = torch.zeros(T * P, T * P, device=device, dtype=dtype)
    mask = mask.masked_fill(~allowed, torch.finfo(dtype).min)
    return mask[None, None, :, :]


def make_per_frame_spatial_mask(
    num_frames: int,
    patches_per_frame: int,
    device,
    dtype,
):
    """
    Allows token (t_q, p_q) to attend to token (t_k, p_k) iff t_k == t_q:
    all patches within the same frame attend to each other, never across
    frames.

    Shape: [1, 1, T*P, T*P]
    """
    T = num_frames
    P = patches_per_frame

    q_idx = torch.arange(T * P, device=device)
    k_idx = torch.arange(T * P, device=device)

    q_frame = q_idx // P
    k_frame = k_idx // P

    allowed = (q_frame[:, None] == k_frame[None, :])

    mask = torch.zeros(T * P, T * P, device=device, dtype=dtype)
    mask = mask.masked_fill(~allowed, torch.finfo(dtype).min)
    return mask[None, None, :, :]


def make_sinusoidal_temporal_encoding(num_frames, dim, device, dtype):
    """
    Fixed sinusoidal encoding indexed by how many steps in the PAST a frame
    is (current frame -> t=0, matching the delta-timestamps convention where
    the current frame sits at 0.0). Shifted so that t=0 is exactly the zero
    vector: sin terms are already 0 there, cos terms are shifted by -1.

    Returned in frame order (oldest first, current frame last), shape (T, D).
    """
    # oldest -> newest: T-1, T-2, ..., 1, 0 steps ago
    steps_ago = torch.arange(num_frames - 1, -1, -1, dtype=torch.float32)
    div_term = torch.exp(
        torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(10000.0) / dim)
    )
    pe = torch.zeros(num_frames, dim)
    pe[:, 0::2] = torch.sin(steps_ago[:, None] * div_term)
    pe[:, 1::2] = torch.cos(steps_ago[:, None] * div_term) - 1.0
    return pe.to(device=device, dtype=dtype)


class TemporalSiglipVisionModel(SiglipVisionModel):
    """
    SigLIP vision model that runs over a short frame history.

    - All layers use the per-frame spatial mask (each frame's patches only
      attend within their own frame), so single-frame behavior is preserved.
    - Every `temporal_layer_interval`-th layer additionally runs the same
      self-attention with a causal temporal mask (each patch attends to the
      same patch position in current + previous frames) and sums both
      branches into the residual stream.
    - A fixed sinusoidal temporal position encoding (one vector per frame,
      shared by all patches of that frame) is added after the SigLIP patch
      embeddings, so the temporal attention can tell frames apart. It is
      indexed by steps-into-the-past and shifted so the current frame (t=0)
      gets exactly the zero vector — the readout frame's embeddings are
      untouched. Stored as a non-persistent buffer: no state-dict key.

    Not built directly: an existing SiglipVisionModel is converted in place
    with `convert()`, which swaps the instance's class. Same object, same
    parameters, same state-dict keys as plain PI05 — only forward changes.

    Input:  (T, 3, H, W) or (B, T, 3, H, W), T == num_frames
    Output: BaseModelOutputWithPooling with last_hidden_state (B, P, D),
            the latest frame's patch features
    """

    num_frames: int = 1
    temporal_layer_interval: int = 4

    @classmethod
    def convert(
        cls,
        vision_tower: SiglipVisionModel,
        num_frames: int,
        temporal_layer_interval: int = 4,
    ) -> "TemporalSiglipVisionModel":
        vision_tower.__class__ = cls
        vision_tower.num_frames = num_frames
        vision_tower.temporal_layer_interval = temporal_layer_interval
        vision_tower._mask_cache = {}

        # non-persistent: moves with .to(device) but adds no state-dict key,
        # so checkpoints stay interchangeable with plain PI05
        ref = vision_tower.vision_model.embeddings.position_embedding.weight
        vision_tower.register_buffer(
            "temporal_pos_embedding",
            make_sinusoidal_temporal_encoding(
                num_frames, vision_tower.config.hidden_size, device=ref.device, dtype=ref.dtype
            ),
            persistent=False,
        )
        return vision_tower

    def _get_masks(self, patches_per_frame, device, dtype):
        key = (patches_per_frame, device, dtype)
        if key not in self._mask_cache:
            spatial = make_per_frame_spatial_mask(
                num_frames=self.num_frames,
                patches_per_frame=patches_per_frame,
                device=device,
                dtype=dtype,
            )
            temporal = make_same_patch_temporal_causal_additive_mask(
                num_frames=self.num_frames,
                patches_per_frame=patches_per_frame,
                device=device,
                dtype=dtype,
            )
            self._mask_cache[key] = (spatial, temporal)
        return self._mask_cache[key]

    def forward(self, pixel_values: torch.Tensor, **kwargs) -> BaseModelOutputWithPooling:
        if pixel_values.dim() == 4:
            pixel_values = pixel_values.unsqueeze(0)  # (1, T, 3, H, W)
        batch_size, num_frames = pixel_values.shape[:2]
        if num_frames != self.num_frames:
            raise ValueError(
                f"Expected {self.num_frames} frames (policy config n_obs_steps), "
                f"got {num_frames}"
            )

        vision_model = self.vision_model

        hidden_states = vision_model.embeddings(
            pixel_values.flatten(0, 1)
        )  # (B*T, P, D)
        patches_per_frame = hidden_states.shape[1]

        # temporal positional encoding: every patch of frame t gets the same
        # per-frame vector, on top of SigLIP's (per-frame identical) spatial PE
        hidden_states = hidden_states.reshape(
            batch_size, num_frames, patches_per_frame, -1
        )  # (B, T, P, D)
        hidden_states = hidden_states + self.temporal_pos_embedding[None, :, None, :].to(
            hidden_states.dtype
        )

        hidden_states = hidden_states.reshape(
            batch_size, num_frames * patches_per_frame, -1
        )  # (B, T*P, D)

        spatial_mask, temporal_mask = self._get_masks(
            patches_per_frame, hidden_states.device, hidden_states.dtype
        )

        for layer_idx, layer in enumerate(vision_model.encoder.layers):
            if layer_idx % self.temporal_layer_interval == self.temporal_layer_interval - 1:
                residual = hidden_states
                normed = layer.layer_norm1(hidden_states)
                spatial_out, _ = layer.self_attn(normed, attention_mask=spatial_mask)
                temporal_out, _ = layer.self_attn(normed, attention_mask=temporal_mask)
                hidden_states = residual + spatial_out + temporal_out

                residual = hidden_states
                normed = layer.layer_norm2(hidden_states)
                hidden_states = residual + layer.mlp(normed)
            else:
                layer_out = layer(hidden_states, attention_mask=spatial_mask)
                hidden_states = layer_out[0] if isinstance(layer_out, tuple) else layer_out

        hidden_states = vision_model.post_layernorm(hidden_states)
        hidden_states = hidden_states.reshape(batch_size, num_frames, patches_per_frame, -1) # (B, T, P, D)

        # latest frame patches 
        hidden_states = hidden_states[:, -1]  # (B, P, D)

        return BaseModelOutputWithPooling(last_hidden_state=hidden_states, pooler_output=None)


class PI05MemPolicy(PI05Policy):
    """PI05 policy whose vision tower runs causal temporal attention over a frame history."""

    config_class = PI05MemConfig
    name = "pi05_mem"

    def __init__(self, config: PI05MemConfig, **kwargs):
        super().__init__(config, **kwargs)

        # In-place class swap: state-dict keys stay identical to plain PI05,
        # so pretrained pi05 checkpoints load without any key remapping.
        TemporalSiglipVisionModel.convert(
            self.model.paligemma_with_expert.paligemma.model.vision_tower,
            num_frames=config.n_obs_steps,
        )

    def _check_image_history(self, batch):
        """
        The caller owns the frame history: every camera must arrive already
        stacked as (B, n_obs_steps, C, H, W) — oldest first, current frame
        last, frames stride/fps seconds apart, padded with the oldest
        available frame early in the episode (the same clamping the dataset
        applies to out-of-range delta timestamps during training).

        Guard against single-frame (B, C, H, W) input explicitly: the vision
        tower would otherwise unsqueeze it and silently reinterpret the batch
        dimension as time whenever B == n_obs_steps.
        """
        for key in self.config.image_features:
            img = batch.get(key)
            if img is None:
                continue
            if img.dim() != 5 or img.shape[1] != self.config.n_obs_steps:
                raise ValueError(
                    f"{key}: expected (B, {self.config.n_obs_steps}, C, H, W) "
                    f"frame history, got {tuple(img.shape)} — the caller must "
                    "stack the observation history itself"
                )

    @torch.no_grad()
    def select_action(self, batch):
        self._check_image_history(batch)
        return super().select_action(batch)

    @torch.no_grad()
    def predict_action_chunk(self, batch, **kwargs):
        self._check_image_history(batch)
        return super().predict_action_chunk(batch, **kwargs)

    def _preprocess_images(self, batch):
        """
        The parent's resize/normalize logic assumes (B, C, H, W); with
        observation_delta_indices the cameras arrive as (B, T, C, H, W).
        Flatten the history into the batch dim, run the parent unchanged,
        then unflatten so the temporal vision tower gets (B, T, C, H, W).
        """
        history_shape = None
        batch = {**batch}
        for key in self.config.image_features:
            img = batch.get(key)
            if img is not None and img.dim() == 5:
                history_shape = img.shape[:2]  # (B, T)
                batch[key] = img.flatten(0, 1)  # (B*T, C, H, W)

        images, img_masks = super()._preprocess_images(batch)

        if history_shape is not None:
            bsize, num_frames = history_shape
            # missing-camera padding images created by the parent are
            # ones_like(last real image), so they unflatten the same way
            images = [img.reshape(bsize, num_frames, *img.shape[1:]) for img in images]
            img_masks = [mask.reshape(bsize, num_frames)[:, 0] for mask in img_masks]

        return images, img_masks
