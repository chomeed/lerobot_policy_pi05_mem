import json
import logging
import math
import os
import time
from pathlib import Path

import torch
from transformers import SiglipVisionModel
from transformers.modeling_outputs import BaseModelOutputWithPooling
from lerobot.policies.pi05.modeling_pi05 import PI05Policy
from .configuration_pi05_mem import PI05MemConfig

_PI05_MEM_LOGGER = logging.getLogger(__name__)


def _dump_observation_history(
    frames: list[torch.Tensor],
    timestamps: list[float],
    key: str,
    episode_idx: int,
    call_idx: int,
) -> None:
    """Save the exact stacked frame history one camera saw on one inference
    call, so you can review what the model was actually looking at.

    Gated by PI05MEM_OBS_HISTORY_DIR (unset/empty = no-op, zero overhead).
    PI05MEM_OBS_HISTORY_MAX_CALLS caps how many calls get dumped per episode
    (default 0 = unlimited). Writes one PNG per frame plus a manifest.json
    with each frame's wall-clock timestamp and how many seconds before the
    current (last) frame it was captured — never raises into the inference
    path.
    """
    dump_dir = os.environ.get("PI05MEM_OBS_HISTORY_DIR")
    if not dump_dir:
        return
    try:
        max_calls = int(os.environ.get("PI05MEM_OBS_HISTORY_MAX_CALLS", "0"))
    except ValueError:
        max_calls = 0
    if max_calls > 0 and call_idx >= max_calls:
        return
    try:
        from PIL import Image
        import numpy as np

        cam_tag = key.replace("observation.images.", "")
        out_dir = Path(dump_dir) / f"ep{episode_idx:03d}" / f"call{call_idx:06d}" / cam_tag
        out_dir.mkdir(parents=True, exist_ok=True)

        now = timestamps[-1] if timestamps else time.time()
        manifest = []
        for i, (frame, ts) in enumerate(zip(frames, timestamps)):
            t = frame.detach()
            if t.dim() == 4:
                t = t[0]
            if t.dim() == 3 and t.shape[0] == 3 and t.shape[-1] != 3:
                t = t.permute(1, 2, 0)
            t = t.to(device="cpu", dtype=torch.float32)
            vmax = float(t.max().item())
            if vmax <= 1.5:
                arr = (t * 255.0).clamp(0, 255).numpy()
            else:
                arr = t.clamp(0, 255).numpy()
            arr = arr.astype(np.uint8)
            Image.fromarray(arr).save(out_dir / f"frame{i:02d}.png")
            manifest.append({
                "frame_idx": i,
                "timestamp": ts,
                "seconds_before_current": now - ts,
            })
        with open(out_dir / "manifest.json", "w") as f:
            json.dump(manifest, f, indent=2)
    except Exception as e:
        _PI05_MEM_LOGGER.warning("PI05Mem observation-history dump failed for %s: %s", key, e)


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

        self._image_history: dict[str, list[tuple[float, torch.Tensor]]] = {}
        self._history_call_idx = 0
        self._history_episode_idx = -1
        self._history_stats: dict[str, list[list[float]]] = {}

    def reset(self):
        # NOTE: PI05Policy.__init__ calls self.reset() before this subclass's
        # own __init__ body has run, so the _history_* attrs may not exist yet
        # on the very first call — getattr defaults below cover that case.
        self._log_history_stats_summary()
        super().reset()
        self._image_history = {}
        self._history_call_idx = 0
        self._history_episode_idx = getattr(self, "_history_episode_idx", -1) + 1
        self._history_stats = {}

    def _log_history_stats_summary(self):
        """Log measured vs. target seconds-before-current for the episode
        that just finished, so you don't have to manually diff manifest.json
        files across calls. Gated by PI05MEM_OBS_HISTORY_STATS (independent
        of PI05MEM_OBS_HISTORY_DIR — this doesn't write anything to disk).

        Target assumes a constant capture rate of PI05MEM_OBS_HISTORY_TARGET_FPS
        (default 30, matching this policy's usual training fps) applied to
        stride*offset frames — see configuration_pi05_mem.observation_delta_indices.
        """
        if not getattr(self, "_history_stats", None):
            return
        try:
            fps = float(os.environ.get("PI05MEM_OBS_HISTORY_TARGET_FPS", "30"))
            dt = 1.0 / fps if fps > 0 else None
        except ValueError:
            dt = 1.0 / 30.0
        n_obs_steps = self.config.n_obs_steps
        stride = self.config.stride
        targets = [(n_obs_steps - 1 - i) * stride * dt if dt else None for i in range(n_obs_steps)]
        for key, calls in self._history_stats.items():
            n = len(calls)
            means = [sum(c[i] for c in calls) / n for i in range(n_obs_steps)]
            cam = key.replace("observation.images.", "")
            parts = []
            for i in range(n_obs_steps):
                tgt = targets[i]
                if tgt is not None:
                    parts.append(f"slot{i}: measured={means[i]:.3f}s target={tgt:.3f}s delta={means[i] - tgt:+.3f}s")
                else:
                    parts.append(f"slot{i}: measured={means[i]:.3f}s")
            _PI05_MEM_LOGGER.info(
                "PI05Mem obs-history summary ep%d cam=%s calls=%d | %s",
                max(self._history_episode_idx, 0), cam, n, " | ".join(parts),
            )

    def _stack_image_history(self, batch):
        """
        Inference-side counterpart of observation_delta_indices: the env only
        ever hands over the current frame, so the policy itself must buffer
        frames across steps and rebuild the (B, T, C, H, W) history the
        temporal vision tower was trained on.

        Every call records the incoming (B, C, H, W) frame per camera with
        the wall-clock time it arrived, then fills each of the n_obs_steps
        slots with the buffered frame whose timestamp is *nearest* the
        target time `now - offset_frames / config.fps` — NOT the frame
        `offset_frames`-many calls back. Early in an episode, before the
        buffer spans the full history window, the nearest available frame
        is simply the oldest one recorded so far — the same clamp-to-oldest
        padding the dataset applies to out-of-range delta timestamps during
        training, arrived at naturally instead of as a special case.

        This has to be timestamp-based rather than call-count-based because
        this method isn't guaranteed to be called at config.fps: behind the
        async chunked policy server in particular, a new observation is only
        pulled through once the client's local action queue drains below its
        threshold, which can be far slower than config.fps (bursty, often a
        few Hz). Indexing "N calls back" in that regime silently stretches
        the intended `stride`-frames-apart spacing to several times as much
        real time, and — since the buffer was also sized in calls — can
        leave the oldest slot(s) clamped to the very first frame of the
        episode long after real time has moved on. Buffers live on CPU so
        they don't sit in GPU memory, and are pruned by age (not call count)
        to whatever window offset_frames/config.fps can actually reach.

        Must be called exactly once per env step. No-op during training,
        where the dataset already delivers (B, T, C, H, W).

        Set PI05MEM_OBS_HISTORY_DIR to also dump the exact per-call frame
        stack (PNGs + timestamps) to disk — see _dump_observation_history.
        Set PI05MEM_OBS_HISTORY_STATS=1 to accumulate measured vs. target
        seconds-before-current and log a summary per episode on reset() —
        see _log_history_stats_summary.
        """
        max_age = (self.config.n_obs_steps - 1) * self.config.stride / self.config.fps
        # Generous margin past max_age: a frame slightly older than the oldest
        # target can still be its nearest match when the real call rate is
        # sparse, so don't prune anything that could still win a lookup.
        prune_before = max_age * 2 + 1.0
        batch = {**batch}
        dump_dir = os.environ.get("PI05MEM_OBS_HISTORY_DIR")
        stats_enabled = os.environ.get("PI05MEM_OBS_HISTORY_STATS", "") not in ("", "0")
        for key in self.config.image_features:
            img = batch.get(key)
            if img is None or img.dim() != 4:
                continue
            buf = self._image_history.get(key)
            if buf is None or (len(buf) > 0 and buf[-1][1].shape != img.shape):
                buf = []
                self._image_history[key] = buf
            now = time.time()
            buf.append((now, img.detach().to("cpu")))
            while len(buf) > 1 and now - buf[0][0] > prune_before:
                buf.pop(0)

            frames = []
            frame_ts = []
            for i in range(self.config.n_obs_steps):
                target_age = (self.config.n_obs_steps - 1 - i) * self.config.stride / self.config.fps
                target_time = now - target_age
                ts, frame = min(buf, key=lambda entry: abs(entry[0] - target_time))
                frames.append(frame)
                frame_ts.append(ts)
            if stats_enabled:
                self._history_stats.setdefault(key, []).append([now - ts for ts in frame_ts])
            if dump_dir:
                _dump_observation_history(
                    frames, frame_ts, key,
                    episode_idx=max(self._history_episode_idx, 0),
                    call_idx=self._history_call_idx,
                )
            batch[key] = torch.stack(frames, dim=1).to(device=img.device, dtype=img.dtype)
        if dump_dir:
            self._history_call_idx += 1
        return batch

    @torch.no_grad()
    def select_action(self, batch):
        return super().select_action(self._stack_image_history(batch))

    @torch.no_grad()
    def predict_action_chunk(self, batch, **kwargs):
        # Reached with single-frame images only when called directly (e.g. an
        # RTC/async runner) — select_action already stacked to (B, T, ...) and
        # dim-4 keys are then absent, so this never double-records a frame.
        if any(
            (img := batch.get(key)) is not None and img.dim() == 4
            for key in self.config.image_features
        ):
            batch = self._stack_image_history(batch)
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
