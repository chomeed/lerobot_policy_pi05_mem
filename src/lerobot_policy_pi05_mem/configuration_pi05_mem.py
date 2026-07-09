from dataclasses import dataclass
from lerobot.configs import PreTrainedConfig
from lerobot.policies.pi05.configuration_pi05 import PI05Config

@PreTrainedConfig.register_subclass("pi05_mem")
@dataclass
class PI05MemConfig(PI05Config):
    """
    Configuration class for the PI05Mem policy.
    Inherits from PI05Config and adds memory-specific parameters.
    """
    n_obs_steps: int = 6  # Number of observation steps to consider for memory
    stride: int = 15      # Frames between history steps (e.g. 15 frames = 0.5 s at 30 fps)
    fps: int = 30          # Capture rate `stride` is expressed in; also drives the
                           # inference-side nearest-timestamp frame selection in
                           # PI05MemPolicy._stack_image_history (see there for why
                           # call-count indexing alone isn't enough).

    @property
    def observation_delta_indices(self) -> list[int]:
        """
        Frame offsets (oldest to newest, current frame = 0) of the observation
        history, e.g. n_obs_steps=6, stride=15 -> [-75, -60, -45, -30, -15, 0].

        Read automatically by the standard dataset factory
        (resolve_delta_timestamps), which turns each offset into a timestamp
        (offset / fps) — so history frames always land exactly on frame
        boundaries, for any fps, and stock lerobot-train needs no extra code.

        NOTE: the factory applies this to EVERY "observation.*" key, so
        observation.state also arrives with a time dimension; only the images
        should keep it, so PI05MemCollapseStateHistoryProcessorStep (the first
        pi05_mem step in the preprocessor pipeline) collapses the state
        history back to the current frame.
        """
        return [-(self.n_obs_steps - 1 - i) * self.stride for i in range(self.n_obs_steps)]