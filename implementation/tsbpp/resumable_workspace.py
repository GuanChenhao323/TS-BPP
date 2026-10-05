"""Original BPP loop with shared prompts and complete epoch-boundary state."""
from .cross_episode_workspace import CrossEpisodeTrainPolicyWorkspace
from .epoch_resume import EpochResumeMixin


class ResumableCrossEpisodeTrainPolicyWorkspace(EpochResumeMixin, CrossEpisodeTrainPolicyWorkspace):
    pass
