"""Application errors that transport can inspect without loading a worker."""
from shared.learning_source import LearningContractError


class LearningModeUnavailable(LearningContractError):
    def __init__(self, reasons):
        super().__init__('learning_mode_unavailable')
        self.reasons = reasons


class LearningBusy(RuntimeError):
    pass
