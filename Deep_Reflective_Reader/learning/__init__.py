"""Public contracts for learning application orchestration.

Exports load on demand; inspecting errors needs no worker or model dependencies.
"""
from importlib import import_module

__all__ = (
    'LearningBlockView',
    'LearningBusy',
    'LearningModeUnavailable',
    'LearningPage',
    'LearningService',
    'LearningStatus',
    'LearningSubmission',
)


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(name)
    if name in ('LearningModeUnavailable', 'LearningBusy'):
        module = '.errors'
    elif name == 'LearningService':
        module = '.service'
    else:
        module = '.context'
    value = getattr(import_module(module, __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
