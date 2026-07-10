from .base import Learner, Trajectory, ReplayBuffer, RandomLearner

try:
    from .self_imitation import SelfImitationLearner, SILConfig
except (ImportError, SyntaxError, AttributeError):  # torch optional
    SelfImitationLearner = None  # type: ignore
    SILConfig = None  # type: ignore

try:
    from .gflownet import GFlowNetLearner, GFNConfig
except (ImportError, SyntaxError, AttributeError):
    GFlowNetLearner = None  # type: ignore
    GFNConfig = None  # type: ignore
