"""modelpick: eval-driven model picker. Finds the best model for YOUR task, free ones first."""

__version__ = "0.1.0"

from .client import ModelPick, NoModelAvailable  # noqa: E402
from .dataset import Example, Task, load_task  # noqa: E402
from .service import EvalService, RunOptions  # noqa: E402

__all__ = ["ModelPick", "NoModelAvailable", "Example", "Task", "load_task", "EvalService", "RunOptions", "__version__"]
