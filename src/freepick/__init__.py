"""freepick: benchmark the free LLMs your keys can reach on YOUR task, then use the winner."""

__version__ = "0.1.0"

from .client import FreePick, NoModelAvailable  # noqa: E402
from .dataset import Example, Task, load_task  # noqa: E402
from .service import EvalService, RunOptions  # noqa: E402

__all__ = ["FreePick", "NoModelAvailable", "Example", "Task", "load_task", "EvalService", "RunOptions", "__version__"]
