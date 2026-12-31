"""An autonomous AI worker for CTB that runs on any LLM."""

import os

# The library would otherwise print a banner and look for updates every day.
os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")
os.environ.setdefault("PYDANTIC_AI_NO_VERSION_CHECK", "1")

__version__ = "0.1.0"
