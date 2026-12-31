"""Where a worker lives, and what its worker.toml says."""

import os
import tomllib
from datetime import time
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo

from croniter import croniter
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator


class ConfigError(Exception):
    """Something the manager has to fix. The message says what, and is shown as it is."""


class Section(BaseModel):
    # A misspelled setting would otherwise be ignored in silence.
    model_config = ConfigDict(extra="forbid")


class LLM(Section):
    name: str = "anthropic:claude-opus-5-6"
    fallbacks: list[str] = []
    thinking: Literal["default", "minimal", "low", "medium", "high", "xhigh", "max"] = "medium"
    max_output_tokens: int = Field(32_000, ge=256)
    context_window: int = Field(0, ge=0)
    base_url: str = ""
    api_key_env: str = ""


class Limits(Section):
    usd_per_day: float = Field(5.0, gt=0)
    tokens_per_day: int = Field(0, ge=0)
    steps_per_task: int = Field(40, ge=2)
    own_tasks_per_day: int = Field(5, ge=0)
    plan_every_hours: float = Field(4.0, gt=0)


class Web(Section):
    search: Literal["duckduckgo", "tavily", "off"] = "duckduckgo"
    trusted_hosts: list[str] = []


class Approvals(Section):
    allow: list[str] = []


class Duty(Section):
    name: str = Field(min_length=1)
    cron: str
    task: str = Field(min_length=1)

    @field_validator("cron")
    @classmethod
    def valid_cron(cls, value: str) -> str:
        if len(value.split()) != 5 or not croniter.is_valid(value):
            raise ValueError(f"{value!r} is not a cron schedule, such as '0 9 * * 1' for Mondays at 09:00")
        return value


class Settings(Section):
    name: str = "CTB Worker"
    role: str = "general assistant"
    company: str = "CTB"
    timezone: str = "Asia/Seoul"
    report_at: time | None = time(18, 0)
    review: bool = True
    model: LLM = LLM()
    limits: Limits = Limits()
    web: Web = Web()
    approvals: Approvals = Approvals()
    duties: list[Duty] = []

    @field_validator("timezone")
    @classmethod
    def valid_timezone(cls, value: str) -> str:
        try:
            ZoneInfo(value)
        except (KeyError, ValueError, OSError) as error:
            raise ValueError(f"{value!r} is not a time zone, such as 'Asia/Seoul'") from error
        return value

    @model_validator(mode="after")
    def unique_duties(self) -> "Settings":
        names = [duty.name for duty in self.duties]
        if repeated := {name for name in names if names.count(name) > 1}:
            raise ValueError(f"more than one duty is named {', '.join(sorted(repeated))}")
        return self

    @property
    def tz(self) -> ZoneInfo:
        return ZoneInfo(self.timezone)


class Home:
    """The folder of one worker: its settings, company files, results and memory."""

    def __init__(self, path: Path) -> None:
        self.path = path.expanduser().resolve()
        self.settings_file = self.path / "worker.toml"
        self.env_file = self.path / ".env"
        self.mcp_file = self.path / "mcp.json"
        self.company = self.path / "company"
        self.workspace = self.path / "workspace"
        self.data = self.path / "data"

    def prepare(self) -> None:
        self.workspace.mkdir(exist_ok=True)
        # Holds conversations, which can quote private files.
        self.data.mkdir(mode=0o700, exist_ok=True)

    def make_folder_for(self, file: str) -> None:
        """Create the folder of a workspace file that is about to be written."""
        folder = (self.workspace / file).parent.resolve()
        if folder.is_relative_to(self.workspace):
            folder.mkdir(parents=True, exist_ok=True)

    def has_result(self, file: str) -> bool:
        """Whether this is a file in the workspace."""
        path = (self.workspace / file).resolve()
        return path.is_relative_to(self.workspace) and path.is_file()

    def settings(self, model: str = "") -> Settings:
        """Read worker.toml and .env. `model` or CTB_WORKER_MODEL replaces the model it names."""
        if not self.settings_file.is_file():
            raise ConfigError(f"There is no worker.toml in {self.path}. Go to the worker's folder or pass --home.")
        load_dotenv(self.env_file)
        try:
            settings = Settings.model_validate(tomllib.loads(self.settings_file.read_text("utf-8")))
        except tomllib.TOMLDecodeError as error:
            raise ConfigError(f"worker.toml can't be read: {error}") from error
        except ValidationError as error:
            problems = [f"  {'.'.join(map(str, e['loc'])) or 'worker.toml'}: {e['msg']}" for e in error.errors()]
            raise ConfigError("\n".join(["worker.toml has a mistake:", *problems])) from error
        if model := model or os.environ.get("CTB_WORKER_MODEL", ""):
            # The other model settings belong to the model they were written for.
            settings.model = LLM(name=model, thinking=settings.model.thinking)
        return settings
