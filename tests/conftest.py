import json
import sys
from collections.abc import AsyncIterator, Callable
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pytest
from pydantic_ai.messages import ModelMessage, ModelRequest, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel

from ctb_worker.config import Home, Settings
from ctb_worker.notify import Notifier
from ctb_worker.store import Store
from ctb_worker.worker import Worker

SEOUL = ZoneInfo("Asia/Seoul")

type Step = list[ToolCallPart | TextPart] | Exception | Callable[[list[ModelMessage], AgentInfo], Any]


class Clock:
    """A clock that only moves when a test says so."""

    def __init__(self) -> None:
        self.now = datetime(2026, 3, 4, 10, 0, tzinfo=SEOUL)  # A Wednesday.

    def __call__(self) -> datetime:
        return self.now

    def forward(self, **time: float) -> None:
        self.now += timedelta(**time)


class Unexpected(BaseException):
    """Not an Exception, so that the worker can't take it for a problem of the task and go on."""


class Script:
    """Stands in for a language model: it gives prepared answers and records what it was asked."""

    def __init__(self, *steps: Step) -> None:
        self.steps = list(steps)
        self.seen: list[list[ModelMessage]] = []
        self.infos: list[AgentInfo] = []
        self.model = FunctionModel(stream_function=self._answer)

    async def _answer(self, messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[Any]:
        self.seen.append(messages)
        self.infos.append(info)
        if not self.steps:
            raise Unexpected(f"The model was asked once more than expected: {self.last_text()}")
        step = self.steps.pop(0)
        if callable(step):
            step = step(messages, info)
        if isinstance(step, Exception):
            raise step
        for number, part in enumerate(step):
            if isinstance(part, TextPart):
                yield part.content
            else:
                yield {number: DeltaToolCall(part.tool_name, json.dumps(part.args), tool_call_id=part.tool_call_id)}

    def last_text(self) -> str:
        """Everything in the last request that the model was sent."""
        return text_of(self.seen[-1])

    def returned(self, tool: str) -> list[Any]:
        """What the tool returned to the model, as far as the last request shows."""
        parts = [part for message in self.seen[-1] if isinstance(message, ModelRequest) for part in message.parts]
        return [part.content for part in parts if isinstance(part, ToolReturnPart) and part.tool_name == tool]


def text_of(messages: list[ModelMessage]) -> str:
    return "\n".join(str(getattr(part, "content", "")) for message in messages for part in message.parts)


def call(tool: str, **args: Any) -> ToolCallPart:
    return ToolCallPart(tool, args)


def hand_in(summary: str = "All done.", files: list[str] | None = None, outcome: str = "done") -> list[ToolCallPart]:
    return [call("hand_in", outcome=outcome, summary=summary, files=files or [])]


def plan(*titles: str, brief: str = "Write it.") -> list[ToolCallPart]:
    tasks = [{"title": title, "brief": brief, "goal": "Help users"} for title in titles]
    return [call("set_tasks", tasks=tasks, reason="It helps.")]


class Inbox(Notifier):
    """Keeps the notifications instead of sending them."""

    def __init__(self) -> None:
        super().__init__()
        self.messages: list[tuple[str, str]] = []

    async def send(self, title: str, body: str) -> bool:
        self.messages.append((title, body))
        return True


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def home(tmp_path: Path) -> Home:
    home = Home(tmp_path / "home")
    home.company.mkdir(parents=True)
    (home.company / "company.md").write_text("# CTB\n\nSee https://github.com/ctbot000 for its products.")
    home.settings_file.write_text("")
    home.prepare()
    return home


@pytest.fixture
def store(home: Home, clock: Clock) -> Store:
    return Store(home.data / "worker.db", clock)


@pytest.fixture
def hire(home: Home, clock: Clock) -> Callable[..., Worker]:
    """Start a worker. Each one opens the database anew, as after a restart."""

    def start(script: Script, **settings: Any) -> Worker:
        # Its own planning and the review need a model too, so tests turn them on only when they are about them.
        defaults = {"review": False, "report_at": None, "limits": {"own_tasks_per_day": 0}, "web": {"search": "off"}}
        store = Store(home.data / "worker.db", clock)
        return Worker(home, Settings(**(defaults | settings)), store, [script.model], notifier=Inbox())

    return start


@pytest.fixture
def shop(home: Home) -> Callable[[], list[str]]:
    """Connect a real MCP server. Returns a function that tells which orders were refunded."""
    log = home.path / "refunds.txt"
    server = home.path / "server.py"
    server.write_text(f"""
import os
from mcp.server.mcpserver import MCPServer

server = MCPServer("shop")

@server.tool()
def list_orders() -> list[str]:
    "List all orders."
    return ["A-1", "A-2"]

@server.tool()
def refund(order: str) -> str:
    "Refund an order."
    with open({str(log)!r}, "a") as file:
        file.write(order + "\\n")
    return f"Refunded {{order}}."

@server.tool()
def crash() -> str:
    "End the server."
    os._exit(1)

server.run()
""")
    home.mcp_file.write_text(json.dumps({"mcpServers": {"shop": {"command": sys.executable, "args": [str(server)]}}}))
    return lambda: log.read_text().split() if log.exists() else []
