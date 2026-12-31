"""Try everything that a worker depends on, before it is left alone."""

import time

from pydantic import BaseModel
from pydantic_ai import Agent
from pydantic_ai.models import Model
from pydantic_ai.models.ollama import OllamaModel
from pydantic_ai.usage import UsageLimits

from ctb_worker.agent import connected_services, needs_approval, search_tools
from ctb_worker.company import read_company
from ctb_worker.config import ConfigError, Home, Settings
from ctb_worker.llm import SMALL_WINDOW, check_budget, context_window, is_local, label, model_settings, stream
from ctb_worker.notify import Notifier
from ctb_worker.text import short


class Sum(BaseModel):
    """Report the result."""

    number: int


class Checklist:
    """Prints one line per check, and remembers whether one failed."""

    def __init__(self) -> None:
        self.passed = True

    def ok(self, text: str) -> None:
        print(f"  ok    {text}", flush=True)

    def note(self, text: str) -> None:
        print(f"  note  {text}", flush=True)

    def fail(self, text: str) -> None:
        self.passed = False
        print(f"  FAIL  {text}", flush=True)


async def check(home: Home, settings: Settings, models: list[Model], notifier: Notifier, *, notify: bool) -> bool:
    """True when the worker can start."""
    out = Checklist()
    out.ok(f"company files: {len(read_company(home)):,} characters")
    window = await context_window(models, settings.model)
    for model in models:
        await _check_model(out, model, settings, window)
    _check_limits(out, settings, models, window)
    await _check_search(out, settings)
    await _check_services(out, home, settings)
    if not len(notifier.services):
        out.note("notifications: CTB_NOTIFY isn't set, so questions only show in `ctb-worker status`")
    elif not notify:
        out.ok("notifications: set up. `ctb-worker check --notify` sends a test message")
    elif await notifier.send(f"{settings.name}: test", "Notifications work."):
        out.ok("notifications: test message sent")
    else:
        out.fail("notifications: the test message didn't get through")
    return out.passed


async def _check_model(out: Checklist, model: Model, settings: Settings, window: int | None) -> None:
    """A worker is useless unless its model can call tools and hand in structured results, so try both."""
    called: list[tuple[int, int]] = []

    def add(a: int, b: int) -> int:
        """Add two numbers."""
        called.append((a, b))
        return a + b

    answer = model_settings(settings.model, window)
    agent = Agent(model, output_type=Sum, tools=[add], model_settings=answer, retries=2)
    started = time.monotonic()
    try:
        result = await agent.run(
            "Use the add tool to add 1734 and 2589, then report the number.",
            event_stream_handler=stream,
            usage_limits=UsageLimits(request_limit=6),
        )
    except Exception as error:
        out.fail(f"model {label(model)}: {type(error).__name__}: {short(str(error), 400)}")
        return
    seconds = time.monotonic() - started
    if result.output.number == 4323 and called:
        out.ok(f"model {label(model)}: answers and uses tools ({seconds:.1f} s)")
    else:
        out.fail(f"model {label(model)}: answers, but doesn't use tools reliably. Pick a stronger one")


def _check_limits(out: Checklist, settings: Settings, models: list[Model], window: int | None) -> None:
    try:
        check_budget(models, settings.limits)
    except ConfigError as error:
        out.fail(f"budget: {error}")
    else:
        tokens = f", {settings.limits.tokens_per_day:,} tokens a day" if settings.limits.tokens_per_day else ""
        free = " (a local model is free)" if all(map(is_local, models)) else ""
        out.ok(f"budget: ${settings.limits.usd_per_day:.2f} a day{tokens}{free}")
    if window is None:
        out.note("context window: not known. If it is under 200,000 tokens, set model.context_window")
    elif window >= SMALL_WINDOW:
        out.ok(f"context window: {window:,} tokens")
    else:
        advice = "Give the model more room"
        if any(isinstance(model, OllamaModel) for model in models):
            advice = "Start Ollama with more: OLLAMA_CONTEXT_LENGTH=32768 ollama serve"
        out.fail(f"context window: only {window:,} tokens, too few for real tasks. {advice}")


async def _check_search(out: Checklist, settings: Settings) -> None:
    if settings.web.search == "off":
        out.note("web search: off")
        return
    try:
        results = await search_tools(settings)[0].function("open source software")
    except ConfigError as error:
        out.fail(f"web search: {error}")
    except Exception as error:
        # Search services refuse now and then. The worker copes with that during a task.
        out.note(f"web search: {settings.web.search} doesn't answer now: {short(str(error), 200)}")
    else:
        out.ok(f"web search: {settings.web.search} returned {len(results)} results")


async def _check_services(out: Checklist, home: Home, settings: Settings) -> None:
    try:
        services = connected_services(home, settings)
    except ConfigError as error:
        out.fail(f"connected services: {error}")
        return
    if not services:
        out.note("connected services: none. mcp.example.json shows how to add some")
    for name, toolset in services.items():
        try:
            async with toolset:
                # Inside the approval rule and the name prefix is the connection itself.
                tools = [f"{name}_{tool.name}" for tool in await toolset.wrapped.wrapped.list_tools()]
        except Exception as error:
            out.fail(f"service {name}: {type(error).__name__}: {short(str(error), 200)}")
            continue
        ask = [tool for tool in tools if needs_approval(settings, tool)]
        out.ok(f"service {name}: {len(tools)} tools, {len(ask)} of them wait for approval")
