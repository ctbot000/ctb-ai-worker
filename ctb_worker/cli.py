"""The commands of `ctb-worker`."""

import asyncio
import logging
import os
import signal
import sys
import warnings
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from datetime import datetime, timedelta
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Annotated, Any

import typer
from filelock import FileLock, Timeout

from ctb_worker import __version__
from ctb_worker.config import ConfigError, Home, Settings
from ctb_worker.report import build_report, cost, request_text, result_text
from ctb_worker.store import FINISHED, NotPossible, Request, Store
from ctb_worker.text import plain, short

app = typer.Typer(
    help="An autonomous AI worker for CTB that runs on any LLM.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)
log = logging.getLogger("ctb_worker")

TaskNumber = Annotated[int, typer.Argument(metavar="TASK", help="The number of a task.")]
RequestNumber = Annotated[int, typer.Argument(metavar="REQUEST", help="The number of a request in `status`.")]
ModelName = Annotated[str, typer.Option("--model", help="Use this model instead, such as openai:gpt-5.6-sol.")]


class Place:
    """The worker's folder, set by --home for all commands."""

    home = Home(Path("."))


@contextmanager
def told_plainly() -> Iterator[None]:
    """Show what the manager has to fix as one message instead of a traceback."""
    try:
        yield
    except (ConfigError, NotPossible) as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(1) from error


@contextmanager
def opened(model: str = "") -> Iterator[tuple[Settings, Store]]:
    """The settings and the database of the worker."""
    with told_plainly():
        settings = Place.home.settings(model)
        Place.home.prepare()
        store = Store(Place.home.data / "worker.db")
        try:
            yield settings, store
        finally:
            store.close()


def is_running() -> bool:
    lock = FileLock(Place.home.data / "run.lock")
    try:
        with lock.acquire(blocking=False):
            return False
    except Timeout:
        return True


def show_version(wanted: bool) -> None:
    if wanted:
        typer.echo(__version__)
        raise typer.Exit


@app.callback()
def main(
    home: Annotated[
        Path, typer.Option(envvar="CTB_WORKER_HOME", help="The worker's folder, which holds worker.toml.")
    ] = Path("."),
    _: Annotated[
        bool, typer.Option("--version", callback=show_version, is_eager=True, help="Show the version.")
    ] = False,
) -> None:
    Place.home = Home(home)


@app.command()
def run(
    once: Annotated[bool, typer.Option("--once", help="Stop when there is nothing left to do right now.")] = False,
    model: ModelName = "",
) -> None:
    """Start working. Runs until you press Ctrl+C."""
    # These load the model libraries, which the short commands shouldn't wait for.
    from pydantic_ai import CostNotFoundWarning

    from ctb_worker.agent import connected_services, search_tools
    from ctb_worker.company import read_company
    from ctb_worker.llm import SMALL_WINDOW, check_budget, connect, context_window, label
    from ctb_worker.notify import Notifier
    from ctb_worker.worker import Worker, WorkerStopped

    # Unknown prices are checked before the start instead.
    warnings.filterwarnings("ignore", category=CostNotFoundWarning)
    with opened(model) as (settings, store):
        try:
            lock = FileLock(Place.home.data / "run.lock").acquire(blocking=False)
        except Timeout:
            raise ConfigError(f"This worker is already running in {Place.home.path}.") from None
        with lock:
            log_to_screen_and_file()
            models = connect(settings.model)
            check_budget(models, settings.limits)
            # Find mistakes in the setup now, and not in the first task.
            read_company(Place.home)
            search_tools(settings)
            connected_services(Place.home, settings)
            notifier = Notifier(os.environ.get("CTB_NOTIFY", ""))

            async def work() -> None:
                stop_on_sigterm()
                window = await context_window(models, settings.model)
                if window and window < SMALL_WINDOW:
                    log.warning("The model has a context window of only %d tokens. See `ctb-worker check`", window)
                log.info("%s starts work with %s", settings.name, ", ".join(map(label, models)))
                await Worker(Place.home, settings, store, models, window=window, notifier=notifier).run(once=once)

            try:
                asyncio.run(work())
            except WorkerStopped as stopped:
                raise ConfigError(f"Stopped: {stopped}") from None
            except (KeyboardInterrupt, asyncio.CancelledError):
                log.info("Stopped. Unfinished work goes on from here next time")


def stop_on_sigterm() -> None:
    """Stop as cleanly when a service manager ends the worker as with Ctrl+C."""
    task = asyncio.current_task()
    if task:
        with suppress(NotImplementedError):  # Windows has no such signals.
            asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, task.cancel)


class WithoutTracebacks(logging.Formatter):
    def formatException(self, _: Any) -> str:
        return ""


def log_to_screen_and_file() -> None:
    """Tracebacks, and what the libraries have to say, only go into the file."""
    log.setLevel(logging.INFO)
    log.propagate = False
    screen = logging.StreamHandler(sys.stdout)
    screen.setFormatter(WithoutTracebacks("%(asctime)s  %(message)s", "%H:%M:%S"))
    file = RotatingFileHandler(Place.home.data / "worker.log", maxBytes=2_000_000, backupCount=3, encoding="utf-8")
    file.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.handlers = [screen, file]
    logging.getLogger().handlers = [file]
    logging.captureWarnings(True)


@app.command()
def add(task: Annotated[str, typer.Argument(help='What to do, or "-" to read it from standard input.')]) -> None:
    """Give the worker a task."""
    text = (sys.stdin.read() if task == "-" else task).strip()
    if not text:
        raise typer.BadParameter("The task is empty.")
    with opened() as (_, store):
        added = store.add_task(short(text.splitlines()[0]), text, "manager")
        typer.echo(f"Task {added.id} is in the backlog.")
        if not is_running():
            typer.echo("The worker isn't running. Start it with `ctb-worker run`.")


@app.command()
def status() -> None:
    """Show what the worker is doing and what it needs from you."""
    with opened() as (settings, store):
        now = store.clock().astimezone(settings.tz)
        spent = store.spent(now.replace(hour=0, minute=0, second=0, microsecond=0))
        budget = f"${settings.limits.usd_per_day:.2f}"
        if settings.limits.tokens_per_day:
            budget += f" or {settings.limits.tokens_per_day:,} tokens"
        typer.echo(f"{settings.name} is {'running' if is_running() else 'not running'}.")
        typer.echo(f"Used today: {cost(spent)}, of {budget}.")
        if requests := store.open_requests():
            typer.echo("\nWaiting for you:")
            for request in requests:
                typer.echo(f"\n{request_text(request, store.task(request.task_id))}")
        backlog = store.tasks(["working", "todo", "waiting"])
        finished = store.tasks(FINISHED, limit=10)
        for title, tasks in (("Backlog", backlog), ("Finished lately", finished)):
            if tasks:
                typer.echo(f"\n{title}:")
                for task in tasks:
                    typer.echo(f"{task.id:>5}  {task.state:<8} {task.source:<8} {short(task.title)}")


@app.command()
def show(task: TaskNumber) -> None:
    """Show everything about a task: its result, its steps and what you decided."""
    with opened() as (settings, store):
        found = store.task(task)
        typer.echo(f"Task {found.id}: {plain(found.title)}")
        spend = store.spent_on(found.id)
        typer.echo(f"{found.state}, from {found.source}, {spend.requests} steps, {cost(spend)}")
        moments = [("added", found.created_at), ("finished", found.finished_at)]
        typer.echo(", ".join(f"{name} {at.astimezone(settings.tz):%Y-%m-%d %H:%M %Z}" for name, at in moments if at))
        if found.brief != found.title:
            typer.echo(f"\n{plain(found.brief)}")
        if found.source != "manager" and found.origin:
            typer.echo(f"\nFor: {plain(found.origin)}")
        if found.said:
            typer.echo(f"\nYou added:\n{plain(found.said)}")
        for request in store.requests(found.id):
            typer.echo(f"\n{request_text(request, found)}" if request.decided_at is None else f"\n{decided(request)}")
        if calls := store.calls(found.id):
            typer.echo("\nWhat it did:")
            for at, text in calls:
                typer.echo(f"  {at.astimezone(settings.tz):%m-%d %H:%M}  {text}")
        if found.summary:
            typer.echo(f"\nResult:\n{result_text(found)}")


def decided(request: Request) -> str:
    """A settled request in one or two lines."""
    if request.kind == "question":
        return f"It asked: {plain(request.detail)}\nYou said: {plain(request.reply)}"
    answer = "approved" if request.approved else f"denied: {plain(request.reply)}"
    return f"It wanted to use {request.tool} {short(request.detail, 200)}\nYou {answer}"


@app.command()
def approve(
    request: RequestNumber,
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Don't ask again.")] = False,
) -> None:
    """Let the worker do what a request asks for, once."""
    with opened() as (_, store):
        found = store.request(request)
        if found.kind != "approval":
            raise NotPossible(f"Request {request} is a question. Use `ctb-worker answer {request}`.")
        typer.echo(request_text(found, store.task(found.task_id)).rsplit("\n", 1)[0])
        if not yes:
            typer.confirm("\nLet the worker do this?", abort=True)
        store.decide(request, approved=True)
        typer.echo("Approved.")


@app.command()
def deny(request: RequestNumber, reason: Annotated[str, typer.Argument(help="Why, for the worker.")] = "") -> None:
    """Refuse what a request asks for. The worker goes on without it."""
    with opened() as (_, store):
        if store.request(request).kind != "approval":
            raise NotPossible(f"Request {request} is a question. Use `ctb-worker answer {request}`.")
        store.decide(request, approved=False, reply=reason)
        typer.echo("Denied.")


@app.command()
def answer(request: RequestNumber, text: Annotated[str, typer.Argument(help="Your answer.")]) -> None:
    """Answer a question of the worker."""
    with opened() as (_, store):
        if store.request(request).kind != "question":
            raise NotPossible(f"Request {request} needs `ctb-worker approve {request}` or `ctb-worker deny {request}`.")
        store.decide(request, approved=True, reply=text)
        typer.echo("Answered.")


@app.command()
def reply(task: TaskNumber, text: Annotated[str, typer.Argument(help="What to change or add.")]) -> None:
    """Send a finished task back with a remark. The worker remembers how it did the task."""
    with opened() as (_, store):
        store.reopen(task, text)
        typer.echo(f"Task {task} is in the backlog again.")


@app.command()
def cancel(task: TaskNumber) -> None:
    """Cancel a task. If the worker is on it, it stops before its next step."""
    with opened() as (_, store):
        store.cancel(task)
        typer.echo(f"Task {task} is cancelled.")


@app.command()
def report(
    day: Annotated[
        datetime | None, typer.Option(formats=["%Y-%m-%d"], metavar="YYYY-MM-DD", help="Another day than today.")
    ] = None,
) -> None:
    """Show what the worker did on a day."""
    with opened() as (settings, store):
        now = store.clock().astimezone(settings.tz)
        start = (day or now).replace(tzinfo=settings.tz, hour=0, minute=0, second=0, microsecond=0)
        end = min(start + timedelta(days=1), now)
        typer.echo(build_report(store, settings, start, end) or "Nothing happened on that day.")


@app.command()
def check(
    notify: Annotated[bool, typer.Option("--notify", help="Also send a test notification.")] = False,
    model: ModelName = "",
) -> None:
    """Try the model, the web search, the connected services and the settings."""
    from pydantic_ai import CostNotFoundWarning

    from ctb_worker.check import check as run_checks
    from ctb_worker.llm import connect
    from ctb_worker.notify import Notifier

    warnings.filterwarnings("ignore", category=CostNotFoundWarning)
    with told_plainly():
        settings = Place.home.settings(model)
        Place.home.prepare()
        notifier = Notifier(os.environ.get("CTB_NOTIFY", ""))
        passed = asyncio.run(run_checks(Place.home, settings, connect(settings.model), notifier, notify=notify))
    typer.echo("Ready to work." if passed else "Not ready yet.")
    raise typer.Exit(0 if passed else 1)
