"""What the manager gets to read. Built from the database, so no model can embellish it."""

from datetime import datetime

from ctb_worker.config import Settings
from ctb_worker.store import Request, Spend, Store, Task
from ctb_worker.text import call_text, plain, short


def cost(spend: Spend) -> str:
    money = f"${spend.usd:.2f}, " if spend.usd else ""
    return f"{money}{spend.tokens:,} tokens"


def request_text(request: Request, task: Task) -> str:
    """An open question or approval, with the command that settles it."""
    about = f"Request {request.id}, from task {task.id} ({short(task.title)})"
    if request.kind == "question":
        return f'{about}\n{plain(request.detail)}\n→ ctb-worker answer {request.id} "…"'
    action = call_text(request.tool, request.detail)
    return f'{about}\n{action}\n→ ctb-worker approve {request.id}, or ctb-worker deny {request.id} "why"'


def result_text(task: Task) -> str:
    lines = [plain(task.summary)]
    if task.files:
        lines.append("Files: " + ", ".join(f"workspace/{plain(file)}" for file in task.files))
    return "\n".join(lines)


def _indent(text: str) -> str:
    return text.replace("\n", "\n  ")


def build_report(store: Store, settings: Settings, start: datetime, end: datetime) -> str:
    """What happened from `start` to `end`, and what is open now. Empty when there is nothing to tell."""
    finished = store.finished_between(start, end)
    sections = {
        "Finished": [
            f"{t.id}. {short(t.title)} ({cost(store.spent_on(t.id))})\n{result_text(t)}"
            for t in finished
            if t.state == "done"
        ],
        "Not finished": [f"{t.id}. {short(t.title)}\n{result_text(t)}" for t in finished if t.state == "failed"],
        "Waiting for you": [request_text(r, store.task(r.task_id)) for r in store.open_requests()],
        "Next": [f"{t.id}. {short(t.title)}" for t in store.tasks(["working", "todo"])],
    }
    spend = store.spent(start, end)
    if not any(sections.values()) and not spend.tokens:
        return ""
    day = start.astimezone(settings.tz)
    lines = [f"{settings.name}, {day:%Y-%m-%d %H:%M} to {end.astimezone(settings.tz):%Y-%m-%d %H:%M %Z}"]
    for title, entries in sections.items():
        if entries:
            lines += ["", f"{title}:", *(f"- {_indent(entry)}" for entry in entries)]
    return "\n".join([*lines, "", f"Used: {cost(spend)}"])
