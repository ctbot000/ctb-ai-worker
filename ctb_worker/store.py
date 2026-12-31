"""The worker's database: its tasks, what it asks its manager, and what it has spent."""

import json
import sqlite3
from collections.abc import Callable, Iterable
from dataclasses import dataclass, fields
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

type State = Literal["todo", "working", "waiting", "done", "failed", "cancelled"]
type Source = Literal["manager", "duty", "plan"]

OPEN: tuple[State, ...] = ("todo", "working", "waiting")
FINISHED: tuple[State, ...] = ("done", "failed")

# Conversations are the bulk of the database. Later than this, a task only keeps its result.
KEEP_CONVERSATIONS = timedelta(days=30)
# A task that was running this often when the process died is probably what kills it.
MAX_CRASHES = 3

SCHEMA = """
CREATE TABLE IF NOT EXISTS tasks (
    id INTEGER PRIMARY KEY,
    title TEXT NOT NULL,
    brief TEXT NOT NULL,
    source TEXT NOT NULL,
    origin TEXT NOT NULL,               -- the duty's name, or the goal a planned task serves
    state TEXT NOT NULL DEFAULT 'todo',
    summary TEXT NOT NULL DEFAULT '',
    files TEXT NOT NULL DEFAULT '[]',
    said TEXT NOT NULL DEFAULT '',      -- everything the manager added to the task later
    message TEXT NOT NULL DEFAULT '',   -- the part of it that the model hasn't seen yet
    conversation BLOB,
    reviewed INTEGER NOT NULL DEFAULT 0,
    step_base INTEGER NOT NULL DEFAULT 0, -- steps used before the manager reopened the task
    tries INTEGER NOT NULL DEFAULT 0,     -- runs that broke down because of the task
    stalls INTEGER NOT NULL DEFAULT 0,    -- runs in a row that broke off because of the model
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    finished_at TEXT
);
CREATE INDEX IF NOT EXISTS tasks_by_state ON tasks (state);
CREATE TABLE IF NOT EXISTS requests (
    id INTEGER PRIMARY KEY,
    task_id INTEGER NOT NULL REFERENCES tasks (id),
    call_id TEXT NOT NULL,
    kind TEXT NOT NULL,                 -- approval or question
    tool TEXT NOT NULL,
    detail TEXT NOT NULL,               -- the question, or the tool's arguments as JSON
    created_at TEXT NOT NULL,
    decided_at TEXT,
    approved INTEGER,
    reply TEXT NOT NULL DEFAULT '',
    used_at TEXT                        -- set before an approved action starts, so it never starts twice
);
CREATE INDEX IF NOT EXISTS requests_by_task ON requests (task_id);
CREATE TABLE IF NOT EXISTS calls (
    id INTEGER PRIMARY KEY,
    task_id INTEGER NOT NULL REFERENCES tasks (id),
    at TEXT NOT NULL,
    text TEXT NOT NULL                  -- the tool and the beginning of its arguments
);
CREATE INDEX IF NOT EXISTS calls_by_task ON calls (task_id);
CREATE TABLE IF NOT EXISTS spend (
    id INTEGER PRIMARY KEY,
    task_id INTEGER,
    at TEXT NOT NULL,
    requests INTEGER NOT NULL,
    tokens INTEGER NOT NULL,
    usd REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS spend_by_time ON spend (at);
CREATE TABLE IF NOT EXISTS notes (name TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


@dataclass(frozen=True)
class Spend:
    requests: int = 0
    tokens: int = 0
    usd: float = 0.0


@dataclass(frozen=True)
class Task:
    id: int
    title: str
    brief: str
    source: Source
    origin: str
    state: State
    summary: str
    files: list[str]
    said: str
    message: str
    conversation: bytes | None
    reviewed: bool
    step_base: int
    tries: int
    stalls: int
    created_at: datetime
    updated_at: datetime
    finished_at: datetime | None


@dataclass(frozen=True)
class Request:
    id: int
    task_id: int
    call_id: str
    kind: Literal["approval", "question"]
    tool: str
    detail: str
    created_at: datetime
    decided_at: datetime | None
    approved: bool | None
    reply: str
    used_at: datetime | None


class NotPossible(Exception):
    """What the manager asked for doesn't fit the state of the task or request."""


# Lists leave out the conversations, which can be megabytes each.
LISTED = ", ".join("NULL AS conversation" if field.name == "conversation" else field.name for field in fields(Task))


def utc_now() -> datetime:
    return datetime.now(UTC)


def _text(moment: datetime) -> str:
    # One format in one zone, so that SQLite can compare the texts.
    return moment.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _row(kind: type, row: sqlite3.Row) -> Any:
    values = dict(row)
    for name, value in values.items():
        if name.endswith("_at") and value is not None:
            values[name] = datetime.fromisoformat(value)
    if "files" in values:
        values |= {"files": json.loads(values["files"]), "reviewed": bool(values["reviewed"])}
    return kind(**values)


class Store:
    def __init__(self, path: Path, clock: Callable[[], datetime] = utc_now) -> None:
        self.clock = clock
        # The worker and the commands of its manager use the database at the same time.
        self.db = sqlite3.connect(path, timeout=30)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode = WAL")
        self.db.execute("PRAGMA foreign_keys = ON")
        self.db.executescript(SCHEMA)

    def close(self) -> None:
        self.db.close()

    def _now(self) -> str:
        return _text(self.clock())

    def _update(self, task_id: int, only: State | None = None, **values: Any) -> bool:
        """Change a task. With `only`, leave it alone unless it is in that state, and return False."""
        values["updated_at"] = self._now()
        columns = ", ".join(f"{name} = ?" for name in values)
        where, more = (" AND state = ?", (only,)) if only else ("", ())
        cursor = self.db.execute(f"UPDATE tasks SET {columns} WHERE id = ?{where}", (*values.values(), task_id, *more))
        return cursor.rowcount > 0

    # Tasks

    def add_task(self, title: str, brief: str, source: Source, origin: str = "") -> Task:
        now = self._now()
        with self.db:
            cursor = self.db.execute(
                "INSERT INTO tasks (title, brief, source, origin, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
                (title, brief, source, origin, now, now),
            )
        return self.task(cursor.lastrowid or 0)

    def task(self, task_id: int) -> Task:
        row = self.db.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
        if row is None:
            raise NotPossible(f"There is no task {task_id}.")
        return _row(Task, row)

    def state(self, task_id: int) -> State:
        return self.db.execute("SELECT state FROM tasks WHERE id = ?", (task_id,)).fetchone()[0]

    def tasks(self, states: Iterable[State], limit: int = 1000) -> list[Task]:
        """The latest tasks in these states, oldest first and without their conversations."""
        states = tuple(states)
        rows = self.db.execute(
            f"SELECT {LISTED} FROM tasks WHERE state IN ({', '.join('?' * len(states))}) ORDER BY id DESC LIMIT ?",
            (*states, limit),
        )
        return [_row(Task, row) for row in rows][::-1]

    def finished_between(self, start: datetime, end: datetime) -> list[Task]:
        rows = self.db.execute(
            f"SELECT {LISTED} FROM tasks WHERE state IN ('done', 'failed') AND finished_at >= ? AND finished_at < ? "
            "ORDER BY finished_at, id",
            (_text(start), _text(end)),
        )
        return [_row(Task, row) for row in rows]

    def planned_since(self, start: datetime) -> int:
        """How many tasks the worker has given itself since `start`."""
        query = "SELECT count(*) FROM tasks WHERE source = 'plan' AND created_at >= ?"
        return self.db.execute(query, (_text(start),)).fetchone()[0]

    def duty_open(self, name: str) -> bool:
        query = "SELECT 1 FROM tasks WHERE source = 'duty' AND origin = ? AND state IN ('todo', 'working', 'waiting')"
        return self.db.execute(query, (name,)).fetchone() is not None

    def next_task(self) -> Task | None:
        """What to work on now: begun tasks first, then the manager's, then duties, then the worker's own."""
        row = self.db.execute(
            # A task that keeps breaking off lets the others go first, so it can't hold them all up.
            "SELECT * FROM tasks WHERE state = 'todo' ORDER BY stalls, conversation IS NULL, "
            "CASE source WHEN 'manager' THEN 0 WHEN 'duty' THEN 1 ELSE 2 END, id LIMIT 1"
        ).fetchone()
        return _row(Task, row) if row else None

    def start(self, task_id: int) -> None:
        with self.db:
            self._update(task_id, state="working")

    def save_step(self, task_id: int, conversation: bytes, spend: Spend) -> None:
        """Keep the conversation up to here, together with what it has cost since the last step."""
        # Before the first answer of a run, nothing shows yet that the model works again.
        progress = {"stalls": 0} if spend.requests else {}
        with self.db:
            self._update(task_id, conversation=conversation, message="", **progress)
            self._spend(task_id, spend)

    def set_step_base(self, task_id: int, steps: int) -> None:
        with self.db:
            self._update(task_id, step_base=steps)

    def set_reviewed(self, task_id: int) -> None:
        with self.db:
            self._update(task_id, reviewed=1)

    def put_back(self, task_id: int, *, stalled: bool = False) -> None:
        """Return an interrupted task to the backlog. It carries on from its last saved step."""
        with self.db:
            self.db.execute(
                "UPDATE tasks SET state = 'todo', stalls = stalls + ?, updated_at = ? "
                "WHERE id = ? AND state = 'working'",
                (stalled, self._now(), task_id),
            )

    def start_over(self, task_id: int, problem: str) -> None:
        """Return a task to the backlog to be done from the beginning, because its conversation led nowhere."""
        with self.db:
            self.db.execute(
                "UPDATE tasks SET state = 'todo', tries = tries + 1, conversation = NULL, reviewed = 0, step_base = 0, "
                "summary = ?, updated_at = ? WHERE id = ? AND state = 'working'",
                (problem, self._now(), task_id),
            )

    def add_call(self, task_id: int, text: str) -> int:
        """Keep what the worker does. Conversations don't, because old parts of long ones are summarized."""
        with self.db:
            values = (task_id, self._now(), text)
            return self.db.execute("INSERT INTO calls (task_id, at, text) VALUES (?, ?, ?)", values).lastrowid or 0

    def drop_call(self, call_id: int) -> None:
        with self.db:
            self.db.execute("DELETE FROM calls WHERE id = ?", (call_id,))

    def calls(self, task_id: int) -> list[tuple[datetime, str]]:
        rows = self.db.execute("SELECT at, text FROM calls WHERE task_id = ? ORDER BY id", (task_id,))
        return [(datetime.fromisoformat(at), text) for at, text in rows]

    def add_file(self, task_id: int, file: str) -> None:
        """Remember a file that the task has saved."""
        with self.db:
            self.db.execute(
                "UPDATE tasks SET files = json_insert(files, '$[#]', ?) "
                "WHERE id = ? AND NOT EXISTS (SELECT 1 FROM json_each(files) WHERE value = ?)",
                (file, task_id, file),
            )

    def finish(self, task_id: int, state: State, summary: str, files: Iterable[str] | None = None) -> bool:
        """Record the result. False when the manager has cancelled the task meanwhile."""
        values: dict[str, Any] = {} if files is None else {"files": json.dumps(list(files))}
        with self.db:
            return self._update(
                task_id, only="working", state=state, summary=summary, finished_at=self._now(), stalls=0, **values
            )

    def cancel(self, task_id: int) -> None:
        task = self.task(task_id)
        if task.state not in OPEN:
            raise NotPossible(f"Task {task_id} is already {task.state}.")
        with self.db:
            self._update(task_id, state="cancelled", finished_at=self._now())

    def reopen(self, task_id: int, message: str) -> None:
        """Hand a finished task back to the worker with something to add or change."""
        task = self.task(task_id)
        if task.state in OPEN:
            raise NotPossible(f"Task {task_id} isn't finished yet, it is {task.state}.")
        # A cancelled task can have stopped in the middle of a question, so it begins anew.
        anew = {"conversation": None, "step_base": 0} if task.state == "cancelled" else {}
        with self.db:
            self._update(
                task_id,
                state="todo",
                message=message,
                said=f"{task.said}\n{message}".strip(),
                reviewed=0,
                tries=0,
                stalls=0,
                finished_at=None,
                **anew,
            )

    def recover(self) -> list[Task]:
        """Put back what a worker that died was working on, and forget old conversations."""
        crashed = self.tasks(["working"])
        with self.db:
            for task in crashed:
                if task.tries + 1 >= MAX_CRASHES:
                    problem = f"The worker stopped {MAX_CRASHES} times while doing this task."
                    self._update(task.id, state="failed", summary=problem, finished_at=self._now())
                else:
                    self._update(task.id, state="todo", tries=task.tries + 1)
            self.db.execute(
                "UPDATE tasks SET conversation = NULL WHERE finished_at < ?",
                (_text(self.clock() - KEEP_CONVERSATIONS),),
            )
        return crashed

    # Approvals and questions

    def wait(self, task_id: int, conversation: bytes, asked: Iterable[tuple[str, str, str, str]]) -> list[Request]:
        """Pause a task until its manager has decided on everything in `asked`: (call id, kind, tool, detail)."""
        with self.db:
            if not self._update(task_id, only="working", state="waiting", conversation=conversation, message=""):
                return []
            self.db.executemany(
                "INSERT INTO requests (task_id, call_id, kind, tool, detail, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                [(task_id, *request, self._now()) for request in asked],
            )
        return [request for request in self.requests(task_id) if request.decided_at is None]

    def requests(self, task_id: int) -> list[Request]:
        rows = self.db.execute("SELECT * FROM requests WHERE task_id = ? ORDER BY id", (task_id,))
        return [_row(Request, row) for row in rows]

    def open_requests(self) -> list[Request]:
        rows = self.db.execute(
            "SELECT requests.* FROM requests JOIN tasks ON tasks.id = task_id "
            "WHERE decided_at IS NULL AND state = 'waiting' ORDER BY requests.id"
        )
        return [_row(Request, row) for row in rows]

    def request(self, request_id: int) -> Request:
        """A request that still waits for a decision."""
        row = self.db.execute("SELECT * FROM requests WHERE id = ?", (request_id,)).fetchone()
        if row is None:
            raise NotPossible(f"There is no request {request_id}. `ctb-worker status` lists the open ones.")
        request: Request = _row(Request, row)
        if request.decided_at is not None:
            raise NotPossible(f"Request {request_id} has already been decided.")
        if (state := self.state(request.task_id)) != "waiting":
            raise NotPossible(f"Request {request_id} belongs to task {request.task_id}, which is {state}.")
        return request

    def decide(self, request_id: int, *, approved: bool, reply: str = "") -> bool:
        """Record the manager's decision. True when it was the last one that the task was waiting for."""
        request = self.request(request_id)
        with self.db:
            self.db.execute(
                "UPDATE requests SET decided_at = ?, approved = ?, reply = ? WHERE id = ?",
                (self._now(), approved, reply, request_id),
            )
            missing = "SELECT 1 FROM requests WHERE task_id = ? AND decided_at IS NULL"
            if self.db.execute(missing, (request.task_id,)).fetchone():
                return False
            self._update(request.task_id, state="todo")
        return True

    def use_decisions(self, task_id: int) -> dict[str, Request]:
        """The decisions on a task by call id, each as it was before this marked it as used."""
        decisions = {request.call_id: request for request in self.requests(task_id)}
        with self.db:
            self.db.execute(
                "UPDATE requests SET used_at = ? WHERE task_id = ? AND used_at IS NULL", (self._now(), task_id)
            )
        return decisions

    # Spending

    def _spend(self, task_id: int | None, spend: Spend) -> None:
        if spend.requests or spend.tokens:
            self.db.execute(
                "INSERT INTO spend (task_id, at, requests, tokens, usd) VALUES (?, ?, ?, ?, ?)",
                (task_id, self._now(), spend.requests, spend.tokens, spend.usd),
            )

    def add_spend(self, task_id: int | None, spend: Spend) -> None:
        with self.db:
            self._spend(task_id, spend)

    def spent(self, start: datetime, end: datetime | None = None) -> Spend:
        row = self.db.execute(
            "SELECT total(requests), total(tokens), total(usd) FROM spend WHERE at >= ? AND at < ?",
            (_text(start), _text(end) if end else "9999"),
        ).fetchone()
        return Spend(int(row[0]), int(row[1]), row[2])

    def spent_on(self, task_id: int) -> Spend:
        row = self.db.execute(
            "SELECT total(requests), total(tokens), total(usd) FROM spend WHERE task_id = ?", (task_id,)
        ).fetchone()
        return Spend(int(row[0]), int(row[1]), row[2])

    # Things to remember between runs, such as when a duty was last due

    def moment(self, name: str) -> datetime | None:
        row = self.db.execute("SELECT value FROM notes WHERE name = ?", (name,)).fetchone()
        return datetime.fromisoformat(row[0]) if row else None

    def set_moment(self, name: str, value: datetime) -> None:
        with self.db:
            self.db.execute(
                "INSERT INTO notes VALUES (?, ?) ON CONFLICT (name) DO UPDATE SET value = excluded.value",
                (name, _text(value)),
            )
