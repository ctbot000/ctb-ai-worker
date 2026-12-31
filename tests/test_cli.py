import asyncio
import logging
import os
import signal
import subprocess
import sys
import time

import pytest
from conftest import Script, call, hand_in
from filelock import FileLock
from typer.testing import CliRunner

from ctb_worker.cli import Place, app, log_to_screen_and_file
from ctb_worker.store import Store


@pytest.fixture
def ctb(home, monkeypatch):
    """Run a `ctb-worker` command in the worker's folder."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    def command(*args, code=0, stdin=None):
        result = CliRunner().invoke(app, ["--home", str(home.path), *args], input=stdin)
        assert result.exit_code == code, result.output + str(result.exception)
        return result.output

    return command


def work(worker):
    asyncio.run(worker.run(once=True))


def test_add_shows_up_in_status(ctb):
    assert "Task 1 is in the backlog." in ctb("add", "Write a note about tea.\nKeep it short.")
    assert "Task 2" in ctb("add", "-", stdin="From a file")
    status = ctb("status")
    assert "CTB Worker is not running." in status
    assert "1  todo     manager  Write a note about tea." in status
    assert "Keep it short." in ctb("show", "1")
    assert "empty" in ctb("add", "  ", code=2)


def test_answer_a_question(ctb, store, hire):
    ctb("add", "Draft the launch post.")
    work(hire(Script([call("ask_manager", question="Which date?")])))
    assert 'Which date?\n→ ctb-worker answer 1 "…"' in ctb("status")
    assert "is a question" in ctb("approve", "1", code=1)
    assert "is a question" in ctb("deny", "1", code=1)
    ctb("answer", "1", "May 1.")
    assert store.task(1).state == "todo"
    assert "already been decided" in ctb("answer", "1", "May 2.", code=1)
    work(hire(Script([call("write_file", path="post.md", content="May 1!")], hand_in())))
    shown = ctb("show", "1")
    assert "It asked: Which date?\nYou said: May 1." in shown
    assert '03-04 10:00  write_file {"path": "post.md", "content": "May 1!"}' in shown
    assert "ask_manager" not in shown


def test_approve_shows_everything_and_asks_first(ctb, store, hire, shop):
    ctb("add", "Refund order A-1.")
    work(hire(Script([call("shop_refund", order="A-1 " + "x" * 300)])))
    assert "x" * 300 in ctb("approve", "1", stdin="n\n", code=1)
    assert store.task(1).state == "waiting"
    assert "needs `ctb-worker approve 1`" in ctb("answer", "1", "ok", code=1)
    ctb("approve", "1", stdin="y\n")
    assert store.task(1).state == "todo"
    assert "You approved" in ctb("show", "1")
    assert store.calls(1) == []
    work(hire(Script(hand_in())))
    assert [text[:12] for _, text in store.calls(1)] == ["shop_refund "]


def test_deny_with_a_reason(ctb, store, hire, shop):
    ctb("add", "Refund order A-1.")
    work(hire(Script([call("shop_refund", order="A-1")])))
    ctb("deny", "1", "Too late.")
    assert "You denied: Too late." in ctb("show", "1")
    work(hire(Script(hand_in())))
    assert shop() == []


def test_reply_cancel_and_report(ctb, store, hire):
    ctb("add", "Write a note.")
    assert "isn't finished yet" in ctb("reply", "1", "More.", code=1)
    work(hire(Script([call("write_file", path="a.md", content="A")], hand_in("Wrote [bold] it."))))
    shown = ctb("show", "1")
    assert "Wrote [bold] it.\nFiles: workspace/a.md" in shown
    assert 'write_file {"path": "a.md", "content": "A"}' in shown
    ctb("reply", "1", "Longer, please.")
    assert store.task(1).state == "todo"
    ctb("cancel", "1")
    assert "already cancelled" in ctb("cancel", "1", code=1)
    assert "There is no task 9." in ctb("show", "9", code=1)
    work(hire(Script()))
    assert "Nothing happened" in ctb("report", "--day", "2020-01-01")


def test_report_of_a_day(ctb, home, hire):
    ctb("add", "Write a note.")
    worker = hire(Script(hand_in("Wrote it.")))
    worker.store.clock = Store(home.data / "worker.db").clock  # The real time, as the command uses it.
    work(worker)
    report = ctb("report")
    assert "Finished:\n- 1. Write a note." in report
    assert "Wrote it." in report


def test_run_explains_what_is_missing(ctb, home):
    assert "The model needs ANTHROPIC_API_KEY." in ctb("run", "--once", code=1)
    with FileLock(home.data / "run.lock"):
        assert "is running" in ctb("status")
        assert "already running" in ctb("run", code=1)
    home.settings_file.unlink()
    assert "There is no worker.toml" in ctb("status", code=1)


def test_tracebacks_only_go_into_the_file(home, capsys):
    Place.home = home
    root, log = logging.getLogger(), logging.getLogger("ctb_worker")
    before = root.handlers, log.handlers, log.propagate
    try:
        log_to_screen_and_file()
        log.error("Task 1 broke off", exc_info=RuntimeError("no such page"))
        logging.getLogger("some.library").warning("The library is worried")
    finally:
        root.handlers, log.handlers, log.propagate = before
        logging.captureWarnings(False)
    screen = capsys.readouterr()
    assert screen.out.split("  ", 1)[1].strip() == "Task 1 broke off"
    assert screen.err == ""
    written = (home.data / "worker.log").read_text()
    assert "RuntimeError: no such page" in written
    assert "The library is worried" in written


def test_stops_cleanly_when_a_service_manager_ends_it(home):
    """The whole program as a process. Its model doesn't exist, so it has nothing to do but wait."""
    home.settings_file.write_text("report_at = '18:00'\n[limits]\nown_tasks_per_day = 0")
    env = os.environ | {"CTB_WORKER_MODEL": "ollama:none", "OLLAMA_BASE_URL": "http://127.0.0.1:9/v1"}
    command = [sys.executable, "-m", "ctb_worker", "--home", str(home.path), "run"]
    process = subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        log = home.data / "worker.log"
        deadline = time.monotonic() + 30
        while not (log.exists() and "starts work with ollama:none" in log.read_text()):
            assert process.poll() is None and time.monotonic() < deadline, process.communicate()
            time.sleep(0.1)
        process.send_signal(signal.SIGTERM)
        output, _ = process.communicate(timeout=30)
    finally:
        process.kill()
    assert "goes on from here next time" in output
    assert process.returncode == 0
