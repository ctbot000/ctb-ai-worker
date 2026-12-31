import asyncio
from datetime import timedelta

import pytest
from conftest import Script, call, hand_in, plan, text_of
from pydantic_ai.exceptions import (
    ModelAuthenticationError,
    ModelConnectionError,
    ModelQuotaExceededError,
    ModelRateLimitError,
)
from pydantic_ai.messages import TextPart

from ctb_worker.store import Spend, Store
from ctb_worker.worker import MAX_STALLS, WorkerStopped


def work(worker):
    """Let the worker do everything that it can do now."""
    asyncio.run(worker.run(once=True))


# Doing tasks


def test_does_a_task_and_keeps_the_result(home, store, hire):
    task = store.add_task("Write a note", "Write a note about tea.", "manager")
    script = Script([call("write_file", path="notes/tea.md", content="Tea.")], hand_in("Wrote it.", ["notes/tea.md"]))
    worker = hire(script)
    work(worker)

    done = store.task(task.id)
    assert (done.state, done.summary, done.files) == ("done", "Wrote it.", ["notes/tea.md"])
    assert (home.workspace / "notes/tea.md").read_text() == "Tea."
    assert "Write a note about tea." in text_of(script.seen[0])
    assert store.spent_on(task.id).requests == 2
    assert store.spent_on(task.id).tokens > 0
    assert worker.notifier.messages == [
        ("CTB Worker: Write a note is done", "Wrote it.\nFiles: workspace/notes/tea.md")
    ]


def test_knows_the_company_and_the_date(home, store, hire):
    store.add_task("Hello", "Say hello.", "manager")
    script = Script(hand_in())
    work(hire(script, name="Dana", role="writer"))
    instructions = script.infos[0].instructions
    assert "You are Dana, an AI worker at CTB. Your role: writer." in instructions
    assert "https://github.com/ctbot000" in instructions
    assert "Wednesday, 2026-03-04" in instructions
    assert str(home.path) not in instructions + script.last_text()


def test_lists_saved_files_that_the_report_forgot(store, hire):
    task = store.add_task("Note", "Write a note.", "manager")
    work(hire(Script([call("write_file", path="./a.md", content="A")], hand_in(files=[]))))
    assert store.task(task.id).files == ["a.md"]


def test_a_reply_without_a_hand_in_does_not_finish_the_task(store, hire):
    task = store.add_task("Note", "Write a note.", "manager")
    work(hire(Script([TextPart("I will start now.")], hand_in("Really done."))))
    assert store.task(task.id).summary == "Really done."


@pytest.mark.parametrize("file", ["missing.md", "../worker.toml"])
def test_a_report_can_only_name_files_in_the_workspace(store, hire, file):
    task = store.add_task("Note", "Write a note.", "manager")
    script = Script(hand_in(files=[file]), hand_in("Without the file."))
    work(hire(script))
    assert f"Not in the workspace: {file}" in script.last_text()
    assert store.task(task.id).files == []


def test_cannot_write_or_read_outside_the_workspace(home, store, hire):
    store.add_task("Escape", "Try it.", "manager")
    (home.path / "secret.txt").write_text("the secret")
    (home.workspace / "link.txt").symlink_to(home.path / "secret.txt")
    script = Script(
        [
            call("write_file", path="../escaped.md", content="x"),
            call("write_file", path="../new/escaped.md", content="x"),
            call("write_file", path=str(home.path / "absolute.md"), content="x"),
            call("read_file", path="../secret.txt"),
            call("read_file", path="link.txt"),
        ],
        hand_in(),
    )
    work(hire(script))
    assert not (home.path / "escaped.md").exists()
    assert not (home.path / "absolute.md").exists()
    assert not (home.path / "new").exists()
    assert "the secret" not in script.last_text()


def test_a_task_that_cannot_be_done_counts_as_failed(store, hire):
    task = store.add_task("Impossible", "Do the impossible.", "manager")
    work(hire(Script(hand_in("No way.", outcome="not_done"))))
    assert (store.task(task.id).state, store.task(task.id).summary) == ("failed", "No way.")


def test_order_of_work(store, hire):
    for source in ("plan", "duty", "manager"):
        store.add_task(source, f"From {source}.", source)
    script = Script(hand_in(), hand_in(), hand_in())
    work(hire(script))
    order = [text_of(messages).split("From ")[1].split(".")[0] for messages in script.seen]
    assert order == ["manager", "duty", "plan"]


def test_dead_links_and_broken_tools_do_not_end_a_task(store, hire, monkeypatch):
    task = store.add_task("Edit", "Edit files.", "manager")
    steps = [[call("read_file", path=f"no-{number}.md")] for number in range(9)]
    work(hire(Script(*steps, hand_in())))
    assert store.task(task.id).state == "done"


# Checking the result


def test_reviews_a_finished_task_once(store, hire):
    task = store.add_task("Note", "Write a note.", "manager")
    script = Script(hand_in("First version."), hand_in("Better version."))
    work(hire(script, review=True))
    assert "as a demanding colleague would" in script.last_text()
    assert store.task(task.id).summary == "Better version."


def test_does_not_review_what_failed(store, hire):
    store.add_task("Note", "Write a note.", "manager")
    work(hire(Script(hand_in(outcome="not_done")), review=True))


def test_keeps_the_first_result_when_the_review_runs_out_of_steps(store, hire):
    task = store.add_task("Note", "Write a note.", "manager")
    look = [call("list_directory", path=".")]
    limits = {"own_tasks_per_day": 0, "steps_per_task": 2}
    script = Script(hand_in("First version."), *[look] * 10, [TextPart("Hm.")])
    work(hire(script, review=True, limits=limits))
    assert (store.task(task.id).state, store.task(task.id).summary) == ("done", "First version.")


def test_keeps_the_first_result_when_the_review_breaks_down(store, hire):
    task = store.add_task("Note", "Write a note.", "manager")
    work(hire(Script(hand_in("First version."), RuntimeError("odd answer")), review=True))
    assert (store.task(task.id).state, store.task(task.id).summary) == ("done", "First version.")


def test_an_outage_during_the_review_only_delays_it(store, hire, clock):
    task = store.add_task("Note", "Write a note.", "manager")
    script = Script(hand_in("First version."), ModelConnectionError("m", "down"), hand_in("Better version."))
    worker = hire(script, review=True)
    work(worker)
    assert store.task(task.id).state == "todo"
    clock.forward(minutes=1)
    work(worker)
    assert store.task(task.id).summary == "Better version."


# Limits


def test_wraps_up_at_the_step_limit(store, hire):
    task = store.add_task("Endless", "Never stop.", "manager")
    looks = [[call("read_file", path=f"{number}.md")] for number in range(2)]
    script = Script(*looks, hand_in("Ran out of steps.", outcome="not_done"))
    work(hire(script, limits={"own_tasks_per_day": 0, "steps_per_task": 3}))
    assert "only this one last response" in script.last_text()
    assert store.task(task.id).summary == "Ran out of steps."


def test_rests_when_the_budget_is_used_up_and_goes_on_the_next_day(store, hire, clock):
    task = store.add_task("Note", "Write a note.", "manager")

    def expensive(*_):
        store.add_spend(None, Spend(1, 1000, 5.0))
        return [call("list_directory", path=".")]

    script = Script(expensive, hand_in())
    worker = hire(script)
    work(worker)
    assert store.task(task.id).state == "todo"
    assert len(script.seen) == 1
    work(worker)
    assert [title for title, _ in worker.notifier.messages] == ["CTB Worker: Today's budget is used up"]

    clock.now = clock.now.replace(hour=23, minute=59)
    work(worker)
    assert len(script.seen) == 1
    clock.forward(minutes=1)
    work(worker)
    assert store.task(task.id).state == "done"
    assert len(script.seen) == 2, "The task should go on from where it was"
    assert script.returned("list_directory"), "The first step should not be lost"


def test_token_budget(store, hire):
    store.add_task("Note", "Write a note.", "manager")
    store.add_spend(None, Spend(1, 1000, 0.0))
    script = Script()
    work(hire(script, limits={"tokens_per_day": 1000}))
    assert script.seen == []


# Questions


def test_asks_and_goes_on_after_a_restart(store, hire):
    asks = store.add_task("Launch post", "Draft the launch post.", "manager")
    other = store.add_task("Other", "Do something else.", "manager")
    worker = hire(Script([call("ask_manager", question="Which date?")], hand_in("Other done.")))
    work(worker)
    assert store.task(asks.id).state == "waiting"
    assert store.task(other.id).state == "done", "It should do other tasks while it waits"
    title, body = worker.notifier.messages[0]
    assert title == "CTB Worker needs you"
    assert "Which date?" in body
    assert 'ctb-worker answer 1 "…"' in body

    store.decide(1, approved=True, reply="May 1.")
    script = Script(hand_in("Drafted for May 1."))
    work(hire(script))
    assert script.returned("ask_manager") == ["Your manager says: May 1."]
    assert store.task(asks.id).summary == "Drafted for May 1."


def test_waits_for_all_answers(store, hire):
    task = store.add_task("Two questions", "Ask twice.", "manager")
    work(hire(Script([call("ask_manager", question="One?"), call("ask_manager", question="Two?")])))
    assert store.decide(1, approved=True, reply="1") is False
    assert store.task(task.id).state == "waiting"
    assert store.decide(2, approved=True, reply="2") is True
    script = Script(hand_in())
    work(hire(script))
    assert script.returned("ask_manager") == ["Your manager says: 1", "Your manager says: 2"]


# Talking about a finished task


def test_goes_on_with_a_finished_task(store, hire):
    task = store.add_task("Note", "Write a note about tea.", "manager")
    work(hire(Script(hand_in("Long note."))))
    store.reopen(task.id, "Make it shorter.")
    script = Script([call("list_directory", path=".")], hand_in("Short note."))
    work(hire(script, limits={"own_tasks_per_day": 0, "steps_per_task": 2}))
    assert "Write a note about tea." in script.last_text(), "It should remember the task"
    assert "Your manager says:\nMake it shorter." in script.last_text()
    assert (store.task(task.id).state, store.task(task.id).summary) == ("done", "Short note.")


def test_a_cancelled_task_begins_anew(store, hire):
    task = store.add_task("Note", "Write a note.", "manager")
    work(hire(Script([call("ask_manager", question="Which?")])))
    store.cancel(task.id)
    store.reopen(task.id, "Choose yourself.")
    script = Script(hand_in())
    work(hire(script))
    assert "Your manager added:\nChoose yourself." in script.last_text()
    assert store.task(task.id).state == "done"


def test_cancelling_stops_a_running_task(store, hire):
    task = store.add_task("Note", "Write a note.", "manager")

    def cancelled(*_):
        store.cancel(task.id)
        return [call("list_directory", path=".")]

    work(hire(Script(cancelled)))
    assert store.task(task.id).state == "cancelled"


# Crashes and trouble with the model


class PowerCut(BaseException):
    """Ends the process without giving the worker a chance to clean up."""


def test_goes_on_from_the_last_step_after_a_crash(home, store, hire, monkeypatch):
    task = store.add_task("Note", "Write a note.", "manager")
    worker = hire(Script([call("write_file", path="a.md", content="A")], ConnectionResetError("cut")))
    monkeypatch.setattr(worker, "_break_off", lambda *_: (_ for _ in ()).throw(PowerCut))
    with pytest.raises(PowerCut):
        work(worker)
    assert store.task(task.id).state == "working"

    script = Script(hand_in("Finished later.", ["a.md"]))
    work(hire(script))
    assert len(script.returned("write_file")) == 1
    assert store.task(task.id).summary == "Finished later."


def test_gives_up_on_a_task_that_keeps_killing_the_worker(store, hire):
    task = store.add_task("Poison", "Crash.", "manager")
    for _ in range(3):
        store.start(task.id)
        store.recover()
    assert store.task(task.id).state == "failed"
    assert "stopped 3 times" in store.task(task.id).summary


def test_ctrl_c_keeps_the_task(store, hire):
    task = store.add_task("Note", "Write a note.", "manager")

    async def stop_during_the_second_step():
        def interrupt(*_):
            running.cancel()
            return hand_in()

        worker = hire(Script([call("list_directory", path=".")], interrupt))
        running = asyncio.create_task(worker.run(once=True))
        await running

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(stop_during_the_second_step())
    assert store.task(task.id).state == "todo"
    script = Script(hand_in())
    work(hire(script))
    assert script.returned("list_directory")


@pytest.mark.parametrize("error", [ModelConnectionError("m", "down"), ModelRateLimitError("m", "slow down")])
def test_waits_out_an_outage(store, hire, clock, error):
    task = store.add_task("Note", "Write a note.", "manager")
    script = Script([call("list_directory", path=".")], error, error, hand_in())
    worker = hire(script)
    work(worker)
    assert store.task(task.id).state == "todo"
    assert len(script.seen) == 2
    work(worker)
    assert len(script.seen) == 2, "It should rest first"
    clock.forward(minutes=1)
    work(worker)
    assert len(script.seen) == 3
    clock.forward(minutes=1)
    work(worker)
    assert len(script.seen) == 3, "It should rest longer after the second time"
    clock.forward(minutes=1)
    work(worker)
    assert store.task(task.id).state == "done"
    assert script.returned("list_directory")


def test_another_model_takes_over_while_the_first_one_fails(store, hire):
    task = store.add_task("Note", "Write a note.", "manager")
    worker = hire(Script(ModelConnectionError("first", "down")))
    second = Script(hand_in("Written by the second."))
    worker.models.append(second.model)
    work(worker)
    assert store.task(task.id).summary == "Written by the second."


def test_a_task_that_the_model_always_breaks_off_does_not_block_the_others(store, hire, clock):
    bad = store.add_task("Bad", "Always breaks.", "manager")
    good = store.add_task("Good", "Works.", "manager")

    def answer(messages, _):
        return ModelConnectionError("m", "timeout") if "Always breaks." in text_of(messages) else hand_in()

    worker = hire(Script(*[answer] * (MAX_STALLS + 1)))
    work(worker)
    clock.forward(minutes=1)
    work(worker)
    assert store.task(good.id).state == "done"
    for _ in range(MAX_STALLS):
        clock.forward(minutes=30)
        work(worker)
    assert store.task(bad.id).state == "failed"


def test_stops_when_the_key_is_refused(store, hire):
    task = store.add_task("Note", "Write a note.", "manager")
    worker = hire(Script(ModelAuthenticationError("m", "invalid x-api-key")))
    with pytest.raises(WorkerStopped, match="invalid x-api-key"):
        work(worker)
    assert store.task(task.id).state == "todo"
    assert worker.notifier.messages[0][0] == "CTB Worker: I can't work"


def test_waits_an_hour_without_credit(store, hire, clock):
    task = store.add_task("Note", "Write a note.", "manager")
    worker = hire(Script(ModelQuotaExceededError("m", "no credit"), hand_in()))
    work(worker)
    clock.forward(minutes=59)
    work(worker)
    assert store.task(task.id).state == "todo"
    clock.forward(minutes=1)
    work(worker)
    assert store.task(task.id).state == "done"
    assert len(worker.notifier.messages) == 2, "One notice about the credit, one about the task"


def test_starts_a_broken_task_over_once(store, hire):
    task = store.add_task("Note", "Write a note.", "manager")
    script = Script([call("list_directory", path=".")], RuntimeError("odd answer"), hand_in())
    work(hire(script))
    assert "It broke off with RuntimeError: odd answer" in script.last_text()
    assert not script.returned("list_directory"), "It should begin with a new conversation"
    assert store.task(task.id).state == "done"


def test_fails_a_task_that_breaks_twice_and_goes_on(store, hire):
    bad = store.add_task("Bad", "Break.", "manager")
    good = store.add_task("Good", "Work.", "manager")
    work(hire(Script(RuntimeError("one"), RuntimeError("two"), hand_in())))
    assert store.task(bad.id).state == "failed"
    assert "RuntimeError: two" in store.task(bad.id).summary
    assert store.task(good.id).state == "done"


# Planning


def test_plans_its_own_tasks_when_it_has_nothing_to_do(store, hire):
    script = Script(plan("Improve the README"), hand_in("Improved."))
    work(hire(script, limits={"own_tasks_per_day": 5}))
    [task] = store.tasks(["done"])
    assert (task.title, task.source, task.origin) == ("Improve the README", "plan", "Help users")
    assert "for this goal: Help users" in script.last_text()


def test_plans_at_most_what_it_may(store, hire, clock):
    script = Script(plan("A", "B", "C", "D"), *[hand_in()] * 3, plan("E", "F"), hand_in())
    worker = hire(script, limits={"own_tasks_per_day": 4, "plan_every_hours": 1})
    work(worker)
    assert [task.title for task in store.tasks(["done"])] == ["A", "B", "C"]
    work(worker)
    assert len(script.seen) == 4, "It should not plan again right away"
    clock.forward(hours=1)
    work(worker)
    assert [task.title for task in store.tasks(["done"])] == ["A", "B", "C", "E"]
    clock.forward(hours=2)
    work(worker)
    assert script.steps == []


def test_does_not_plan_what_it_knows_already(store, hire, clock):
    script = Script(plan("Improve the README"), hand_in("Improved it."), plan("improve the readme"))
    worker = hire(script, limits={"own_tasks_per_day": 5, "plan_every_hours": 1})
    work(worker)
    clock.forward(hours=1)
    work(worker)
    assert "Improve the README: Improved it." in script.last_text()
    assert len(store.tasks(["todo", "done"])) == 1


def test_an_outage_during_planning_is_no_reason_to_skip_it(store, hire, clock):
    script = Script(ModelConnectionError("m", "down"), plan())
    worker = hire(script, limits={"own_tasks_per_day": 5})
    work(worker)
    clock.forward(minutes=1)
    work(worker)
    assert script.steps == []


# Duties


DUTY = {"name": "news", "cron": "0 9 * * *", "task": "Read the news."}


def test_a_new_duty_starts_with_its_next_time(store, hire, clock):
    worker = hire(Script(hand_in()), duties=[DUTY])
    work(worker)
    assert store.tasks(["done"]) == []
    clock.now = clock.now.replace(day=5, hour=9, minute=1)
    work(worker)
    work(worker)
    [task] = store.tasks(["done"])
    assert (task.title, task.source, task.brief) == ("news (2026-03-05)", "duty", "Read the news.")


def test_catches_up_on_a_duty_once(store, hire, clock):
    work(hire(Script(), duties=[DUTY]))
    clock.forward(days=10)
    work(hire(Script(hand_in()), duties=[DUTY]))
    assert len(store.tasks(["done"])) == 1


def test_does_not_add_a_duty_that_is_still_open(store, hire, clock):
    worker = hire(Script([call("ask_manager", question="Which news?")]), duties=[DUTY])
    work(worker)
    clock.forward(days=1)
    work(worker)
    clock.forward(days=1)
    work(worker)
    assert len(store.tasks(["waiting", "todo"])) == 1


# The daily report


def test_sends_a_daily_report(store, hire, clock):
    store.add_task("Note", "Write a note.", "plan")
    worker = hire(Script(hand_in("Wrote about tea.")), report_at="18:00")
    work(worker)
    assert worker.notifier.messages == []
    clock.now = clock.now.replace(hour=18, minute=5)
    work(worker)
    work(worker)
    [(title, body)] = worker.notifier.messages
    assert title == "CTB Worker: daily report"
    assert "Finished:\n- 1. Note" in body
    assert "Wrote about tea." in body
    clock.forward(days=1)
    work(worker)
    assert len(worker.notifier.messages) == 1, "There was nothing to report on the second day"


def test_an_idle_worker_looks_for_new_work(store, hire):
    worker = hire(Script(hand_in()))

    async def sleep(_):
        if store.tasks(["done"]):
            raise WorkerStopped
        store.add_task("Late", "A late task.", "manager")

    worker.sleep = sleep
    with pytest.raises(WorkerStopped):
        asyncio.run(worker.run())
    assert len(store.tasks(["done"])) == 1


def test_forgets_old_conversations(home, store, hire, clock):
    task = store.add_task("Note", "Write a note.", "manager")
    work(hire(Script(hand_in("Kept."))))
    assert store.task(task.id).conversation
    clock.now += timedelta(days=31)
    store.recover()
    assert store.task(task.id).conversation is None
    assert Store(home.data / "worker.db").task(task.id).summary == "Kept."


def test_remembers_from_one_task_to_the_next(store, hire):
    store.add_task("First", "Learn something.", "manager")
    store.add_task("Second", "Use it.", "manager")
    script = Script([call("write_memory", content="- The manager likes short texts.")], hand_in(), hand_in())
    work(hire(script))
    assert "Use it." in script.last_text()
    assert "The manager likes short texts." in script.last_text()
