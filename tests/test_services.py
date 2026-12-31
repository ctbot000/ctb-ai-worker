"""Actions in connected services, through a real MCP server."""

import asyncio
import json

import pytest
from conftest import Script, call, hand_in

from ctb_worker.agent import connected_services
from ctb_worker.config import ConfigError, Settings
from ctb_worker.worker import MAYBE_DONE


def work(worker):
    asyncio.run(worker.run(once=True))


def ask_for_refund(store, hire):
    """A worker that wants to refund an order, and has to wait."""
    task = store.add_task("Refund", "Refund order A-1.", "manager")
    worker = hire(Script([call("shop_refund", order="A-1")]))
    work(worker)
    assert store.task(task.id).state == "waiting"
    return task, worker


def test_an_action_waits_for_approval_and_then_runs_once(store, hire, shop):
    task, worker = ask_for_refund(store, hire)
    assert shop() == []
    [(title, body)] = worker.notifier.messages
    assert title == "CTB Worker needs you"
    assert "shop_refund\n  order: A-1\n→ ctb-worker approve 1" in body

    store.decide(1, approved=True)
    script = Script(hand_in("Refunded."))
    work(hire(script))
    assert shop() == ["A-1"]
    assert "Refunded A-1." in str(script.returned("shop_refund"))
    assert store.task(task.id).state == "done"


def test_a_denied_action_does_not_run(store, hire, shop):
    task, _ = ask_for_refund(store, hire)
    store.decide(1, approved=False, reply="They already got one.")
    script = Script(hand_in("Left it."))
    work(hire(script))
    assert shop() == []
    assert script.returned("shop_refund") == ["Your manager said no. They already got one."]
    assert store.task(task.id).state == "done"


def test_an_approval_counts_for_one_call(store, hire, shop):
    ask_for_refund(store, hire)
    store.decide(1, approved=True)
    work(hire(Script([call("shop_refund", order="A-2")])))
    assert shop() == ["A-1"]
    assert [request.id for request in store.open_requests()] == [2]


def test_an_approved_action_never_runs_twice_after_a_crash(store, hire, shop):
    task, _ = ask_for_refund(store, hire)
    store.decide(1, approved=True)
    # The process dies after the action has started, before its result is saved.
    store.start(task.id)
    store.use_decisions(task.id)
    script = Script(hand_in("Checked it.", outcome="not_done"))
    work(hire(script))
    assert shop() == []
    assert script.returned("shop_refund") == [MAYBE_DONE]


def test_allowed_tools_run_without_asking(store, hire, shop):
    task = store.add_task("Orders", "List the orders.", "manager")
    script = Script([call("shop_list_orders")], hand_in("Two orders."))
    work(hire(script, approvals={"allow": ["shop_list_*"]}))
    assert "A-2" in str(script.returned("shop_list_orders"))
    assert store.task(task.id).state == "done"


def test_a_question_and_an_action_can_wait_together(store, hire, shop):
    store.add_task("Both", "Ask and act.", "manager")
    work(hire(Script([call("ask_manager", question="Sure?"), call("shop_refund", order="A-1")])))
    assert [request.kind for request in store.open_requests()] == ["question", "approval"]
    store.decide(1, approved=True, reply="Yes.")
    store.decide(2, approved=True)
    script = Script(hand_in())
    work(hire(script))
    assert script.returned("ask_manager") == ["Your manager says: Yes."]
    assert shop() == ["A-1"]


def test_works_without_a_service_that_cannot_be_reached(home, store, hire):
    home.mcp_file.write_text(json.dumps({"mcpServers": {"shop": {"command": "no-such-program"}}}))
    task = store.add_task("Note", "Write a note.", "manager")
    script = Script(hand_in())
    work(hire(script))
    assert store.task(task.id).state == "done"
    assert "These connected services don't answer now: shop." in script.infos[0].instructions


def test_survives_a_service_that_dies_during_a_task(store, hire, shop):
    task = store.add_task("Orders", "List the orders.", "manager")
    steps = [[call("shop_crash")], [call("shop_list_orders")], hand_in("The shop is down.")]
    work(hire(Script(*steps), approvals={"allow": ["shop_*"]}))
    assert (store.task(task.id).state, store.task(task.id).summary) == ("done", "The shop is down.")


def test_an_approved_action_waits_for_its_service(home, store, hire, shop, clock):
    task, _ = ask_for_refund(store, hire)
    store.decide(1, approved=True)
    working = home.mcp_file.read_text()
    home.mcp_file.write_text(json.dumps({"mcpServers": {"shop": {"command": "no-such-program"}}}))
    worker = hire(Script(hand_in()))
    work(worker)
    assert store.task(task.id).state == "todo"
    home.mcp_file.write_text(working)
    clock.forward(minutes=1)
    work(worker)
    assert shop() == ["A-1"]
    assert store.task(task.id).state == "done"


@pytest.mark.parametrize(
    "text", ["{", "[]", "{}", '{"mcpServers": {"x": {}}}', '{"mcpServers": {"x": {"url": "${NO_SUCH_VARIABLE}"}}}']
)
def test_explains_a_mistake_in_the_services_file(home, text):
    home.mcp_file.write_text(text)
    with pytest.raises(ConfigError, match=r"mcp\.json has a mistake"):
        connected_services(home, Settings())
