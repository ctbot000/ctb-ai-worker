import asyncio
import json
import sys

import pytest
from conftest import Inbox, Script, call
from pydantic_ai.exceptions import ModelConnectionError
from pydantic_ai.messages import TextPart

from ctb_worker.check import check
from ctb_worker.config import Settings


@pytest.fixture
def run(home, capfd):
    """Run the checks, and return whether they passed and what they printed."""

    def start(*steps, notify=False, **settings):
        script = Script(*steps)
        settings = Settings(**({"web": {"search": "off"}, "limits": {"tokens_per_day": 1000}} | settings))
        passed = asyncio.run(check(home, settings, [script.model], Inbox(), notify=notify))
        return passed, capfd.readouterr().out

    return start


GOOD = ([call("add", a=1734, b=2589)], [call("final_result", number=4323)])


def test_passes_when_everything_works(run, shop):
    passed, output = run(*GOOD, approvals={"allow": ["shop_list_*"]})
    assert passed, output
    assert "answers and uses tools" in output
    assert "service shop: 3 tools, 2 of them wait for approval" in output


@pytest.mark.parametrize(
    "steps",
    [
        ([call("final_result", number=4323)],),  # The right number, but guessed.
        ([call("add", a=1734, b=2589)], [call("final_result", number=5)]),
    ],
)
def test_refuses_a_model_that_does_not_use_tools(run, steps):
    passed, output = run(*steps)
    assert not passed
    assert "doesn't use tools reliably" in output


@pytest.mark.parametrize("step", [ModelConnectionError("m", "Nobody is there"), [TextPart("4323")]])
def test_explains_why_a_model_does_not_work(run, step):
    passed, output = run(*[step] * 3)
    assert not passed
    assert "FAIL  model" in output
    assert "Traceback" not in output


def test_warns_of_a_small_context_window(run):
    passed, output = run(*GOOD, model={"context_window": 4096})
    assert not passed
    assert "only 4,096 tokens" in output


def test_names_a_service_that_cannot_be_reached(home, run):
    server = {"command": sys.executable, "args": ["-c", "raise SystemExit(1)"]}
    home.mcp_file.write_text(json.dumps({"mcpServers": {"shop": server}}))
    passed, output = run(*GOOD)
    assert not passed
    assert "FAIL  service shop" in output
