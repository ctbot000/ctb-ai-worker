"""Settings, company files, models and notifications."""

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import ClassVar

import pytest

from ctb_worker import llm
from ctb_worker.company import read_company
from ctb_worker.config import LLM, ConfigError, Home, Limits, Settings
from ctb_worker.notify import Notifier
from ctb_worker.text import call_text, plain, short

ROOT = Home(Path(__file__).parent.parent)


@pytest.fixture(autouse=True)
def no_keys(monkeypatch):
    for name in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "CTB_WORKER_MODEL", "OLLAMA_BASE_URL"):
        monkeypatch.delenv(name, raising=False)


# worker.toml


def test_the_settings_in_the_repository_are_valid_and_show_the_defaults():
    settings = ROOT.settings()
    assert settings.duties
    assert settings.model_copy(update={"duties": [], "role": Settings().role}) == Settings()


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("nmae = 'x'", "nmae: Extra inputs are not permitted"),
        ("[limits]\nusd_per_day = 0", "limits.usd_per_day: Input should be greater than 0"),
        ("timezone = 'Mars/Base'", "is not a time zone"),
        ("name = ", "can't be read"),
        ("[[duties]]\nname = 'a'\ncron = 'daily'\ntask = 'x'", "is not a cron schedule"),
        ("[[duties]]\nname = 'a'\ncron = '* * * * * *'\ntask = 'x'", "is not a cron schedule"),
        ("[[duties]]\nname = 'a'\ncron = '0 9 * * *'\ntask = 'x'\n" * 2, "more than one duty is named a"),
    ],
)
def test_explains_a_mistake_in_the_settings(home, text, message):
    home.settings_file.write_text(text)
    with pytest.raises(ConfigError, match=message):
        home.settings()


def test_needs_a_settings_file(tmp_path):
    with pytest.raises(ConfigError, match=r"There is no worker\.toml"):
        Home(tmp_path).settings()


def test_another_model_does_not_inherit_the_server_of_the_first(home, monkeypatch):
    home.settings_file.write_text("[model]\nname = 'mine'\nbase_url = 'http://x/v1'\nthinking = 'low'")
    assert home.settings("openai:gpt-5.6-sol").model == LLM(name="openai:gpt-5.6-sol", thinking="low")
    monkeypatch.setenv("CTB_WORKER_MODEL", "ollama:a")
    assert home.settings().model.name == "ollama:a"


# company/


def test_reads_public_and_private_company_files(home):
    (home.company / "private").mkdir()
    (home.company / "private" / "customers.md").write_text("Our customers")
    (home.company / "goals.md").write_text("Our goals")
    text = read_company(home)
    assert text.index("# CTB") < text.index("Our goals") < text.index("Our customers")


def test_needs_company_files(tmp_path):
    with pytest.raises(ConfigError, match="There are no company files"):
        read_company(Home(tmp_path))


# Models


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        (LLM(), "needs ANTHROPIC_API_KEY. Set it in .env"),
        (LLM(name="openai:gpt-5.6-sol"), "needs OPENAI_API_KEY"),
        (LLM(name="gpt-5"), "needs its provider in front, such as openai:gpt-5"),
        (LLM(name="nobody:x"), "Unknown model"),
        (LLM(name="m", base_url="http://x/v1", api_key_env="NOT_SET"), "names NOT_SET, which isn't set"),
        (LLM(name="ollama:a", fallbacks=["b"]), "The model 'b' needs its provider"),
    ],
)
def test_explains_why_a_model_cannot_be_used(settings, message):
    with pytest.raises(ConfigError, match=message):
        llm.connect(settings)


def test_connects_to_any_kind_of_model(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    models = llm.connect(LLM(name="mine", base_url="http://10.0.0.5:8000/v1", fallbacks=["anthropic:claude-opus-5-6"]))
    assert [llm.label(model) for model in models] == ["custom:mine", "anthropic:claude-opus-5-6"]
    assert [llm.is_local(model) for model in models] == [True, False]
    assert [llm.price_known(model) for model in models] == [False, True]


def test_refuses_a_hosted_model_whose_cost_it_cannot_limit():
    models = llm.connect(LLM(name="mine", base_url="https://llm.example.com/v1"))
    with pytest.raises(ConfigError, match=r"No price is known for custom:mine.*tokens_per_day"):
        llm.check_budget(models, Limits())
    llm.check_budget(models, Limits(tokens_per_day=1000))
    llm.check_budget(llm.connect(LLM(name="ollama:a")), Limits())


def test_asks_ollama_for_its_real_context_window(monkeypatch):
    class Ollama(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.reply({})

        def do_GET(self):
            self.reply({"models": [{"model": "a:latest", "context_length": 4096}]})

        def reply(self, body):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(body).encode())

        def log_message(self, *_):
            pass

    server = HTTPServer(("127.0.0.1", 0), Ollama)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("OLLAMA_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1")
    try:
        for name in ("ollama:a:latest", "ollama:a"):
            settings = LLM(name=name)
            assert asyncio.run(llm.context_window(llm.connect(settings), settings)) == 4096
    finally:
        server.shutdown()
        server.server_close()


def test_the_window_is_that_of_the_smallest_model(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    settings = LLM(fallbacks=["anthropic:claude-haiku-4-5"])
    assert asyncio.run(llm.context_window(llm.connect(settings), settings)) == 200_000
    settings = LLM(context_window=50_000)
    assert asyncio.run(llm.context_window(llm.connect(settings), settings)) == 50_000


# Notifications


class Received(BaseHTTPRequestHandler):
    bodies: ClassVar[list] = []

    def do_POST(self):
        self.bodies.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
        self.send_response(200)
        self.end_headers()

    def log_message(self, *_):
        pass


def test_sends_notifications_and_survives_a_dead_service():
    server = HTTPServer(("127.0.0.1", 0), Received)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        assert asyncio.run(
            Notifier(f"json://127.0.0.1:{server.server_port}").send("Title", "start" + "x" * 9999 + "end")
        )
    finally:
        server.shutdown()
        server.server_close()
    [body] = Received.bodies
    assert body["title"] == "Title"
    assert len(body["message"]) < 3000
    assert body["message"].startswith("start")
    assert body["message"].endswith("end")
    assert asyncio.run(Notifier("json://127.0.0.1:9").send("Title", "Body")) is False
    assert asyncio.run(Notifier("").send("Title", "Body")) is False


def test_explains_a_wrong_notification_address():
    with pytest.raises(ConfigError, match="Address 2 in CTB_NOTIFY"):
        Notifier("json://localhost nonsense://secret-token")


# Text for people


def test_hidden_characters_become_visible():
    assert plain("a\x1b[2Kb\u202ec\r\nd\te 👩\u200d💻") == "a\\u001b[2Kb\\u202ec\nd\te 👩\u200d💻"


def test_a_call_is_shown_completely():
    text = call_text("mail_send", json.dumps({"to": "a@b.example", "body": "Hi\x1b[8m hidden", "tags": ["x"]}))
    assert text == 'mail_send\n  to: a@b.example\n  body: Hi\\u001b[8m hidden\n  tags: ["x"]'
    assert call_text("ping", "{}") == "ping, without arguments"


def test_short_text_is_one_line():
    assert short("a\n  b") == "a b"
    assert short("x" * 80, 10) == "x" * 9 + "…"
