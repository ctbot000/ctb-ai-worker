"""Long tasks in a small context window, on a server that counts tokens as real ones do."""

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from conftest import Inbox

from ctb_worker.config import Settings
from ctb_worker.llm import connect, context_window
from ctb_worker.worker import Worker

WINDOW = 10_000
FILES = 12


class Server(BaseHTTPRequestHandler):
    """Speaks the OpenAI protocol. As a model, it does what `act` says for each file, and then hands in."""

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        prompt = (len(json.dumps(body["messages"])) + len(json.dumps(body.get("tools", [])))) // 4
        if prompt + body.get("max_completion_tokens", 0) > WINDOW:
            error = {"message": f"The maximum context length is {WINDOW} tokens", "code": "context_length_exceeded"}
            return self.reply(400, "application/json", json.dumps({"error": error}))
        self.requests.append(body)
        if "tools" not in body:
            delta, end = {"content": "SUMMARY: The first files are done."}, "stop"
        else:
            number = sum("tools" in request for request in self.requests) - 1
            done = ("hand_in", {"outcome": "done", "summary": "All files are done.", "files": []})
            name, args = self.act(number) if number < FILES else done
            call = {"index": 0, "id": f"call-{number}", "type": "function"}
            call["function"] = {"name": name, "arguments": json.dumps(args)}
            delta, end = {"tool_calls": [call]}, "tool_calls"
        answer = len(json.dumps(delta)) // 4
        chunks = [
            {"choices": [{"index": 0, "delta": {"role": "assistant", **delta}, "finish_reason": None}]},
            {"choices": [{"index": 0, "delta": {}, "finish_reason": end}]},
            {"choices": [], "usage": {"prompt_tokens": prompt, "completion_tokens": answer, "total_tokens": 0}},
        ]
        common = {"id": "1", "object": "chat.completion.chunk", "created": 1, "model": "small"}
        lines = [json.dumps(common | chunk) for chunk in chunks]
        self.reply(200, "text/event-stream", "".join(f"data: {line}\n\n" for line in [*lines, "[DONE]"]))

    def reply(self, status, kind, text):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(text.encode())))
        self.end_headers()
        self.wfile.write(text.encode())

    def log_message(self, *_):
        pass


def text(number):
    return "".join(f"Line {line} of file {number} says {line * line % 97}.\n" for line in range(150))


@pytest.mark.parametrize(
    "act",
    [
        lambda number: ("read_file", {"path": f"in/{number}.md"}),
        lambda number: ("write_file", {"path": f"out/{number}.md", "content": text(number)}),
    ],
    ids=["reading", "writing"],
)
def test_a_task_can_be_longer_than_the_context_window(home, store, clock, act):
    (home.workspace / "in").mkdir()
    for number in range(FILES):
        (home.workspace / f"in/{number}.md").write_text(text(number))
    handler = type("Handler", (Server,), {"act": staticmethod(act), "requests": []})
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    settings = Settings(
        review=False,
        report_at=None,
        model={"name": "small", "base_url": f"http://127.0.0.1:{server.server_port}/v1", "context_window": WINDOW},
        limits={"own_tasks_per_day": 0, "tokens_per_day": 10_000_000},
        web={"search": "off"},
    )
    task = store.add_task("Files", "Do all files. The password is swordfish.", "manager")
    models = connect(settings.model)

    async def work():
        window = await context_window(models, settings.model)
        await Worker(home, settings, store, models, window=window, notifier=Inbox()).run(once=True)

    try:
        asyncio.run(work())
    finally:
        server.shutdown()
        server.server_close()

    done = store.task(task.id)
    assert (done.state, done.summary, done.tries) == ("done", "All files are done.", 0)
    written = [f"out/{number}.md" for number in range(FILES)]
    assert done.files == (written if handler.act(0)[0] == "write_file" else [])
    summaries = [request for request in handler.requests if "tools" not in request]
    assert 0 < len(summaries) <= FILES // 2, "Each summary has to make room for more than one step"
    last = json.dumps(handler.requests[-1]["messages"])
    assert "swordfish" in last
    assert "The first files are done." in last
