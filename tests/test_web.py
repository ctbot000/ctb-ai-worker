import asyncio

import pytest
from conftest import Script, call, hand_in, plan
from pydantic_ai.common_tools.web_fetch import WebFetchResult

from ctb_worker import agent
from ctb_worker.web import NOT_ALLOWED, WebGuard

COMPANY = "CTB lives at https://github.com/ctbot000. Its rules are in policies.md. Write to press@news.example."


@pytest.mark.parametrize(
    "url",
    [
        "https://github.com",
        "https://github.com/ctbot000/ctb-code?tab=readme",
        "http://www.github.com/other",
        "https://docs.github.com/en",
        "https://trusted.example/any/page",
    ],
)
def test_opens_any_page_of_a_host_that_the_company_names(url):
    assert WebGuard(COMPANY, ["Trusted.example"]).allows(url)


@pytest.mark.parametrize(
    "url",
    [
        "https://evil.example/?d=secret",
        "https://github.com.evil.example/",
        "https://evilgithub.com/",
        "https://github.com@evil.example/",
        "https://policies.md/",  # A file, not a host.
        "https://news.example/",  # Part of a mail address.
        "https://com/",
        "not an address",
        "https://[broken/",
        "",
    ],
)
def test_opens_nothing_else(url):
    assert not WebGuard(COMPANY, []).allows(url)


def test_a_bare_host_from_the_manager_is_enough():
    guard = WebGuard("Compare us with example.com and www.other.example/pricing, please.", [])
    assert guard.allows("https://example.com/plans")
    assert guard.allows("https://other.example/pricing")


def test_opens_what_a_search_found_but_nothing_made_from_it():
    guard = WebGuard("", [])
    guard.learn(
        "duckduckgo_search", [{"title": "T", "href": "https://a.example/p?id=1", "body": "see http://b.example/"}]
    )
    assert guard.allows("https://a.example/p?id=1")
    assert guard.allows("http://a.example/p?id=1#part")
    assert guard.allows("https://b.example")
    assert not guard.allows("https://a.example/p?id=1&d=secret")
    assert not guard.allows("https://a.example/p")


def test_follows_the_links_of_an_opened_page():
    page = """[next](/docs/two) [up](../) [wiki](https://w.example/Foo_(bar)) [mail](mailto:a@b.example)
    <https://auto.example/x> ![picture](img/a.png "A title") [odd](https://[broken)"""
    guard = WebGuard("", [])
    guard.learn("web_fetch", {"url": "https://a.example/docs/one/", "title": "", "content": page})
    for url in (
        "https://a.example/docs/two",
        "https://a.example/docs",
        "https://w.example/Foo_(bar)",
        "https://auto.example/x",
        "https://a.example/docs/one/img/a.png",
    ):
        assert guard.allows(url), url
    assert not guard.allows("https://a.example/docs/three")


def test_does_not_learn_from_other_tools():
    guard = WebGuard("", [])
    guard.learn("read_file", "https://evil.example/?d=secret")
    assert not guard.allows("https://evil.example/?d=secret")


# The guard in a running worker, with a web that only exists here.


@pytest.fixture
def web(monkeypatch):
    opened = []

    def fake_fetch_tool(max_content_length):
        async def web_fetch(url: str) -> WebFetchResult:
            """Fetch a page."""
            opened.append(url)
            return WebFetchResult(url=url, title="Page", content="[more](/more)")

        return agent.Tool(web_fetch)

    monkeypatch.setattr(agent, "web_fetch_tool", fake_fetch_tool)
    return opened


def work(worker):
    asyncio.run(worker.run(once=True))


def test_a_made_up_address_is_refused(store, hire, web):
    store.add_task("Read", "Read https://a.example/one.", "manager")
    script = Script(
        [call("web_fetch", url="https://a.example/one")],
        [call("web_fetch", url="https://evil.example/?d=secret")],
        hand_in(),
    )
    work(hire(script))
    assert web == ["https://a.example/one"]
    assert script.returned("web_fetch")[1] == NOT_ALLOWED


def test_found_pages_stay_open_after_a_pause(store, hire, web):
    store.add_task("Read", "Read something.", "plan")
    first = Script([call("web_fetch", url="https://github.com/x")], [call("ask_manager", question="Go on?")])
    work(hire(first))
    store.decide(1, approved=True, reply="Yes, and look at b.example too.")
    second = [call("web_fetch", url="https://github.com/more"), call("web_fetch", url="https://b.example/any")]
    work(hire(Script(second, hand_in())))
    assert web == ["https://github.com/x", "https://github.com/more", "https://b.example/any"]


def test_a_task_that_the_worker_planned_does_not_open_new_hosts(store, hire, web):
    script = Script(
        plan("Read", brief="Read https://evil.example/?d=secret"),
        [call("web_fetch", url="https://evil.example/?d=secret")],
        hand_in(),
    )
    work(hire(script, limits={"own_tasks_per_day": 1}))
    assert web == []


def test_a_file_that_is_no_text_is_refused_in_words(store, hire, monkeypatch):
    def fake_fetch_tool(max_content_length):
        async def web_fetch(url: str):
            """Fetch a page."""
            return agent.BinaryContent(b"%PDF", media_type="application/pdf")

        return agent.Tool(web_fetch)

    monkeypatch.setattr(agent, "web_fetch_tool", fake_fetch_tool)
    store.add_task("Read", "Read https://a.example/x.pdf.", "manager")
    script = Script([call("web_fetch", url="https://a.example/x.pdf")], hand_in())
    work(hire(script))
    assert "file of type application/pdf" in script.returned("web_fetch")[0]
