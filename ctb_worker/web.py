"""Which web addresses the worker may open."""

import json
import re
from typing import Any
from urllib.parse import urldefrag, urljoin, urlsplit

from pydantic_ai.messages import ModelMessage, ModelRequest, ToolReturnPart

SEARCH_TOOLS = ("duckduckgo_search", "tavily_search")
FETCH_TOOL = "web_fetch"

LINK = re.compile(r"\]\(\s*<?((?:[^\s()<>]|\([^\s()<>]*\))+)")
ADDRESS = re.compile(r"https?://(?:[^\s()<>\"'\\\]]|\([^\s()<>\"'\\\]]*\))+")
# "company.md" in a text is a file, although .md is a country too.
FILE_ENDINGS = (".md", ".py", ".rs", ".sh", ".zip")

NOT_ALLOWED = (
    "This address isn't open to you. It has to come word for word from a search result, from a page you opened, "
    "or from your manager. Search for the page and open it from the results."
)


def _key(url: str, page: str = "") -> tuple[str, str, str] | None:
    """What makes two addresses the same page, with http or https. None if `url` is no address.

    A relative link is one on `page`.
    """
    try:
        parts = urlsplit(urldefrag(urljoin(page, url)).url)
    except ValueError:
        return None
    return parts.netloc.lower().removesuffix(":443").removesuffix(":80"), parts.path.rstrip("/"), parts.query


class WebGuard:
    """Keeps private text from leaving inside a web address.

    A page can try to make the worker open https://evil.example/?d=<something private>.
    So it only opens what it was given or has found: any page of a host that its manager,
    the settings or the company files name, and otherwise only addresses that were in a
    search result or on an opened page.
    """

    def __init__(self, trusted_text: str, trusted_hosts: list[str]) -> None:
        self.trusted_text = trusted_text.lower()
        self.trusted_hosts = {host.lower() for host in trusted_hosts}
        self.found: set[tuple[str, str, str] | None] = set()

    def allows(self, url: str) -> bool:
        key = _key(url)
        return key is not None and (self._trusts(urlsplit(url).hostname or "") or key in self.found)

    def _trusts(self, host: str) -> bool:
        """Whether the host, or a domain it belongs to, is one that the company names."""
        names = host.removeprefix("www.").split(".")
        domains = [".".join(names[start:]) for start in range(len(names) - 1)]
        return any(domain in self.trusted_hosts or self._named(domain) for domain in domains)

    def _named(self, domain: str) -> bool:
        before = "//(?:www\\.)?" if domain.endswith(FILE_ENDINGS) else r"(?<![\w.@-])(?:www\.)?"
        return re.search(rf"{before}{re.escape(domain)}(?![\w-]|\.\w)", self.trusted_text) is not None

    def learn(self, tool: str, result: Any) -> None:
        """Remember the addresses in what a web tool returned."""
        if tool in SEARCH_TOOLS:
            text = json.dumps(result, ensure_ascii=False, default=str)
            found = {_key(address) for address in ADDRESS.findall(text)}
        elif tool == FETCH_TOOL and isinstance(result, dict):
            text, page = str(result.get("content", "")), str(result.get("url", ""))
            found = {_key(address, page) for address in [*ADDRESS.findall(text), *LINK.findall(text)]}
        else:
            return
        self.found |= found - {None}

    def learn_again(self, messages: list[ModelMessage]) -> None:
        """Recall what the earlier steps of a conversation found."""
        for message in messages:
            if isinstance(message, ModelRequest):
                for part in message.parts:
                    if isinstance(part, ToolReturnPart):
                        self.learn(part.tool_name, part.content)
