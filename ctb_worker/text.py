"""Small helpers for text that people read."""

import json
import unicodedata

# Joiners that emoji and some scripts need.
JOINERS = "\u200c\u200d"


def plain(text: str) -> str:
    """Make hidden characters visible.

    Text from a model or a web page could otherwise use terminal codes or direction marks
    to show the manager something else than what it says.
    """

    def show(char: str) -> str:
        hidden = unicodedata.category(char) in ("Cc", "Cf") and char not in "\n\t" + JOINERS
        return f"\\u{ord(char):04x}" if hidden else char

    return "".join(map(show, text.replace("\r\n", "\n")))


def short(text: str, length: int = 70) -> str:
    """The text on one line, cut to `length`."""
    line = " ".join(plain(text).split())
    return line if len(line) <= length else line[: length - 1].rstrip() + "…"


def call_text(tool: str, detail: str) -> str:
    """A tool call as the manager sees it, with nothing left out."""
    arguments = json.loads(detail)
    if not arguments:
        return f"{tool}, without arguments"
    lines = [
        f"  {name}: {value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)}"
        for name, value in arguments.items()
    ]
    return plain("\n".join([tool, *lines]))
