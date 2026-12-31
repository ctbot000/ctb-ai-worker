"""What the worker knows about its company: the Markdown files in company/."""

from ctb_worker.config import ConfigError, Home


def read_company(home: Home) -> str:
    """All company files as one text. Files in company/private/ stay out of Git."""
    files = [*sorted(home.company.glob("*.md")), *sorted((home.company / "private").glob("*.md"))]
    texts = [text for file in files if (text := file.read_text("utf-8").strip())]
    if not texts:
        raise ConfigError(f"There are no company files in {home.company}. The worker needs to know who it works for.")
    return "\n\n".join(texts)
