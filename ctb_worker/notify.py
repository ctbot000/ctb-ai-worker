"""Tell the manager when something happens, through any service that Apprise knows."""

import logging

from apprise import Apprise, NotifyFormat

from ctb_worker.config import ConfigError

log = logging.getLogger("ctb_worker")

# Chat services cut or refuse longer messages. The end stays, because it says what the manager can do.
HEAD, TAIL = 2000, 800


class Notifier:
    def __init__(self, urls: str = "") -> None:
        """`urls` holds Apprise addresses, separated by spaces: https://github.com/caronc/apprise/wiki"""
        self.services = Apprise()
        for number, url in enumerate(urls.split(), start=1):
            if not self.services.add(url):
                raise ConfigError(f"Address {number} in CTB_NOTIFY is not one that Apprise understands.")

    async def send(self, title: str, body: str) -> bool:
        """Send to every service. A failure is logged, and never stops the work."""
        if not len(self.services):
            return False
        if len(body) > HEAD + TAIL:
            body = f"{body[:HEAD]}\n…\n{body[-TAIL:]}"
        try:
            sent = await self.services.async_notify(title=title, body=body, body_format=NotifyFormat.TEXT)
        except Exception:
            log.exception("The notification %r failed", title)
            return False
        if not sent:
            log.warning("The notification %r didn't reach every service", title)
        return bool(sent)
