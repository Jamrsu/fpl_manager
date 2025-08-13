"""
Thin FPL API client with retries, timeouts, and logging.
"""

from __future__ import annotations
import os
import time
import random
import logging
from typing import Optional

import requests

log = logging.getLogger(__name__)
if not log.handlers:
    logging.basicConfig(level=os.getenv("FPL_LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s: %(message)s")

DEFAULT_BASE = "https://fantasy.premierleague.com/api/"

class FPLClient:
    def __init__(
        self,
        base_url: str = DEFAULT_BASE,
        user_agent: Optional[str] = None,
        timeout: float = 20.0,
        max_retries: int = 3,
        backoff: float = 0.6,  # seconds (exponential backoff)
    ) -> None:
        self.base = base_url.rstrip("/") + "/"
        self.s = requests.Session()
        ua = user_agent or os.getenv(
            "FPL_USER_AGENT",
            "fpl-manager/0.1 (+local dev; contact: you@example.com)",
        )
        self.s.headers.update({"User-Agent": ua, "Accept": "application/json"})
        self.timeout = timeout
        self.max_retries = max_retries
        self.backoff = backoff

    def _get(self, path: str):
        url = self.base + path.lstrip("/")
        for attempt in range(1, self.max_retries + 1):
            try:
                log.info("GET %s (attempt %d)", url, attempt)
                resp = self.s.get(url, timeout=self.timeout)
                resp.raise_for_status()
                return resp.json()
            except requests.RequestException as e:
                log.warning("Request failed: %s", e)
                if attempt == self.max_retries:
                    log.error("Exhausted retries for %s", url)
                    raise
                sleep = self.backoff * (2 ** (attempt - 1)) + random.random() * 0.2
                time.sleep(sleep)

    # Convenience endpoints
    def bootstrap(self):
        return self._get("bootstrap-static/")

    def fixtures(self, event: Optional[int] = None):
        path = "fixtures/"
        if event is not None:
            path += f"?event={event}"
        return self._get(path)

    def element_summary(self, element_id: int):
        return self._get(f"element-summary/{element_id}/")

    def event_status(self):
        return self._get("event-status/")

    def event_live(self, event: int):
        return self._get(f"event/{event}/live/")
