"""Asynchronous webhook alert dispatcher for video analytics events."""

from __future__ import annotations

import contextlib
import logging
import queue
import threading
import time
from typing import TYPE_CHECKING, Any

import httpx

if TYPE_CHECKING:
    from visionflow.analytics.events import AnalyticsEvent
    from visionflow.config import WebhookConfig

logger = logging.getLogger(__name__)


class WebhookDispatcher:
    """Dispatches analytics events asynchronously over HTTP POST without blocking inference."""

    def __init__(
        self,
        config: WebhookConfig,
        client: httpx.Client | None = None,
    ) -> None:
        """Initialize the webhook dispatcher.

        Args:
            config: WebhookConfig containing endpoint URL, auth, and retry options.
            client: Optional pre-configured httpx.Client (useful for testing and dependency injection).
        """
        self.config = config
        self._client = client or httpx.Client(timeout=config.timeout_sec)
        self._owned_client = client is None

        self._queue: queue.Queue[AnalyticsEvent | None] = queue.Queue(maxsize=1000)
        self._stop_event = threading.Event()
        self._worker_thread: threading.Thread | None = None

        self.dispatched_count = 0
        self.failed_count = 0
        self.dropped_count = 0

    def start(self) -> None:
        """Start the background worker thread."""
        if not self.config.enabled:
            return

        if self._worker_thread is not None and self._worker_thread.is_alive():
            return

        self._stop_event.clear()
        self._worker_thread = threading.Thread(
            target=self._worker_loop,
            name="VisionFlowWebhookDispatcher",
            daemon=True,
        )
        self._worker_thread.start()
        logger.info("WebhookDispatcher worker started for endpoint: %s", self.config.url)

    def is_running(self) -> bool:
        """Return True if background worker thread is active."""
        return self._worker_thread is not None and self._worker_thread.is_alive()

    def dispatch(self, event: AnalyticsEvent) -> None:
        """Enqueue an event for asynchronous HTTP dispatch. Non-blocking to protect video pipeline.

        Args:
            event: AnalyticsEvent to send.
        """
        if not self.config.enabled:
            return

        if event.type not in self.config.events:
            return

        try:
            self._queue.put_nowait(event)
        except queue.Full:
            self.dropped_count += 1
            logger.warning(
                "Webhook event queue full (1000 items). Dropping event: %s (%s)",
                event.type,
                event.track_id,
            )

    def _worker_loop(self) -> None:
        """Worker loop reading events from queue and dispatching HTTP requests."""
        while not self._stop_event.is_set():
            try:
                event = self._queue.get(timeout=0.25)
            except queue.Empty:
                continue

            if event is None:  # Sentinel to shut down
                self._queue.task_done()
                break

            self._send_with_retry(event)
            self._queue.task_done()

    def _send_with_retry(self, event: AnalyticsEvent) -> bool:
        """Deliver an event to target URL with configured retry policy.

        Args:
            event: AnalyticsEvent instance.

        Returns:
            True if delivered successfully, False otherwise.
        """
        payload: dict[str, Any] = {
            "source": "visionflow",
            "event": event.to_dict(),
        }

        headers: dict[str, str] = {
            "Content-Type": "application/json",
            "User-Agent": "VisionFlow-Webhook/1.0",
        }

        if self.config.secret_header and self.config.secret_token:
            headers[self.config.secret_header] = self.config.secret_token
        elif self.config.secret_token:
            headers["Authorization"] = f"Bearer {self.config.secret_token}"

        max_attempts = max(1, self.config.max_retries + 1)
        for attempt in range(max_attempts):
            if self._stop_event.is_set():
                break

            try:
                response = self._client.post(
                    self.config.url,
                    json=payload,
                    headers=headers,
                )
                response.raise_for_status()
                self.dispatched_count += 1
                logger.debug(
                    "Successfully dispatched webhook event %s to %s", event.type, self.config.url
                )
                return True
            except (httpx.HTTPError, httpx.TimeoutException) as err:
                logger.warning(
                    "Webhook POST failed (attempt %d/%d) to %s: %s",
                    attempt + 1,
                    max_attempts,
                    self.config.url,
                    err,
                )
                if attempt < max_attempts - 1:
                    backoff = 0.1 * (2**attempt)
                    time.sleep(backoff)

        self.failed_count += 1
        return False

    def stop(self, timeout: float = 2.0) -> None:
        """Stop worker thread and flush or clear remaining tasks."""
        self._stop_event.set()

        with contextlib.suppress(queue.Full):
            self._queue.put_nowait(None)

        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=timeout)
        self._worker_thread = None

        if self._owned_client:
            self._client.close()

        logger.info(
            "WebhookDispatcher stopped (dispatched=%d, failed=%d, dropped=%d)",
            self.dispatched_count,
            self.failed_count,
            self.dropped_count,
        )
