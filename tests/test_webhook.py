"""Tests for asynchronous webhook alert dispatcher."""

from __future__ import annotations

import time

import httpx

from visionflow.analytics.events import AnalyticsEvent, EventManager
from visionflow.analytics.webhook import WebhookDispatcher
from visionflow.config import WebhookConfig


def test_webhook_disabled_does_nothing() -> None:
    """Disabled dispatcher should not queue or send any events."""
    config = WebhookConfig(enabled=False)
    dispatcher = WebhookDispatcher(config)

    event = AnalyticsEvent(
        type="zone_intrusion",
        track_id=1,
        frame_idx=10,
        timestamp=1.0,
        zone="test_zone",
    )
    dispatcher.dispatch(event)
    assert dispatcher._queue.empty()
    assert dispatcher.dispatched_count == 0


def test_webhook_event_filtering() -> None:
    """Dispatcher should only enqueue events specified in config.events."""
    config = WebhookConfig(enabled=True, events=["zone_intrusion"])
    dispatcher = WebhookDispatcher(config)

    unmatched_event = AnalyticsEvent(
        type="line_crossed_in",
        track_id=1,
        frame_idx=5,
        timestamp=0.5,
    )
    matched_event = AnalyticsEvent(
        type="zone_intrusion",
        track_id=2,
        frame_idx=10,
        timestamp=1.0,
        zone="test_zone",
    )

    dispatcher.dispatch(unmatched_event)
    assert dispatcher._queue.empty()

    dispatcher.dispatch(matched_event)
    assert dispatcher._queue.qsize() == 1


def test_webhook_successful_dispatch_and_headers() -> None:
    """Dispatcher should deliver valid JSON payload and auth headers to endpoint."""
    captured_requests: list[httpx.Request] = []

    def mock_handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append(request)
        return httpx.Response(200, json={"status": "ok"})

    transport = httpx.MockTransport(mock_handler)
    mock_client = httpx.Client(transport=transport)

    config = WebhookConfig(
        enabled=True,
        url="http://testserver/webhook",
        events=["zone_intrusion"],
        secret_header="X-Custom-Auth",
        secret_token="secret_token_123",
    )
    dispatcher = WebhookDispatcher(config, client=mock_client)
    dispatcher.start()

    event = AnalyticsEvent(
        type="zone_intrusion",
        track_id=42,
        frame_idx=100,
        timestamp=5.0,
        zone="secure_vault",
        dwell_time_sec=3.5,
    )
    dispatcher.dispatch(event)

    # Allow worker thread to process queue
    time.sleep(0.3)
    dispatcher.stop(timeout=1.0)

    assert len(captured_requests) == 1
    req = captured_requests[0]
    assert req.url == "http://testserver/webhook"
    assert req.headers["X-Custom-Auth"] == "secret_token_123"
    assert req.headers["Content-Type"] == "application/json"
    assert "VisionFlow-Webhook" in req.headers["User-Agent"]

    import json

    body = json.loads(req.content.decode("utf-8"))
    assert body["source"] == "visionflow"
    assert body["event"]["type"] == "zone_intrusion"
    assert body["event"]["track_id"] == 42
    assert body["event"]["zone"] == "secure_vault"
    assert dispatcher.dispatched_count == 1
    assert dispatcher.failed_count == 0


def test_webhook_bearer_token_authorization() -> None:
    """When secret_header is None, secret_token should default to Authorization Bearer."""
    captured_requests: list[httpx.Request] = []

    def mock_handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append(request)
        return httpx.Response(200, json={"status": "ok"})

    transport = httpx.MockTransport(mock_handler)
    mock_client = httpx.Client(transport=transport)

    config = WebhookConfig(
        enabled=True,
        url="http://testserver/webhook",
        secret_header=None,
        secret_token="bearer_xyz",
    )
    dispatcher = WebhookDispatcher(config, client=mock_client)
    dispatcher.start()

    event = AnalyticsEvent(
        type="line_crossed_out",
        track_id=7,
        frame_idx=20,
        timestamp=2.0,
    )
    dispatcher.dispatch(event)

    time.sleep(0.3)
    dispatcher.stop(timeout=1.0)

    assert len(captured_requests) == 1
    assert captured_requests[0].headers["Authorization"] == "Bearer bearer_xyz"


def test_webhook_retry_and_recovery() -> None:
    """Dispatcher should retry upon 500 error and succeed when server recovers."""
    attempts = 0

    def mock_flaky_handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(503, text="Service Unavailable")
        return httpx.Response(200, json={"status": "recovered"})

    transport = httpx.MockTransport(mock_flaky_handler)
    mock_client = httpx.Client(transport=transport)

    config = WebhookConfig(
        enabled=True,
        url="http://testserver/webhook",
        max_retries=2,
    )
    dispatcher = WebhookDispatcher(config, client=mock_client)
    dispatcher.start()

    event = AnalyticsEvent(
        type="line_crossed_in",
        track_id=9,
        frame_idx=30,
        timestamp=3.0,
    )
    dispatcher.dispatch(event)

    time.sleep(0.5)
    dispatcher.stop(timeout=1.0)

    assert attempts == 2
    assert dispatcher.dispatched_count == 1
    assert dispatcher.failed_count == 0


def test_webhook_permanent_failure() -> None:
    """Dispatcher should record failure count when all retries are exhausted."""

    def mock_failing_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="Internal Server Error")

    transport = httpx.MockTransport(mock_failing_handler)
    mock_client = httpx.Client(transport=transport)

    config = WebhookConfig(
        enabled=True,
        url="http://testserver/webhook",
        max_retries=1,
    )
    dispatcher = WebhookDispatcher(config, client=mock_client)
    dispatcher.start()

    event = AnalyticsEvent(
        type="zone_intrusion",
        track_id=11,
        frame_idx=40,
        timestamp=4.0,
    )
    dispatcher.dispatch(event)

    time.sleep(0.5)
    dispatcher.stop(timeout=1.0)

    assert dispatcher.dispatched_count == 0
    assert dispatcher.failed_count == 1


def test_event_manager_subscriber_integration() -> None:
    """EventManager should dispatch published events to registered subscriber callbacks."""
    em = EventManager()
    received_events: list[AnalyticsEvent] = []

    em.add_subscriber(received_events.append)

    ev = AnalyticsEvent(
        type="line_crossed_in",
        track_id=1,
        frame_idx=1,
        timestamp=0.1,
    )
    em.publish(ev)

    assert len(received_events) == 1
    assert received_events[0].track_id == 1
