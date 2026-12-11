"""Background delivery lifecycle for the persistent alert outbox."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta
import json
import random
import threading
import time
from typing import Callable

from config import (
    API_URL,
    DASHBOARD_TEST_MODE,
    DASHBOARD_TEST_REVIEWER_TOKEN,
    DASHBOARD_TEST_VERIFY_POLL_SECONDS,
    DASHBOARD_TEST_VERIFY_TIMEOUT_SECONDS,
    ECHOSENSE_DEVICE_ID,
    ECHOSENSE_DEVICE_KEY,
    OUTBOX_BACKOFF_MULTIPLIER,
    OUTBOX_BUSY_TIMEOUT_MS,
    OUTBOX_DATABASE_PATH,
    OUTBOX_DELIVERED_RETENTION_DAYS,
    OUTBOX_EARLY_RETRY_DELAYS_SECONDS,
    OUTBOX_ENABLED,
    OUTBOX_HEALTH_LOG_INTERVAL_SECONDS,
    OUTBOX_INITIAL_RETRY_DELAY_SECONDS,
    OUTBOX_JITTER_PERCENT,
    OUTBOX_MAX_RECORDS_PER_CYCLE,
    OUTBOX_MAX_RETRY_DELAY_SECONDS,
    OUTBOX_POLL_INTERVAL_SECONDS,
    OUTBOX_REQUEST_TIMEOUT_SECONDS,
    OUTBOX_STALE_SENDING_SECONDS,
)
from detection.latency import LATENCY
from sender.dashboard_test import DashboardVisibilityVerifier
from sender.http_client import (
    AUTHENTICATION as HTTP_AUTHENTICATION,
    DELIVERED as HTTP_DELIVERED,
    PERMANENT as HTTP_PERMANENT,
    RETRYABLE as HTTP_RETRYABLE,
    DeliveryResult,
    deliver_alert_payload,
    deliver_alert_update,
)
from sender.outbox import (
    AlertOutbox,
    OutboxError,
    OutboxRecord,
    utc_now,
)


@dataclass(frozen=True, slots=True)
class DeliverySettings:
    enabled: bool = OUTBOX_ENABLED
    database_path: str = OUTBOX_DATABASE_PATH
    api_url: str = API_URL
    device_id: str = ECHOSENSE_DEVICE_ID
    device_key: str = field(
        default=ECHOSENSE_DEVICE_KEY,
        repr=False,
    )
    poll_interval_seconds: float = OUTBOX_POLL_INTERVAL_SECONDS
    request_timeout_seconds: float = OUTBOX_REQUEST_TIMEOUT_SECONDS
    initial_retry_delay_seconds: float = (
        OUTBOX_INITIAL_RETRY_DELAY_SECONDS
    )
    backoff_multiplier: float = OUTBOX_BACKOFF_MULTIPLIER
    early_retry_delays_seconds: tuple = OUTBOX_EARLY_RETRY_DELAYS_SECONDS
    max_retry_delay_seconds: float = OUTBOX_MAX_RETRY_DELAY_SECONDS
    jitter_percent: float = OUTBOX_JITTER_PERCENT
    stale_sending_seconds: float = OUTBOX_STALE_SENDING_SECONDS
    delivered_retention_days: float = OUTBOX_DELIVERED_RETENTION_DAYS
    max_records_per_cycle: int = OUTBOX_MAX_RECORDS_PER_CYCLE
    busy_timeout_ms: int = OUTBOX_BUSY_TIMEOUT_MS
    health_log_interval_seconds: float = (
        OUTBOX_HEALTH_LOG_INTERVAL_SECONDS
    )
    dashboard_test_mode: bool = DASHBOARD_TEST_MODE
    dashboard_test_reviewer_token: str = field(
        default=DASHBOARD_TEST_REVIEWER_TOKEN,
        repr=False,
    )
    dashboard_test_verify_timeout_seconds: float = (
        DASHBOARD_TEST_VERIFY_TIMEOUT_SECONDS
    )
    dashboard_test_verify_poll_seconds: float = (
        DASHBOARD_TEST_VERIFY_POLL_SECONDS
    )
    # A backend rejection (4xx) is retried this many times, each right after a
    # dictionary re-sync, before the record is parked as FAILED_PERMANENT.
    max_rejection_retries: int = 1


def _default_resync() -> bool:
    # The school config, not the bare dictionary: a dictionary sync would bring
    # back the words this school turned off.
    from model.school_config import resync_terms

    return resync_terms()


def _default_refresh_payload(payload: dict) -> dict:
    from model.monitored_terms import attach_backend_term_ids

    return attach_backend_term_ids(payload)


class OutboxDeliveryWorker:
    """Single background worker that performs one HTTP attempt per claim."""

    def __init__(
        self,
        outbox: AlertOutbox,
        settings: DeliverySettings,
        *,
        deliver: Callable[[dict], DeliveryResult] | None = None,
        clock=utc_now,
        random_uniform=None,
        logger=print,
        resync: Callable[[], bool] | None = None,
        refresh_payload: Callable[[dict], dict] | None = None,
        dashboard_verifier=None,
        deliver_update: Callable[[dict], DeliveryResult] | None = None,
    ):
        self.outbox = outbox
        self.settings = settings
        self._resync = resync
        self._refresh_payload = refresh_payload
        self._clock = clock
        self._random_uniform = random_uniform or random.uniform
        self._logger = logger
        self._deliver_update = deliver_update or (
            lambda payload: deliver_alert_update(
                payload,
                api_url=self.settings.api_url,
                timeout=self.settings.request_timeout_seconds,
                device_id=self.settings.device_id,
                device_key=self.settings.device_key,
            )
        )
        self._deliver = deliver or (
            lambda payload: deliver_alert_payload(
                payload,
                api_url=self.settings.api_url,
                timeout=self.settings.request_timeout_seconds,
                device_id=self.settings.device_id,
                device_key=self.settings.device_key,
            )
        )
        self._dashboard_verifier = dashboard_verifier
        if self._dashboard_verifier is None and settings.dashboard_test_mode:
            self._dashboard_verifier = DashboardVisibilityVerifier(
                settings.api_url,
                settings.dashboard_test_reviewer_token,
                timeout_seconds=(
                    settings.dashboard_test_verify_timeout_seconds
                ),
                poll_seconds=settings.dashboard_test_verify_poll_seconds,
                request_timeout_seconds=settings.request_timeout_seconds,
                logger=logger,
            )
        self._stop_event = threading.Event()
        self._wake_event = threading.Event()
        self._lifecycle_lock = threading.Lock()
        self._thread = None
        self._stale_records_recovered = 0
        self._last_health_log_monotonic = 0.0

    @property
    def running(self) -> bool:
        return bool(self._thread and self._thread.is_alive())

    @property
    def stale_records_recovered(self) -> int:
        return self._stale_records_recovered

    def start(self) -> bool:
        with self._lifecycle_lock:
            if self.running:
                return False
            self._stop_event.clear()
            self._wake_event.clear()
            self._recover_stale()
            self._cleanup_delivered()
            self._thread = threading.Thread(
                target=self._run,
                name="echosense-outbox-worker",
                daemon=True,
            )
            self._thread.start()
        self._logger("[OUTBOX_WORKER] started")
        return True

    def stop(self, *, join_timeout=None) -> bool:
        with self._lifecycle_lock:
            thread = self._thread
            if thread is None:
                return True
            self._stop_event.set()
            self._wake_event.set()
        timeout = (
            float(join_timeout)
            if join_timeout is not None
            else self.settings.request_timeout_seconds + 2.0
        )
        thread.join(timeout=max(0.1, timeout))
        stopped = not thread.is_alive()
        if stopped:
            with self._lifecycle_lock:
                if self._thread is thread:
                    self._thread = None
            self._logger("[OUTBOX_WORKER] stopped")
        else:
            self._logger(
                "[OUTBOX_WORKER] stop timeout; leased record remains recoverable"
            )
        return stopped

    def wake(self) -> None:
        self._wake_event.set()

    def _run(self) -> None:
        while not self._stop_event.is_set():
            # Clear before working, so a wake() that arrives while records are
            # being processed is never lost to a later clear().
            self._wake_event.clear()
            try:
                processed = self.run_once()
                self._maybe_log_health()
            except OutboxError as exc:
                processed = 0
                error_code = getattr(exc, "code", type(exc).__name__)
                self._logger(
                    f"[OUTBOX] database error type={error_code}"
                )
            if processed:
                continue
            self._wake_event.wait(self._idle_wait_seconds())

    def _idle_wait_seconds(self) -> float:
        """Sleep until the next scheduled retry is due, at most one poll interval."""

        poll = self.settings.poll_interval_seconds
        try:
            due = self.outbox.next_attempt_due(now=self._clock())
        except Exception:
            return poll
        if due is None:
            return poll
        return max(0.05, min(poll, (due - self._clock()).total_seconds()))

    def run_once(self, *, max_records=None) -> int:
        self._recover_stale()
        limit = max_records or self.settings.max_records_per_cycle
        processed = 0
        for _ in range(max(1, int(limit))):
            if self._stop_event.is_set():
                break
            record = self.outbox.claim_next(
                lease_seconds=self.settings.stale_sending_seconds,
                now=self._clock(),
            )
            if record is None:
                break
            self._process_record(record)
            processed += 1
        return processed

    def _process_update(self, record: OutboxRecord) -> None:
        """Deliver one alert update; same retries, no dictionary re-sync."""

        try:
            payload = json.loads(record.payload_json)
            if not isinstance(payload, dict) or str(payload.get("update_id")) != record.event_id:
                raise ValueError("stored update_id mismatch")
        except (TypeError, ValueError):
            self.outbox.mark_permanent_failure(
                record.id, error_type="corrupt_payload",
                error="stored update requires review", now=self._clock(),
            )
            return
        label = f"update={record.event_id} event={record.parent_event_id}"
        try:
            result = self._deliver_update(payload)
        except Exception as exc:
            result = DeliveryResult(
                HTTP_RETRYABLE,
                error_type=f"delivery_callable_{type(exc).__name__.lower()}",
            )
        if result.disposition == HTTP_DELIVERED:
            self.outbox.mark_delivered(record.id, http_status=result.http_status, now=self._clock())
            self._logger(f"[OUTBOX] delivered {label} http={result.http_status}")
            return
        if result.disposition == HTTP_PERMANENT:
            self.outbox.mark_permanent_failure(
                record.id,
                error_type=result.error_type or "permanent_failure",
                error="backend rejected alert update",
                http_status=result.http_status,
                now=self._clock(),
            )
            self._logger(
                f"[OUTBOX] ERROR alert update NOT delivered {label} "
                f"type={result.error_type or 'permanent_failure'} http={result.http_status}"
            )
            return
        delay = self.retry_delay_seconds(
            record.attempt_count, retry_after_seconds=result.retry_after_seconds,
        )
        self.outbox.mark_retryable_failure(
            record.id,
            next_attempt_at=self._clock() + timedelta(seconds=delay),
            error_type=result.error_type or "retryable_failure",
            error="temporary delivery failure",
            http_status=result.http_status,
            now=self._clock(),
        )
        self._logger(
            f"[OUTBOX] retry scheduled {label} "
            f"type={result.error_type or 'retryable_failure'} delay_seconds={delay:.3f}"
        )

    def _process_record(self, record: OutboxRecord) -> None:
        if record.kind == "update":
            self._process_update(record)
            return
        try:
            payload = json.loads(record.payload_json)
            if not isinstance(payload, dict):
                raise ValueError("payload is not a JSON object")
            payload_event_id = str(payload.get("event_id") or "")
            if payload_event_id != record.event_id:
                raise ValueError("stored event_id mismatch")
        except (TypeError, ValueError, json.JSONDecodeError):
            self.outbox.mark_permanent_failure(
                record.id,
                error_type="corrupt_payload",
                error="stored payload requires review",
                now=self._clock(),
            )
            self._logger(
                f"[OUTBOX] permanent failure event={record.event_id} "
                "type=corrupt_payload"
            )
            return

        self._logger(
            f"[OUTBOX] delivery attempted event={record.event_id} "
            f"attempt={record.attempt_count}"
        )
        try:
            result = self._deliver(payload)
        except Exception as exc:
            result = DeliveryResult(
                HTTP_RETRYABLE,
                error_type=f"delivery_callable_{type(exc).__name__.lower()}",
            )

        if result.disposition == HTTP_DELIVERED:
            self.outbox.mark_delivered(
                record.id,
                http_status=result.http_status,
                now=self._clock(),
            )
            duplicate = " duplicate_ack=true" if result.duplicate_acknowledged else ""
            self._logger(
                f"[OUTBOX] delivered event={record.event_id} "
                f"http={result.http_status}{duplicate}"
            )
            LATENCY.mark_incident(record.event_id, "delivered")
            if self._dashboard_verifier is not None:
                self._dashboard_verifier.schedule(
                    payload,
                    backend_acknowledged_at=time.monotonic(),
                )
            return

        if result.disposition == HTTP_PERMANENT:
            if self._retry_after_resync(record, payload, result):
                return
            detail = f" detail={result.detail!r}" if result.detail else ""
            self.outbox.mark_permanent_failure(
                record.id,
                error_type=result.error_type or "permanent_failure",
                error=(
                    "backend rejected payload"
                    + (f" ({result.detail})" if result.detail else "")
                    + "; operator review required"
                ),
                http_status=result.http_status,
                now=self._clock(),
            )
            self._logger(
                f"[OUTBOX] ERROR alert NOT delivered event={record.event_id} "
                f"type={result.error_type or 'permanent_failure'} "
                f"http={result.http_status}{detail}. Kept as FAILED_PERMANENT; after "
                "fixing the cause run: venv/bin/python -m sender.outbox_admin retry "
                f"{record.event_id}"
            )
            return

        if result.disposition == HTTP_AUTHENTICATION:
            delay = self.retry_delay_seconds(record.attempt_count)
            next_attempt_at = self._clock() + timedelta(seconds=delay)
            self.outbox.mark_retryable_failure(
                record.id,
                next_attempt_at=next_attempt_at,
                error_type=result.error_type or "device_authentication_failure",
                error="device authentication configuration requires review",
                http_status=result.http_status,
                now=self._clock(),
            )
            self._logger(
                f"[OUTBOX] authentication retry scheduled event={record.event_id} "
                f"type={result.error_type or 'device_authentication_failure'} "
                f"delay_seconds={delay:.3f}"
            )
            return

        delay = self.retry_delay_seconds(
            record.attempt_count,
            retry_after_seconds=result.retry_after_seconds,
        )
        next_attempt_at = self._clock() + timedelta(seconds=delay)
        self.outbox.mark_retryable_failure(
            record.id,
            next_attempt_at=next_attempt_at,
            error_type=result.error_type or "retryable_failure",
            error="temporary delivery failure",
            http_status=result.http_status,
            now=self._clock(),
        )
        self._logger(
            f"[OUTBOX] retry scheduled event={record.event_id} "
            f"type={result.error_type or 'retryable_failure'} "
            f"delay_seconds={delay:.3f}"
        )

    def _retry_after_resync(self, record: OutboxRecord, payload: dict, result) -> bool:
        """First rejection of a record: re-sync the dictionary and retry right away."""

        if result.http_status is None or not 400 <= int(result.http_status) < 500:
            return False
        if record.rejection_retry_count >= max(0, int(self.settings.max_rejection_retries)):
            return False
        detail = f" detail={result.detail!r}" if result.detail else ""
        self._logger(
            f"[OUTBOX] ERROR backend rejected event={record.event_id} "
            f"http={result.http_status}{detail}; re-syncing the dictionary and "
            "retrying once"
        )
        synced = False
        if self._resync is not None:
            try:
                synced = bool(self._resync())
            except Exception as exc:
                self._logger(
                    f"[OUTBOX] dictionary re-sync failed type={type(exc).__name__}"
                )
        refreshed = None
        if synced and self._refresh_payload is not None:
            try:
                candidate = self._refresh_payload(payload)
                if candidate != payload:
                    refreshed = candidate
            except Exception as exc:
                self._logger(
                    f"[OUTBOX] payload refresh skipped type={type(exc).__name__}"
                )
        try:
            updated = self.outbox.mark_rejected_for_resync(
                record.id,
                next_attempt_at=self._clock(),
                error_type=f"{result.error_type or 'rejected'}_resync_retry",
                error=(
                    "backend rejected payload"
                    + (f" ({result.detail})" if result.detail else "")
                    + "; retrying once after dictionary re-sync"
                ),
                http_status=result.http_status,
                payload=refreshed,
                now=self._clock(),
            )
        except OutboxError:
            # The refreshed payload could not be stored: retry the original instead.
            updated = self.outbox.mark_rejected_for_resync(
                record.id,
                next_attempt_at=self._clock(),
                error_type=f"{result.error_type or 'rejected'}_resync_retry",
                error="backend rejected payload; retrying once after dictionary re-sync",
                http_status=result.http_status,
                now=self._clock(),
            )
        if updated:
            self.wake()
        return updated

    def retry_delay_seconds(
        self,
        attempt_count: int,
        *,
        retry_after_seconds=None,
    ) -> float:
        attempt = max(1, int(attempt_count))
        early = tuple(self.settings.early_retry_delays_seconds or ())
        if attempt <= len(early):
            # Fixed fast retries, no jitter: one box, so no herd to spread.
            delay = max(self.settings.poll_interval_seconds, float(early[attempt - 1]))
            if retry_after_seconds is not None:
                delay = max(delay, max(0.0, float(retry_after_seconds)))
            return min(self.settings.max_retry_delay_seconds, delay)
        exponent = attempt - 1
        if early:
            # Continue on the slower schedule past the last fast delay.
            floor = float(early[-1])
            first = 0
            while (
                self.settings.initial_retry_delay_seconds
                * (self.settings.backoff_multiplier ** first) <= floor
                and self.settings.backoff_multiplier > 1.0
                and first < 64
            ):
                first += 1
            exponent = first + (attempt - len(early) - 1)
        base = min(
            self.settings.max_retry_delay_seconds,
            self.settings.initial_retry_delay_seconds
            * (self.settings.backoff_multiplier ** min(exponent, 64)),
        )
        spread = base * self.settings.jitter_percent
        jittered = base + self._random_uniform(-spread, spread)
        delay = max(self.settings.poll_interval_seconds, jittered)
        if retry_after_seconds is not None:
            delay = max(delay, max(0.0, float(retry_after_seconds)))
        return min(self.settings.max_retry_delay_seconds, delay)

    def _recover_stale(self) -> int:
        recovered = self.outbox.recover_stale_sending(now=self._clock())
        self._stale_records_recovered += recovered
        return recovered

    def _cleanup_delivered(self) -> int:
        retention_seconds = (
            self.settings.delivered_retention_days * 24 * 60 * 60
        )
        return self.outbox.cleanup_delivered(
            retention_seconds,
            now=self._clock(),
        )

    def health_summary(self) -> dict:
        summary = self.outbox.health_summary(now=self._clock())
        summary.update({
            "worker_running": self.running,
            "stale_records_recovered": self.stale_records_recovered,
        })
        return summary

    def _maybe_log_health(self) -> None:
        now = time.monotonic()
        if (
            now - self._last_health_log_monotonic
            < self.settings.health_log_interval_seconds
        ):
            return
        self._last_health_log_monotonic = now
        self._logger(
            "[OUTBOX_HEALTH] "
            + json.dumps(
                self.health_summary(),
                sort_keys=True,
                separators=(",", ":"),
            )
        )


class AlertDeliveryService:
    """Coordinates durable enqueueing and exactly one worker lifecycle."""

    def __init__(
        self,
        settings: DeliverySettings | None = None,
        *,
        deliver=None,
        clock=utc_now,
        random_uniform=None,
        logger=print,
        resync=_default_resync,
        refresh_payload=_default_refresh_payload,
        dashboard_verifier=None,
    ):
        self.settings = settings or DeliverySettings()
        self._deliver = deliver
        self._resync = resync
        self._refresh_payload = refresh_payload
        self._dashboard_verifier = dashboard_verifier
        self._clock = clock
        self._random_uniform = random_uniform
        self._logger = logger
        self._lock = threading.RLock()
        self._start_requested = False
        self._outbox = None
        self._worker = None
        self._last_database_error_type = None

    @property
    def outbox(self):
        return self._outbox

    @property
    def worker(self):
        return self._worker

    def _ensure_ready(self) -> bool:
        if not self.settings.enabled:
            return False
        with self._lock:
            if self._outbox is None:
                self._outbox = AlertOutbox(
                    self.settings.database_path,
                    busy_timeout_ms=self.settings.busy_timeout_ms,
                    clock=self._clock,
                    logger=self._logger,
                )
            if not self._outbox.initialized:
                try:
                    self._outbox.initialize()
                    self._last_database_error_type = None
                except OutboxError as exc:
                    error_code = getattr(exc, "code", type(exc).__name__)
                    self._last_database_error_type = error_code
                    self._logger(
                        "[OUTBOX] database initialization failed "
                        f"type={error_code}"
                    )
                    return False
            if self._worker is None:
                self._worker = OutboxDeliveryWorker(
                    self._outbox,
                    self.settings,
                    deliver=self._deliver,
                    clock=self._clock,
                    random_uniform=self._random_uniform,
                    logger=self._logger,
                    resync=self._resync,
                    refresh_payload=self._refresh_payload,
                    dashboard_verifier=self._dashboard_verifier,
                )
            if self._start_requested and not self._worker.running:
                self._worker.start()
            return True

    def start(self) -> bool:
        with self._lock:
            if self._start_requested and self._worker and self._worker.running:
                return False
            self._start_requested = True
        return self._ensure_ready()

    def stop(self) -> bool:
        with self._lock:
            self._start_requested = False
            worker = self._worker
        if worker is None:
            return True
        stopped = worker.stop()
        if self._outbox is not None:
            self._outbox.close()
        return stopped

    def enqueue_update(self, payload: dict) -> bool:
        if not self._ensure_ready():
            self._logger(
                "[OUTBOX] alert update not durably queued "
                f"database_error_type={self._last_database_error_type or 'disabled'}"
            )
            return False
        try:
            result = self._outbox.enqueue_update(payload)
        except OutboxError as exc:
            self._logger(
                "[OUTBOX] alert update not durably queued "
                f"database_error_type={getattr(exc, 'code', type(exc).__name__)}"
            )
            return False
        if self._worker is not None:
            self._worker.wake()
        return bool(result.record_id)

    def enqueue_payload(self, payload: dict) -> bool:
        if not self._ensure_ready():
            self._logger(
                "[OUTBOX] alert not durably queued "
                f"database_error_type={self._last_database_error_type or 'disabled'}"
            )
            return False
        try:
            result = self._outbox.enqueue(payload)
        except OutboxError as exc:
            error_code = getattr(exc, "code", type(exc).__name__)
            self._last_database_error_type = error_code
            self._logger(
                "[OUTBOX] alert not durably queued "
                f"database_error_type={error_code}"
            )
            return False
        if self._worker is not None:
            self._worker.wake()
        return bool(result.record_id)

    def health_summary(self) -> dict:
        if not self.settings.enabled:
            return {
                "database_status": "DISABLED",
                "worker_running": False,
                "stale_records_recovered": 0,
            }
        if not self._ensure_ready():
            return {
                "database_status": (
                    f"ERROR:{self._last_database_error_type or 'unknown'}"
                ),
                "worker_running": False,
                "stale_records_recovered": 0,
            }
        return self._worker.health_summary()


_DEFAULT_SERVICE = None
_DEFAULT_SERVICE_LOCK = threading.Lock()


def get_alert_delivery_service() -> AlertDeliveryService:
    global _DEFAULT_SERVICE
    with _DEFAULT_SERVICE_LOCK:
        if _DEFAULT_SERVICE is None:
            _DEFAULT_SERVICE = AlertDeliveryService()
        return _DEFAULT_SERVICE


def start_alert_delivery() -> bool:
    return get_alert_delivery_service().start()


def stop_alert_delivery() -> bool:
    return get_alert_delivery_service().stop()


def get_outbox_health() -> dict:
    return get_alert_delivery_service().health_summary()
