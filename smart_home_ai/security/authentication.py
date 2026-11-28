"""Thread-safe authorization from distinct, fresh recognition observations."""

import sqlite3
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from threading import RLock
from time import monotonic
from uuid import uuid4

from smart_home_ai.vision.lbph import Prediction


@dataclass(frozen=True, slots=True)
class Session:
    token: str
    member_id: str
    name: str
    version: str
    authenticated_at: datetime
    started: float
    last_valid: float
    method: str = "face"


@dataclass(frozen=True, slots=True)
class AuthState:
    status: str = "locked"
    session: Session | None = None
    streak: int = 0
    age: float | None = None
    duration: float = 0
    verification: float = 0

    @property
    def authorized(self) -> bool:
        return self.status == "authenticated" and self.session is not None


class AuthorizationGate:
    def __init__(self, frames=5, duration=0.5, freshness=0.75, absence=3.0,
                 *, clock: Callable[[], float] = monotonic, audit=None, mode="session"):
        if mode not in ("session", "continuous"):
            raise ValueError("Invalid authentication mode.")
        self.mode = mode
        self._owner = None
        self._lease_end = None
        self.frames, self.duration, self.freshness, self.absence = frames, duration, freshness, absence
        self.clock, self.audit = clock, audit
        self._lock = RLock()
        self._state = AuthState()
        self._run = None
        self._sequence = -1
        self._last = None
        self._identity = None
        self._since = 0.0
        self._missing_since = None

    def _transition(self, status, *, event=None, session=None, streak=0, verification=0.0):
        previous = self._state
        if self.audit and (event or status != previous.status):
            try:
                self.audit(
                    event or status, "granted" if previous.authorized else "locked",
                    "granted" if status == "authenticated" else "locked",
                    status, session or previous.session,
                )
            except (OSError, sqlite3.Error):
                status, session, streak = "audit-error", None, 0
                self._identity = None
        self._state = AuthState(status, session, streak, verification=verification)

    def start(self, owner=None) -> str:
        with self._lock:
            self._run = uuid4().hex
            self._owner = owner
            self._lease_end = self.clock() + 8 if owner is not None else None
            self._sequence, self._last, self._identity = -1, None, None
            self._missing_since = None
            self._transition("locked", event="monitoring-started")
            return self._run

    def heartbeat(self, owner) -> None:
        with self._lock:
            self.snapshot()
            if self._run and owner == self._owner and self._lease_end is not None:
                self._lease_end = self.clock() + 8

    def recover(self, owner: str, member_id: str, name: str) -> bool:
        with self._lock:
            if self.mode != "session" or self.token():
                return False
            self._run = uuid4().hex
            self._owner, self._last = owner, None
            now = self.clock()
            self._lease_end = now + 8
            session = Session(uuid4().hex, member_id, name, "local-recovery", datetime.now(UTC),
                              now, now, method="recovery")
            self._transition("authenticated", event="recovery-granted", session=session)
            return self._state.authorized

    def revoke(self, reason="stopped", *, run=None) -> None:
        with self._lock:
            if run is not None and run != self._run:
                return
            self._run = self._identity = None
            self._owner = self._lease_end = None
            self._transition(reason, event="monitoring-stopped" if reason == "stopped" else None)

    def snapshot(self) -> AuthState:
        with self._lock:
            now = self.clock()
            age = None if self._last is None else now - self._last
            if self._lease_end is not None and now >= self._lease_end:
                self.revoke("lease-expired")
            elif self.mode == "session" and self._state.authorized:
                return replace(self._state, age=age, duration=now - self._state.session.started)
            elif self._state.status == "no-face" and self._missing_since is not None:
                if now - self._missing_since >= self.absence:
                    self._transition("expired")
                elif age is not None and age >= self.freshness:
                    self._transition("stale")
            elif self._state.status in ("authenticated", "verifying") and age >= self.freshness:
                self._identity = None
                self._transition("stale")
            session = self._state.session
            return replace(self._state, age=age, duration=now - session.started if session else 0)

    def observe(self, run: str, sequence: int, captured: float, status: str,
                prediction: Prediction | None = None) -> None:
        with self._lock:
            now = self.clock()
            state = self.snapshot()
            if run != self._run or sequence <= self._sequence or (self.mode == "session" and state.authorized):
                return
            self._sequence = sequence
            if not 0 <= now - captured < self.freshness or (
                self._last is not None and captured <= self._last
            ):
                return
            self.snapshot()
            self._last = captured
            previous = self._state
            if status != "accepted" or not (
                prediction and prediction.accepted and not prediction.error
                and prediction.member_id and prediction.member_name
            ):
                self._identity = None
                if status == "no-face":
                    if self._missing_since is None:
                        self._missing_since = captured
                    expired = now - self._missing_since >= self.absence
                    self._transition(
                        "expired" if expired else status, session=None if expired else previous.session,
                        event="access-suspended" if previous.authorized else None,
                    )
                else:
                    self._missing_since = None
                    if status in ("model-error", "camera-error", "stopped"):
                        self._run = None
                    self._transition("face-rejected" if status == "accepted" else status)
                return
            self._missing_since = None
            identity = (prediction.member_id, prediction.version)
            if previous.authorized and identity == (previous.session.member_id, previous.session.version):
                self._state = replace(previous, session=replace(previous.session, last_valid=captured))
                return
            if identity != self._identity:
                self._identity, self._since = identity, captured
                streak = 1
            else:
                streak = previous.streak + 1
            elapsed = captured - self._since
            if streak >= self.frames and elapsed >= self.duration:
                session = Session(
                    uuid4().hex, prediction.member_id, prediction.member_name, prediction.version,
                    datetime.now(UTC), now, captured,
                )
                self._transition("authenticated", event="access-granted", session=session,
                                 streak=streak, verification=elapsed)
            else:
                self._transition("verifying", streak=streak, verification=elapsed)

    def token(self) -> str | None:
        state = self.snapshot()
        return state.session.token if state.authorized else None

    def validates(self, token: str | None) -> bool:
        return token is not None and token == self.token()

    def validates_for(self, owner: str, token: str | None) -> bool:
        with self._lock:
            return owner == self._owner and self.validates(token)

    def test_action(self, token: str | None) -> bool:
        return self.dispatch(token, lambda: True, event="mock") is True

    def dispatch(self, token, operation, *, event="protected-dispatch"):
        """Validate and initiate a short local operation under the gate lock."""
        with self._lock:
            state = self.snapshot()
            allowed = self.validates(token)
            if self.audit:
                try:
                    self.audit(f"{event}-allowed" if allowed else f"{event}-blocked",
                               "granted" if state.authorized else "locked",
                               "granted" if state.authorized else "locked", state.status, state.session)
                except (OSError, sqlite3.Error):
                    self.revoke("audit-error")
                    return False
            return operation() if allowed and self.validates(token) else None
