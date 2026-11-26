"""会话内复用首次成功的工具和模型结果。"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import hashlib
from collections.abc import AsyncIterator, Iterator
from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from .context import stable_json

if TYPE_CHECKING:
    from ..app.collaboration_store import CollaborationStore


def compute_call_fingerprint(kind: str, name: str, canonical_args: Any, evidence_hash: str) -> str:
    key = {"kind": kind, "name": name, "args": canonical_args, "evidence_hash": evidence_hash}
    return hashlib.sha256(stable_json(key).encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class GuardedCallHit:
    first_run_id: str
    first_call_ref: str
    result_payload: Any


class SessionCallGuard:
    def __init__(self, session_id: str = "", *, store: CollaborationStore | None = None) -> None:
        self.session_id = session_id
        self._store = store
        self._lock = asyncio.Lock()
        self._hits: dict[str, GuardedCallHit] = {}
        self._pending: dict[str, asyncio.Event] = {}

    async def check(self, fingerprint: str) -> GuardedCallHit | None:
        async with self._lock:
            hit = self._hits.get(fingerprint)
            if hit is None and self._store is not None:
                saved = self._store.get_call_fingerprint(self.session_id, fingerprint)
                if saved is not None:
                    hit = self._hits[fingerprint] = GuardedCallHit(**saved)
        return deepcopy(hit)

    @contextlib.asynccontextmanager
    async def admit(self, fingerprint: str) -> AsyncIterator[GuardedCallHit | None]:
        """同一指纹只允许一个在途调用。失败或取消后等待者重新检查并可继续。"""
        while True:
            async with self._lock:
                pending = self._pending.get(fingerprint)
                if pending is None:
                    pending = self._pending[fingerprint] = asyncio.Event()
                    break
            await pending.wait()
        try:
            yield await self.check(fingerprint)
        finally:
            # No await here: releasing a claim also has to work during cancellation.
            self._pending.pop(fingerprint)
            pending.set()

    async def record_success(
        self,
        fingerprint: str,
        *,
        kind: str,
        name: str,
        run_id: str,
        call_ref: str,
        result_payload: Any,
    ) -> None:
        async with self._lock:
            if fingerprint in self._hits:
                return
            if self._store is None:
                hit = GuardedCallHit(run_id, call_ref, deepcopy(result_payload))
            else:
                saved = self._store.save_call_fingerprint(
                    self.session_id,
                    fingerprint,
                    kind=kind,
                    name=name,
                    run_id=run_id,
                    call_ref=call_ref,
                    result_payload=result_payload,
                )
                hit = GuardedCallHit(**saved)
            self._hits[fingerprint] = hit


_guard: contextvars.ContextVar[SessionCallGuard | None] = contextvars.ContextVar(
    "session_call_guard", default=None
)


def current_call_guard() -> SessionCallGuard | None:
    return _guard.get()


@contextlib.contextmanager
def call_guard_scope(guard: SessionCallGuard | None) -> Iterator[None]:
    token = _guard.set(guard)
    try:
        yield
    finally:
        _guard.reset(token)
