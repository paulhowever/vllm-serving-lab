"""SIGTERM ends a run through its `finally` blocks, wherever it arrives.

A handler that raises is not enough. Python runs it between any two steps, also inside the `__del__` of an
old connection, and what is raised there is ignored: the run would go on. So while an event loop works, the
handler cancels its main task, as asyncio itself does for Ctrl+C.
"""

from __future__ import annotations

import asyncio
import signal
import sys
from collections.abc import Callable, Coroutine
from typing import TypeVar

T = TypeVar("T")
TEXT = "stopped by a signal"

_asked = False
_cancel: Callable[[], None] | None = None  # set while an event loop works


def _handle(*_) -> None:
    global _asked
    _asked = True
    if _cancel is None:
        sys.exit(TEXT)
    _cancel()


def on_sigterm() -> None:
    signal.signal(signal.SIGTERM, _handle)


def run(work: Coroutine[None, None, T]) -> T:
    """`asyncio.run` for work that a signal may end."""
    global _cancel

    async def main() -> T:
        global _cancel
        loop, task = asyncio.get_running_loop(), asyncio.current_task()

        def cancel() -> None:
            if not loop.is_closed():
                loop.call_soon_threadsafe(task.cancel)

        _cancel = cancel
        return await work

    try:
        return asyncio.run(main())
    finally:
        _cancel = None
        if _asked:  # also when the signal came too late to cancel anything
            sys.exit(TEXT)
