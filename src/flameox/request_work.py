"""Keep request work owned until it finishes, including on cancellation."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from concurrent.futures import Future
from functools import partial

import anyio


async def run_joined_thread[T](operation: Callable[[], T]) -> T:
    # A raw caller Task.cancel() must join the child task's shielded thread wait.
    return await _run_joined(partial(anyio.to_thread.run_sync, operation))


async def run_required_cleanup(operation: Callable[[], Awaitable[None]]) -> None:
    """Join mandatory cleanup even when the caller is cancelled again."""

    async def settle() -> None:
        # Group cancellation from a repeated caller Task.cancel() cannot interrupt cleanup.
        with anyio.CancelScope(shield=True):
            await operation()

    with anyio.CancelScope(shield=True):
        await _run_joined(settle)


async def _run_joined[T](operation: Callable[[], Awaitable[T]]) -> T:
    result: Future[T] = Future()

    async def execute() -> None:
        try:
            result.set_result(await operation())
        except BaseException as error:
            # Preserve the original exception rather than a task group envelope.
            result.set_exception(error)

    async with anyio.create_task_group() as group:
        group.start_soon(execute)
    return result.result()
