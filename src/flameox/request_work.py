"""Keep blocking thread work owned until it finishes, including on cancellation."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import Future

import anyio


async def run_joined_thread[T](operation: Callable[[], T]) -> T:
    result: Future[T] = Future()

    async def execute() -> None:
        try:
            result.set_result(await anyio.to_thread.run_sync(operation))
        except BaseException as error:
            # Preserve the original exception rather than a task group envelope.
            result.set_exception(error)

    # A raw caller Task.cancel() must join the child task's shielded thread wait.
    async with anyio.create_task_group() as group:
        group.start_soon(execute)
    return result.result()
