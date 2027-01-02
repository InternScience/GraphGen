import asyncio
import concurrent.futures
import contextvars
import traceback
from typing import Awaitable, Callable, List, TypeVar

from tqdm.asyncio import tqdm as tqdm_async

from graphgen.utils.log import logger

T = TypeVar("T")
R = TypeVar("R")


def _log_task_failure(idx: int, exc: BaseException) -> None:
    if isinstance(exc, asyncio.CancelledError):
        logger.error("Task cancelled at index %d", idx)
        return
    tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    logger.error("Task failed at index %d: %s\n%s", idx, exc, tb.rstrip())


def run_concurrent(
    coro_fn: Callable[[T], Awaitable[R]],
    items: List[T],
    *,
    desc: str = "processing",
    unit: str = "item",
) -> List[R]:
    if not items:
        return []

    async def _run_all() -> List[R]:
        total = len(items)
        loop = asyncio.get_running_loop()
        tasks: List[asyncio.Task | None] = [None] * total
        sync_errors: List[tuple[int, Exception]] = []

        for idx, item in enumerate(items):
            try:
                tasks[idx] = loop.create_task(coro_fn(item))
            except Exception as exc:  # pylint: disable=broad-except
                sync_errors.append((idx, exc))

        active_tasks = [task for task in tasks if task is not None]
        if not active_tasks:
            pbar = tqdm_async(total=total, desc=desc, unit=unit)
            try:
                for idx, exc in sync_errors:
                    _log_task_failure(idx, exc)
                    pbar.update(1)
            finally:
                pbar.close()
            return [None] * total  # type: ignore[list-item]

        gather_future = asyncio.gather(*active_tasks, return_exceptions=True)
        pbar = tqdm_async(total=total, desc=desc, unit=unit)
        mininterval = pbar.mininterval

        async def _tick_progress() -> None:
            reported = len(sync_errors)
            while not gather_future.done():
                await asyncio.sleep(mininterval)
                if gather_future.done():
                    break
                done_count = sum(1 for task in active_tasks if task.done()) + len(
                    sync_errors
                )
                if done_count > reported:
                    pbar.update(done_count - reported)
                    reported = done_count

        ticker = loop.create_task(_tick_progress())
        try:
            raw_results = await gather_future
        finally:
            ticker.cancel()
            try:
                await ticker
            except asyncio.CancelledError:
                pass
            pbar.update(total - pbar.n)
            pbar.close()

        results: List[R] = [None] * total  # type: ignore[list-item]
        for idx, exc in sync_errors:
            _log_task_failure(idx, exc)

        res_iter = iter(raw_results)
        for idx, task in enumerate(tasks):
            if task is None:
                continue
            res = next(res_iter)
            if isinstance(res, BaseException):
                _log_task_failure(idx, res)
            else:
                results[idx] = res

        return results

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(_run_all())

    ctx = contextvars.copy_context()
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        return executor.submit(ctx.run, asyncio.run, _run_all()).result()
