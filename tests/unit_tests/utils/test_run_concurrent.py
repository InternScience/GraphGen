import asyncio
import io
import logging

import pytest

from graphgen.utils.log import CURRENT_LOGGER_VAR, logger
from graphgen.utils.run_concurrent import run_concurrent


def test_run_concurrent_empty_items():
    async def _coro(x):
        return x

    assert run_concurrent(_coro, []) == []


def test_run_concurrent_preserves_order_and_staggered_completion():
    async def _delayed(x):
        await asyncio.sleep((5 - x) * 0.005)
        return x * 10

    results = run_concurrent(_delayed, [0, 1, 2, 3, 4], desc="order_test")
    assert results == [0, 10, 20, 30, 40]


def test_run_concurrent_preserves_exception_traceback(caplog):
    async def _failing(x):
        if x == 1:
            raise ValueError("boom-in-worker")
        await asyncio.sleep(0)
        return x * 2

    buf = io.StringIO()
    handler = logging.StreamHandler(buf)
    root = logger._get_logger()
    root.addHandler(handler)
    try:
        results = run_concurrent(_failing, [0, 1, 2], desc="tb_test")
    finally:
        root.removeHandler(handler)

    assert results == [0, None, 4]
    logged = buf.getvalue()
    assert "Task failed at index 1: boom-in-worker" in logged
    assert "Traceback (most recent call last):" in logged
    assert "_failing" in logged
    assert "NoneType: None" not in logged


def test_run_concurrent_handles_sync_exception_in_coro_fn():
    def _bad_fn(x):
        if x == 0:
            raise RuntimeError("sync-failure")
        return asyncio.sleep(0, result=x)

    results = run_concurrent(_bad_fn, [0, 1, 2], desc="sync_err")
    assert results == [None, 1, 2]


def test_run_concurrent_all_sync_exceptions():
    def _always_fail(_x):
        raise ValueError("always-bad")

    results = run_concurrent(_always_fail, [1, 2], desc="all_sync_err")
    assert results == [None, None]


def test_run_concurrent_nested_in_running_event_loop():
    async def _inner(x):
        await asyncio.sleep(0)
        return x + 1

    async def _outer():
        caller_loop = asyncio.get_running_loop()
        res = run_concurrent(_inner, [1, 2, 3], desc="nested")
        assert not caller_loop.is_closed()
        assert asyncio.get_running_loop() is caller_loop
        return res

    assert asyncio.run(_outer()) == [2, 3, 4]


def test_run_concurrent_propagates_contextvar_in_nested_loop():
    async def _read_ctx(_x):
        return CURRENT_LOGGER_VAR.get(None)

    async def _outer():
        token = CURRENT_LOGGER_VAR.set("op-logger-sentinel")
        try:
            return run_concurrent(_read_ctx, ["a", "b"], desc="ctx_test")
        finally:
            CURRENT_LOGGER_VAR.reset(token)

    assert asyncio.run(_outer()) == ["op-logger-sentinel", "op-logger-sentinel"]


def test_run_concurrent_consecutive_sync_calls_do_not_break_loop():
    async def _double(x):
        await asyncio.sleep(0)
        return x * 2

    assert run_concurrent(_double, [1, 2], desc="call1") == [2, 4]
    assert run_concurrent(_double, [3, 4], desc="call2") == [6, 8]
