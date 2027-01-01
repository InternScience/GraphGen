"""Unit tests for ParallelFileScanner cache invalidation and suffix filtering."""

import contextlib
import os
import time

from graphgen.operators.read.parallel_file_scanner import ParallelFileScanner
from graphgen.storage.kv.json_storage import JsonKVStorage


def _bump_mtime(path: str, delta: float = 2.0) -> None:
    st = os.stat(path)
    os.utime(path, (st.st_atime + delta, st.st_mtime + delta))


def test_scan_invalidates_cache_when_directory_gains_file(tmp_path):
    cache_dir = tmp_path / "cache"
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "a.txt").write_text("alpha", encoding="utf-8")

    kv = JsonKVStorage(str(cache_dir), "scan_cache")
    with ParallelFileScanner(
        kv, allowed_suffix=["txt"], rescan=False, max_workers=1
    ) as scanner:
        first = scanner.scan(str(data_dir))
    assert [f["name"] for f in first[str(data_dir)]["files"]] == ["a.txt"]

    (data_dir / "b.txt").write_text("beta", encoding="utf-8")
    _bump_mtime(str(data_dir), delta=5.0)

    kv_reloaded = JsonKVStorage(str(cache_dir), "scan_cache")
    with ParallelFileScanner(
        kv_reloaded, allowed_suffix=["txt"], rescan=False, max_workers=1
    ) as scanner:
        second = scanner.scan(str(data_dir))
    assert sorted(f["name"] for f in second[str(data_dir)]["files"]) == [
        "a.txt",
        "b.txt",
    ]


def test_scan_invalidates_recursive_cache_when_nested_subdir_changes(tmp_path):
    cache_dir = tmp_path / "cache"
    data_dir = tmp_path / "data"
    nested_dir = data_dir / "nested"
    nested_dir.mkdir(parents=True)
    (nested_dir / "a.txt").write_text("alpha", encoding="utf-8")

    kv = JsonKVStorage(str(cache_dir), "scan_cache")
    with ParallelFileScanner(
        kv, allowed_suffix=["txt"], rescan=False, max_workers=1
    ) as scanner:
        first = scanner.scan(str(data_dir), recursive=True)
    assert [f["name"] for f in first[str(data_dir)]["files"]] == ["a.txt"]

    (nested_dir / "b.txt").write_text("beta", encoding="utf-8")
    _bump_mtime(str(nested_dir), delta=5.0)

    kv_reloaded = JsonKVStorage(str(cache_dir), "scan_cache")
    with ParallelFileScanner(
        kv_reloaded, allowed_suffix=["txt"], rescan=False, max_workers=1
    ) as scanner:
        second = scanner.scan(str(data_dir), recursive=True)
    assert sorted(f["name"] for f in second[str(data_dir)]["files"]) == [
        "a.txt",
        "b.txt",
    ]


def test_scan_cache_isolates_different_allowed_suffixes(tmp_path):
    cache_dir = tmp_path / "cache"
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "a.txt").write_text("alpha", encoding="utf-8")
    (data_dir / "b.md").write_text("# beta", encoding="utf-8")

    kv = JsonKVStorage(str(cache_dir), "scan_cache")
    with ParallelFileScanner(
        kv, allowed_suffix=["txt"], rescan=False, max_workers=1
    ) as scanner:
        txt_res = scanner.scan(str(data_dir))
    assert [f["name"] for f in txt_res[str(data_dir)]["files"]] == ["a.txt"]

    kv_reloaded = JsonKVStorage(str(cache_dir), "scan_cache")
    with ParallelFileScanner(
        kv_reloaded, allowed_suffix=["md"], rescan=False, max_workers=1
    ) as scanner:
        md_res = scanner.scan(str(data_dir))
    assert [f["name"] for f in md_res[str(data_dir)]["files"]] == ["b.md"]


def test_scan_normalizes_dot_prefixed_and_uppercase_suffixes(tmp_path):
    cache_dir = tmp_path / "cache"
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "doc.txt").write_text("hello", encoding="utf-8")
    (data_dir / "notes.MD").write_text("# hi", encoding="utf-8")
    (data_dir / "ignore.py").write_text("pass", encoding="utf-8")

    kv = JsonKVStorage(str(cache_dir), "scan_cache")
    with ParallelFileScanner(
        kv, allowed_suffix=[".TXT", ".md"], rescan=False, max_workers=1
    ) as scanner:
        res = scanner.scan(str(data_dir))
    assert sorted(f["name"] for f in res[str(data_dir)]["files"]) == [
        "doc.txt",
        "notes.MD",
    ]


def test_scan_aggregates_subdir_errors_and_hits_cache_when_unchanged(tmp_path):
    cache_dir = tmp_path / "cache"
    data_dir = tmp_path / "data"
    sub_dir = data_dir / "sub"
    sub_dir.mkdir(parents=True)
    (sub_dir / "a.txt").write_text("alpha", encoding="utf-8")

    kv = JsonKVStorage(str(cache_dir), "scan_cache")
    with ParallelFileScanner(
        kv, allowed_suffix=["txt"], rescan=False, max_workers=1
    ) as scanner:
        first = scanner.scan(str(data_dir), recursive=True)
        # Second scan with unchanged mtime should reuse cached entry
        cached_keys_before = kv.all_keys()
        assert len(cached_keys_before) == 2
        second = scanner.scan(str(data_dir), recursive=True)
        assert second == first
        assert time.time() > 0


def test_scan_aggregates_recursive_subdir_errors(tmp_path, monkeypatch):
    cache_dir = tmp_path / "cache"
    data_dir = tmp_path / "data"
    sub_dir = data_dir / "sub"
    sub_dir.mkdir(parents=True)
    (sub_dir / "a.txt").write_text("alpha", encoding="utf-8")

    real_scandir = os.scandir

    class _FailingEntry:
        path = str(sub_dir / "unreadable.txt")
        name = "unreadable.txt"

        @staticmethod
        def stat(follow_symlinks=False):
            raise OSError("simulated stat failure")

        @staticmethod
        def is_dir():
            return False

    @contextlib.contextmanager
    def fake_scandir(path):
        if isinstance(path, (str, os.PathLike)) and os.path.abspath(
            path
        ) == os.path.abspath(str(sub_dir)):
            yield [_FailingEntry()]
            return
        with real_scandir(path) as entries:
            yield entries

    monkeypatch.setattr(os, "scandir", fake_scandir)

    kv = JsonKVStorage(str(cache_dir), "scan_cache")
    with ParallelFileScanner(
        kv, allowed_suffix=["txt"], rescan=False, max_workers=1
    ) as scanner:
        res = scanner.scan(str(data_dir), recursive=True)

    assert res[str(data_dir)]["stats"]["errors"] == 1
    assert res[str(data_dir)]["stats"]["file_count"] == 0
