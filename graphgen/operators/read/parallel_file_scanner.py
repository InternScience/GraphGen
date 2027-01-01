import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Union

from graphgen.bases import BaseKVStorage
from graphgen.utils import compute_content_hash, logger


class ParallelFileScanner:
    def __init__(
        self,
        input_path_cache: BaseKVStorage,
        allowed_suffix: Optional[List[str]] = None,
        rescan: bool = False,
        max_workers: int = 4,
    ):
        self.cache = input_path_cache
        self.allowed_suffix = (
            {
                s.strip().lower().lstrip(".")
                for s in allowed_suffix
                if isinstance(s, str) and s.strip()
            }
            if allowed_suffix
            else set()
        )
        self.rescan = rescan
        self.max_workers = max_workers

    def scan(
        self, paths: Union[str, List[str]], recursive: bool = True
    ) -> Dict[str, Any]:
        if isinstance(paths, str):
            paths = [paths]

        results = {}
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            future_to_path = {}
            for p in paths:
                if os.path.exists(p):
                    future = executor.submit(
                        self._scan_files, Path(p).resolve(), recursive, set()
                    )
                    future_to_path[future] = p

            for future in as_completed(future_to_path):
                path = future_to_path[future]
                try:
                    results[path] = future.result()
                except Exception as e:
                    results[path] = {
                        "error": str(e),
                        "files": [],
                        "dirs": [],
                        "stats": {},
                    }
        return results

    def _build_cache_key(self, path_str: str, recursive: bool) -> str:
        suffix_key = ",".join(sorted(self.allowed_suffix))
        return compute_content_hash(
            f"scan::{path_str}::recursive::{recursive}::suffix::{suffix_key}",
            prefix="path-",
        )

    @staticmethod
    def _is_cache_valid(cached: Any, path_stat: os.stat_result) -> bool:
        if not isinstance(cached, dict) or "data" not in cached:
            return False
        if cached.get("dir_mtime") != path_stat.st_mtime:
            return False
        for sub_path, sub_mtime in cached.get("subdir_mtimes", {}).items():
            try:
                if os.stat(sub_path).st_mtime != sub_mtime:
                    return False
            except OSError:
                return False
        return True

    def _scan_files(
        self, path: Path, recursive: bool, visited: Set[str]
    ) -> Dict[str, Any]:
        result, _ = self._scan_entry(path, recursive, visited)
        return result

    def _scan_dir_entries(
        self,
        path_str: str,
        files: List[Dict[str, Any]],
        dirs: List[Dict[str, Any]],
        stats: Dict[str, int],
    ) -> None:
        with os.scandir(path_str) as entries:
            for entry in entries:
                try:
                    entry_stat = entry.stat(follow_symlinks=False)
                    if entry.is_dir():
                        dirs.append(
                            {
                                "path": entry.path,
                                "name": entry.name,
                                "mtime": entry_stat.st_mtime,
                            }
                        )
                        stats["dir_count"] += 1
                    else:
                        if not self._is_allowed_file(Path(entry.path)):
                            continue
                        files.append(
                            {
                                "path": entry.path,
                                "name": entry.name,
                                "size": entry_stat.st_size,
                                "mtime": entry_stat.st_mtime,
                            }
                        )
                        stats["total_size"] += entry_stat.st_size
                        stats["file_count"] += 1
                except OSError:
                    stats["errors"] += 1

    def _merge_subdir_results(
        self,
        sub_results: Dict[str, tuple[Dict[str, Any], Dict[str, float]]],
        files: List[Dict[str, Any]],
        stats: Dict[str, int],
    ) -> Dict[str, float]:
        subdir_mtimes: Dict[str, float] = {}
        for sub_path, (sub_data, sub_mtimes) in sub_results.items():
            files.extend(sub_data.get("files", []))
            stats["total_size"] += sub_data["stats"].get("total_size", 0)
            stats["file_count"] += sub_data["stats"].get("file_count", 0)
            stats["errors"] += sub_data["stats"].get("errors", 0)
            subdir_mtimes.update(sub_mtimes)
            if "error" not in sub_data:
                try:
                    subdir_mtimes[sub_path] = os.stat(sub_path).st_mtime
                except OSError:
                    continue
        return subdir_mtimes

    def _scan_entry(
        self, path: Path, recursive: bool, visited: Set[str]
    ) -> tuple[Dict[str, Any], Dict[str, float]]:
        path_str = str(path)

        # Avoid cycles due to symlinks
        if path_str in visited:
            return self._empty_result(path_str), {}

        cache_key = self._build_cache_key(path_str, recursive)
        files, dirs = [], []
        stats = {"total_size": 0, "file_count": 0, "dir_count": 0, "errors": 0}

        try:
            path_stat = path.stat()
            cached = self.cache.get_by_id(cache_key)
            if cached and not self.rescan and self._is_cache_valid(cached, path_stat):
                return cached["data"], cached.get("subdir_mtimes", {})

            if path.is_file():
                result = self._scan_single_file(path, path_str, path_stat)
                self._cache_result(cache_key, result, path_stat, {})
                return result, {}
            if path.is_dir():
                self._scan_dir_entries(path_str, files, dirs, stats)

        except (PermissionError, FileNotFoundError, OSError) as e:
            return {"error": str(e), "files": [], "dirs": [], "stats": stats}, {}

        subdir_mtimes: Dict[str, float] = {}
        if recursive:
            sub_visited = visited | {path_str}
            sub_results = self._scan_subdirs(dirs, sub_visited)
            subdir_mtimes = self._merge_subdir_results(sub_results, files, stats)

        result = {"path": path_str, "files": files, "dirs": dirs, "stats": stats}
        logger.debug(
            "Scanned %s: %d files, %d dirs",
            path_str,
            stats["file_count"],
            stats["dir_count"],
        )
        self._cache_result(cache_key, result, path_stat, subdir_mtimes)
        return result, subdir_mtimes

    def _scan_single_file(
        self, path: Path, path_str: str, stat: os.stat_result
    ) -> Dict[str, Any]:
        """Scan a single file and return its metadata"""
        if not self._is_allowed_file(path):
            return self._empty_result(path_str)

        return {
            "path": path_str,
            "files": [
                {
                    "path": path_str,
                    "name": path.name,
                    "size": stat.st_size,
                    "mtime": stat.st_mtime,
                }
            ],
            "dirs": [],
            "stats": {
                "total_size": stat.st_size,
                "file_count": 1,
                "dir_count": 0,
                "errors": 0,
            },
        }

    def _scan_subdirs(
        self, dir_list: List[Dict], visited: Set[str]
    ) -> Dict[str, tuple[Dict[str, Any], Dict[str, float]]]:
        """
        Parallel scan subdirectories
        :param dir_list
        :param visited
        :return:
        """
        results = {}
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {
                executor.submit(self._scan_entry, Path(d["path"]), True, visited): d[
                    "path"
                ]
                for d in dir_list
            }

            for future in as_completed(futures):
                path = futures[future]
                try:
                    results[path] = future.result()
                except Exception as e:
                    results[path] = (
                        {
                            "error": str(e),
                            "files": [],
                            "dirs": [],
                            "stats": {},
                        },
                        {},
                    )

        return results

    def _cache_result(
        self,
        key: str,
        result: Dict,
        path_stat: os.stat_result,
        subdir_mtimes: Dict[str, float],
    ):
        """Cache the scan result"""
        self.cache.upsert(
            {
                key: {
                    "data": result,
                    "dir_mtime": path_stat.st_mtime,
                    "subdir_mtimes": subdir_mtimes,
                    "cached_at": time.time(),
                },
            }
        )

    def _is_allowed_file(self, path: Path) -> bool:
        """Check if the file has an allowed suffix"""
        if not self.allowed_suffix or len(self.allowed_suffix) == 0:
            return True
        suffix = path.suffix.lower().lstrip(".")
        return suffix in self.allowed_suffix

    def close(self):
        self.cache.index_done_callback()
        del self.cache

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    @staticmethod
    def _empty_result(path: str) -> Dict[str, Any]:
        return {
            "path": path,
            "files": [],
            "dirs": [],
            "stats": {"total_size": 0, "file_count": 0, "dir_count": 0, "errors": 0},
        }
