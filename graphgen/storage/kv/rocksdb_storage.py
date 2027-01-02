import logging
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Set

# rocksdict is a lightweight C wrapper around RocksDB for Python, pylint may not recognize it
# pylint: disable=no-name-in-module
from rocksdict import Rdict, WriteBatch

from graphgen.bases.base_storage import BaseKVStorage

logger = logging.getLogger(__name__)


@dataclass
class RocksDBKVStorage(BaseKVStorage):
    _db: Rdict = None
    _db_path: str = None

    def __post_init__(self):
        self._db_path = os.path.join(self.working_dir, f"{self.namespace}.db")
        self._db = Rdict(self._db_path)
        logger.debug(
            "RocksDBKVStorage initialized for namespace '%s' at '%s'",
            self.namespace,
            self._db_path,
        )

    @property
    def data(self):
        return self._db

    def all_keys(self) -> List[str]:
        return list(self._db.keys())

    def index_done_callback(self):
        self._db.flush()
        logger.debug("RocksDB flushed for %s", self.namespace)

    def get_by_id(self, id: str) -> Any:
        return self._db.get(id, None)

    def get_by_ids(self, ids: List[str], fields: List[str] = None) -> List[Any]:
        get_item = self._db.get
        if fields is None:
            return [get_item(index, None) for index in ids]

        fields_set = set(fields)
        result = []
        for index in ids:
            item = get_item(index, None)
            if item is None:
                result.append(None)
            else:
                result.append({k: item[k] for k in fields_set if k in item})
        return result

    def get_all(self) -> Dict[str, Dict]:
        return dict(self._db)

    def filter_keys(self, data: List[str]) -> Set[str]:
        return {s for s in data if s not in self._db}

    def upsert(self, data: Dict[str, Any]):
        if not data:
            return {}
        left_data = {}
        batch = WriteBatch()
        for k, v in data.items():
            if k not in self._db:
                left_data[k] = v
                batch[k] = v

        if left_data:
            self._db.write(batch)

        return left_data

    def update(self, data: Dict[str, Any]):
        if not data:
            return
        batch = WriteBatch()
        for k, v in data.items():
            batch[k] = v
        self._db.write(batch)

    def delete(self, ids: List[str]):
        if not ids:
            return
        batch = WriteBatch()
        for _id in ids:
            batch.delete(_id)
        self._db.write(batch)

    def drop(self):
        self._db.close()
        Rdict.destroy(self._db_path)
        self._db = Rdict(self._db_path)
        print(f"Dropped RocksDB {self.namespace}")

    def close(self):
        if self._db:
            self._db.close()

    def reload(self):
        """For databases that need reloading, RocksDB auto-manages this."""
