import os
from dataclasses import dataclass

from graphgen.bases.base_storage import BaseKVStorage, T
from graphgen.utils import load_json, write_json


@dataclass
class JsonKVStorage(BaseKVStorage):
    _data: dict[str, dict] = None

    def __post_init__(self):
        self._file_name = os.path.join(self.working_dir, f"{self.namespace}.json")
        self._data = load_json(self._file_name) or {}
        print(f"Load KV {self.namespace} with {len(self._data)} data")

    @property
    def data(self):
        return self._data

    def all_keys(self) -> list[str]:
        return list(self._data.keys())

    def index_done_callback(self):
        write_json(self._data, self._file_name)

    def get_by_id(self, id):
        return self._data.get(id, None)

    def get_by_ids(self, ids, fields=None) -> list:
        data = self._data
        if fields is None:
            return list(map(data.get, ids))

        field_keys = tuple(dict.fromkeys(fields))
        if not field_keys:
            return [{} if data.get(i) is not None else None for i in ids]

        if not isinstance(ids, (list, tuple)):
            ids = list(ids)

        if len(field_keys) == 1:
            k0 = field_keys[0]
            try:
                return [
                    {k0: row[k0]} if (row := data.get(i)) is not None else None
                    for i in ids
                ]
            except KeyError:
                return [
                    (
                        {k0: row[k0]}
                        if (row := data.get(i)) is not None and k0 in row
                        else ({} if row is not None else None)
                    )
                    for i in ids
                ]

        try:
            return [
                {k: row[k] for k in field_keys}
                if (row := data.get(i)) is not None
                else None
                for i in ids
            ]
        except KeyError:
            field_set = set(field_keys)
            n_fields = len(field_keys)
            return [
                (
                    None
                    if (row := data.get(i)) is None
                    else (
                        {k: row[k] for k in field_keys if k in row}
                        if n_fields < len(row)
                        else {k: v for k, v in row.items() if k in field_set}
                    )
                )
                for i in ids
            ]

    def get_all(self) -> dict[str, dict]:
        return self._data

    def filter_keys(self, data: list[str]) -> set[str]:
        return {s for s in data if s not in self._data}

    def upsert(self, data: dict):
        if not data:
            return {}
        current = self._data
        left_data = {k: v for k, v in data.items() if k not in current}
        if left_data:
            current.update(left_data)
        return left_data

    def update(self, data: dict[str, T]):
        current = self._data
        for k, v in data.items():
            current[k] = v

    def delete(self, ids: list[str]):
        current = self._data
        for _id in ids:
            current.pop(_id, None)

    def drop(self):
        if self._data:
            self._data.clear()

    def reload(self):
        self._data = load_json(self._file_name) or {}
        print(f"Reload KV {self.namespace} with {len(self._data)} data")
