import html
import json
import os
import re
import tempfile
from typing import Any, Optional

try:
    import orjson
except ImportError:  # pragma: no cover - stdlib json fallback
    orjson = None

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]")


def pack_history_conversations(*args: str):
    roles = ["user", "assistant"]
    return [
        {"role": roles[i % 2], "content": content} for i, content in enumerate(args)
    ]


def split_string_by_multi_markers(content: str, markers: list[str]) -> list[str]:
    """Split a string by multiple markers"""
    if not markers:
        return [content]
    results = re.split("|".join(re.escape(marker) for marker in markers), content)
    return [r.strip() for r in results if r.strip()]


# Refer the utils functions of the official GraphRAG implementation:
# https://github.com/microsoft/graphrag
def clean_str(input: Any) -> str:
    """Clean an input string by removing HTML escapes, control characters, and other unwanted characters."""
    # If we get non-string input, just give it back
    if not isinstance(input, str):
        return input

    result = html.unescape(input.strip())
    # https://stackoverflow.com/questions/4324790/removing-control-characters-from-a-string-in-python
    result = _CONTROL_CHARS_RE.sub("", result)
    result = result.strip('"').strip("'")
    return result


async def handle_single_entity_extraction(
    record_attributes: list[str],
    chunk_key: str,
):
    if len(record_attributes) < 4 or record_attributes[0] != '"entity"':
        return None
    # add this record as a node in the G
    entity_name = clean_str(record_attributes[1].upper())
    if not entity_name.strip():
        return None
    entity_type = clean_str(record_attributes[2].upper())
    entity_description = clean_str(record_attributes[3])
    entity_source_id = chunk_key
    return {
        "entity_name": entity_name,
        "entity_type": entity_type,
        "description": entity_description,
        "source_id": entity_source_id,
    }


def is_float_regex(value):
    return bool(re.match(r"^[-+]?[0-9]*\.?[0-9]+$", value))


async def handle_single_relationship_extraction(
    record_attributes: list[str],
    chunk_key: str,
):
    if len(record_attributes) < 4 or record_attributes[0] != '"relationship"':
        return None
    # add this record as edge
    source = clean_str(record_attributes[1].upper())
    target = clean_str(record_attributes[2].upper())
    edge_description = clean_str(record_attributes[3])

    edge_source_id = chunk_key
    return {
        "src_id": source,
        "tgt_id": target,
        "description": edge_description,
        "source_id": edge_source_id,
    }


def load_json(file_name):
    if not os.path.exists(file_name):
        return None
    if orjson is not None:
        with open(file_name, "rb") as f:
            raw = f.read()
        try:
            return orjson.loads(raw)
        except orjson.JSONDecodeError:
            return json.loads(raw.decode("utf-8-sig"))
    with open(file_name, encoding="utf-8") as f:
        return json.load(f)


def _serialize_json(json_obj: Any, indent: Optional[int] = None) -> bytes:
    if orjson is not None and indent in (None, 2):
        option = 0
        if indent == 2:
            option |= orjson.OPT_INDENT_2
        try:
            return orjson.dumps(json_obj, option=option)
        except (TypeError, orjson.JSONEncodeError):
            try:
                return orjson.dumps(json_obj, option=option | orjson.OPT_NON_STR_KEYS)
            except (TypeError, orjson.JSONEncodeError):
                pass
    return json.dumps(json_obj, indent=indent, ensure_ascii=False).encode("utf-8")


def write_json(
    json_obj: Any,
    file_name: str,
    *,
    indent: Optional[int] = None,
    fsync: bool = True,
) -> None:
    abs_path = os.path.abspath(file_name)
    parent = os.path.dirname(abs_path)
    if parent:
        os.makedirs(parent, exist_ok=True)

    payload = _serialize_json(json_obj, indent=indent)
    base_name = os.path.basename(abs_path) or "json"
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=parent,
            prefix=f".{base_name}.",
            suffix=".tmp",
            delete=False,
        ) as f:
            tmp_path = f.name
            f.write(payload)
            f.flush()
            if fsync:
                os.fsync(f.fileno())
        os.replace(tmp_path, abs_path)
        tmp_path = None
    finally:
        if tmp_path is not None and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
