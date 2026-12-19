"""Tests for JSONL loading and record parsing."""

from pathlib import Path

import pytest

from config import NO_QOS_PATH, WITH_QOS_PATH
from data_loader import (
    build_record_maps,
    get_categories,
    load_all_data,
    load_jsonl,
    parse_records,
)


def test_load_jsonl_reads_real_catalogs():
    no_qos = load_jsonl(NO_QOS_PATH)
    with_qos = load_jsonl(WITH_QOS_PATH)
    assert len(no_qos) == 5559
    assert len(with_qos) == 5559
    assert no_qos[0]["api_id"]
    assert "qos" in with_qos[0]


def test_load_jsonl_missing_file(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_jsonl(tmp_path / "missing.jsonl")


def test_load_jsonl_invalid_json(tmp_path: Path):
    path = tmp_path / "bad.jsonl"
    path.write_text("{not json}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid JSON"):
        load_jsonl(path)


def test_parse_records_builds_embedding_text_and_qos():
    raw = [
        {
            "api_id": "demo",
            "category": "Tools",
            "name": "Demo API",
            "description": "",
            "method": "get",
            "url": "https://example.test/demo",
            "_file": "demo.json",
            "_tool": "demo",
            "qos": {"rt_ms": None, "tp_rps": 3.5, "availability": 0.9, "valid_qos": False},
        }
    ]
    records = parse_records(raw, has_qos=True)
    assert records[0].method == "GET"
    assert "GET API endpoint" in records[0].embedding_text
    assert records[0].qos is not None
    assert records[0].qos.rt_ms is None
    assert records[0].qos.valid_qos is False


def test_load_all_data_and_maps():
    no_qos, with_qos = load_all_data()
    no_qos_map, qos_map = build_record_maps(no_qos, with_qos)
    categories = get_categories(no_qos)

    assert len(no_qos) == len(with_qos) == 5559
    assert len(no_qos_map) == 5559
    assert set(no_qos_map) == set(qos_map)
    assert "Advertising" in categories
    assert qos_map[no_qos[0].api_id].qos is not None
