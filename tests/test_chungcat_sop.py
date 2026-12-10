"""Offline SOP tests, no API, no GPU."""
import json
from pathlib import Path

import pytest

from chungcat.sop import evaluate, prepare, read, write

FIXTURES = Path(__file__).resolve().parents[1] / "examples" / "chungcat"


def test_prepare(tmp_path):
    out = tmp_path / "data"
    prepare(FIXTURES / "reviewed.jsonl", FIXTURES / "gold.jsonl", out)
    assert len(read(out / "train.jsonl")) + len(read(out / "dev.jsonl")) == 4
    assert (out / "dataset_info.json").exists()


def test_reject_leakage(tmp_path):
    rows = read(FIXTURES / "reviewed.jsonl")
    rows[0]["group"] = "booking-weekend"
    source = tmp_path / "bad.jsonl"
    write(source, rows)
    with pytest.raises(ValueError, match="leakage"):
        prepare(source, FIXTURES / "gold.jsonl", tmp_path / "data")


def test_reject_missing_rights(tmp_path):
    rows = read(FIXTURES / "reviewed.jsonl")
    rows[0]["review"]["training_allowed"] = False
    source = tmp_path / "bad.jsonl"
    write(source, rows)
    with pytest.raises(ValueError, match="rights"):
        prepare(source, FIXTURES / "gold.jsonl", tmp_path / "data")


def test_gate_insufficient_sample(tmp_path):
    rows = read(FIXTURES / "gold.jsonl")
    p = tmp_path / "prediction.jsonl"
    write(p, [{"id": r["id"], "answer": r["expected"]} for r in rows])
    result = tmp_path / "result.json"
    assert not evaluate(FIXTURES / "gold.jsonl", p, p, result)
    assert not json.loads(result.read_text())["production_approved"]


def test_gate_regression(tmp_path):
    rows = read(FIXTURES / "gold.jsonl")
    b, c = tmp_path / "b.jsonl", tmp_path / "c.jsonl"
    write(b, [{"id": r["id"], "answer": r["expected"]} for r in rows])
    write(c, [{"id": r["id"], "answer": "WRONG"} for r in rows])
    assert not evaluate(FIXTURES / "gold.jsonl", b, c, tmp_path / "r.json", min_cases=1)
