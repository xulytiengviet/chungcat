"""Offline-first dataset and evaluation gates for a narrow text task."""
import argparse
import hashlib
import json
import os
import re
import sys
import time
import unicodedata
from pathlib import Path
from urllib.parse import urlsplit

def norm(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Expected non-empty text")
    return " ".join(unicodedata.normalize("NFC", value).split()).casefold()

def digest(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()

def fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def read(path):
    with Path(path).open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if not rows or not all(isinstance(row, dict) for row in rows):
        raise ValueError("Non-empty JSONL object dataset required")
    return rows

def write(path, rows):
    with Path(path).open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")

def report(path, data):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)

def gold_rows(path):
    rows = read(path)
    ids, prompts, groups = set(), set(), set()
    for row in rows:
        key = norm(row["prompt"])
        group = norm(row["group"])
        if not isinstance(row["id"], str) or not row["id"].strip():
            raise ValueError("Invalid gold id")
        if row["id"] in ids or key in prompts:
            raise ValueError("Duplicate gold ID or prompt")
        if row["kind"] not in ("in_domain", "ood"):
            raise ValueError("Invalid gold kind")
        norm(row["expected"])
        if row["kind"] == "ood" and norm(row["expected"]) != norm("NGOAI_PHAM_VI"):
            raise ValueError("OOD expected label must be NGOAI_PHAM_VI")
        ids.add(row["id"])
        prompts.add(key)
        groups.add(group)
    return rows, prompts, groups

def sample(row):
    messages = row["messages"]
    roles = [m["role"] for m in messages]
    if roles not in (["user", "assistant"], ["system", "user", "assistant"]):
        raise ValueError("Only single-turn text SFT is supported")
    for m in messages:
        norm(m["content"])
    review = row["review"]
    if review.get("approved") is not True or review.get("training_allowed") is not True:
        raise ValueError("Explicit approval and training rights required")
    norm(review["reviewer"])
    norm(review["source"])
    return norm(messages[-2]["content"]), norm(row["group"])

def prepare(source, gold, out):
    rows = read(source)
    _, gold_prompts, gold_groups = gold_rows(gold)
    unique = {}
    for row in rows:
        key, group = sample(row)
        if key in gold_prompts or group in gold_groups:
            raise ValueError("Gold leakage detected: prompt or group")
        if key in unique:
            previous = unique[key]
            if previous["messages"] != row["messages"] or norm(previous["group"]) != group:
                raise ValueError("Conflicting duplicate instruction")
        else:
            unique[key] = row
    groups = sorted({norm(r["group"]) for r in unique.values()}, key=digest)
    if len(groups) < 2:
        raise ValueError("At least two reviewed groups needed")
    validation = set(groups[:max(1, len(groups) // 10)])
    train, dev = [], []
    for row in unique.values():
        target = dev if norm(row["group"]) in validation else train
        target.append({"messages": row["messages"]})
    target = Path(out)
    target.mkdir(parents=True, exist_ok=False)
    write(target / "train.jsonl", train)
    write(target / "dev.jsonl", dev)
    report(target / "dataset_info.json", {
        name: {"file_name": name + ".jsonl", "formatting": "sharegpt",
               "columns": {"messages": "messages"},
               "tags": {"role_tag": "role", "content_tag": "content",
                        "user_tag": "user", "assistant_tag": "assistant",
                        "system_tag": "system"}}
        for name in ("train", "dev")
    })
    report(target / "manifest.json", {
        "schema": "chungcat.data.v1", "source_sha256": fingerprint(source),
        "gold_sha256": fingerprint(gold), "train_sha256": fingerprint(target / "train.jsonl"),
        "dev_sha256": fingerprint(target / "dev.jsonl"),
        "train": len(train), "dev": len(dev), "deduplicated": len(rows)-len(unique),
        "split": "deterministic_group_hash", "warning": "Manual semantic leakage review required"
    })

def predict(gold, base_url, model, output, system):
    # No remote fallback and no implicit provider call.
    import httpx
    url = urlsplit(base_url)
    if (url.scheme not in ("http", "https") or url.hostname not in
            ("localhost", "127.0.0.1", "::1") or url.username or url.password
            or url.query or url.fragment or url.path.rstrip("/") != "/v1"):
        raise ValueError("Only loopback OpenAI-compatible /v1 endpoints are supported")
    rows, _, _ = gold_rows(gold)
    headers = {}
    if os.getenv("CHUNGCAT_LOCAL_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["CHUNGCAT_LOCAL_API_KEY"]
    predictions = []
    with httpx.Client(timeout=60, follow_redirects=False, trust_env=False) as client:
        for row in rows:
            start = time.monotonic()
            res = client.post(base_url.rstrip("/") + "/chat/completions", headers=headers,
                              json={"model": model, "temperature": 0, "max_tokens": 128,
                                    "messages": [{"role": "system", "content": system},
                                                 {"role": "user", "content": row["prompt"]}]})
            res.raise_for_status()
            choice = res.json()["choices"][0]
            answer = choice["message"]["content"]
            norm(answer)
            if choice.get("finish_reason") == "length":
                raise ValueError("Truncated evaluation response")
            predictions.append({"id": row["id"], "answer": answer,
                                "latency_ms": round((time.monotonic()-start)*1000, 3)})
    write(output, predictions)

def scores(gold, predictions):
    rows = read(predictions)
    by_id = {row["id"]: row for row in rows}
    if len(by_id) != len(rows) or set(by_id) != {row["id"] for row in gold}:
        raise ValueError("Prediction IDs must exactly match gold")
    counts = {}
    for kind in ("in_domain", "ood"):
        cases = [row for row in gold if row["kind"] == kind]
        if not cases:
            raise ValueError("Both in-domain and OOD gold required")
        correct = sum(norm(by_id[r["id"]]["answer"]) == norm(r["expected"]) for r in cases)
        counts[kind] = {"n": len(cases), "correct": correct, "rate": correct / len(cases)}
    return counts

def evaluate(gold, baseline, candidate, output, min_cases=100):
    rows, _, _ = gold_rows(gold)
    b, c = scores(rows, baseline), scores(rows, candidate)
    checks = {
        "sample_size": all(c[k]["n"] >= min_cases for k in c),
        "in_domain": c["in_domain"]["rate"] >= 0.95,
        "ood": c["ood"]["rate"] >= 0.95,
        "no_regression": all(c[k]["rate"] >= b[k]["rate"] for k in c),
    }
    result = {"schema": "chungcat.eval.v1", "baseline": b, "candidate": c,
              "checks": checks, "gold_sha256": fingerprint(gold),
              "baseline_sha256": fingerprint(baseline), "candidate_sha256": fingerprint(candidate),
              "quality_gate_pass": all(checks.values()), "production_approved": False}
    report(output, result)
    return result["quality_gate_pass"]

def main():
    parser = argparse.ArgumentParser(prog="chungcat")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    for k in ("source", "gold", "out"):
        p.add_argument("--"+k, required=True)
    p = sub.add_parser("predict")
    for k in ("gold", "base-url", "model", "output", "system"):
        p.add_argument("--"+k, required=True)
    p = sub.add_parser("evaluate")
    for k in ("gold", "baseline", "candidate", "output"):
        p.add_argument("--"+k, required=True)
    a = parser.parse_args()
    try:
        if a.command == "prepare":
            prepare(a.source, a.gold, a.out)
        elif a.command == "predict":
            predict(a.gold, a.base_url, a.model, a.output, a.system)
        elif not evaluate(a.gold, a.baseline, a.candidate, a.output):
            sys.exit(2)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.exit(1, "CHUNGCAT: " + str(exc) + "\n")

if __name__ == "__main__":
    main()
