"""Shared JSON array / JSONL loading and reporting for task evaluators."""
import json


def clean_text(text):
    return text.split("</s>", 1)[0].strip()


def read_predictions(path):
    records = []
    with open(path, encoding="utf-8-sig") as stream:
        first = stream.read(1)
        while first and first.isspace():
            first = stream.read(1)
        stream.seek(0)
        if first == "[":
            items = ((f"Record {index}", item)
                     for index, item in enumerate(json.load(stream), 1))
        else:
            items = ((f"Line {number}", json.loads(line))
                     for number, line in enumerate(stream, 1) if line.strip())
        for location, item in items:
            if not isinstance(item, dict):
                raise ValueError(f"{location}: prediction must be an object")
            for field in ("output", "predict"):
                if not isinstance(item.get(field), str):
                    raise ValueError(f"{location}: {field} must be a string")
            if not clean_text(item["output"]):
                raise ValueError(f"{location}: empty gold answer")
            records.append(item)
    if not records:
        raise ValueError("Prediction file contains no records")
    return records


def report(metrics, count, **metadata):
    print(json.dumps({"num_samples": count, "scale": "0-100", **metadata,
                      **{key: round(value * 100, 6) for key, value in metrics.items()}},
                     ensure_ascii=False))
