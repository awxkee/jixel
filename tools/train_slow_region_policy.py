#!/usr/bin/env python3
"""Reproduce the fitted Slow region split from labeled stock search traces."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from sklearn.tree import DecisionTreeClassifier


def observations(paths):
    for path in paths:
        for row in json.loads(path.read_text(encoding="utf-8"))["tiles"]:
            run = row["runs"]["stock"]
            trace = dict(token.split("=", 1) for line in run["trace"] for token in line.split())
            if trace.get("plan") != "race" or "local_proxy" in trace or trace.get("glyph") != "true":
                continue
            yield {
                "split": row["split"],
                "family": row["family"],
                "coverage": float(trace["coverage"]),
                "loss": int(trace["split_bits"]) > int(trace["whole_bits"]),
                "whole_ms": float(trace["whole_ms"]),
                "encode_ms": run["encode_ms"],
            }


def summarize(rows, threshold):
    selected = [row for row in rows if float(np.float32(row["coverage"])) <= threshold]
    return {
        "races": len(rows),
        "selected": len(selected),
        "selected_sources": len({row["family"] for row in selected}),
        "larger": sum(row["loss"] for row in selected),
        "estimated_race_time_saved_percent": (
            100 * sum(row["whole_ms"] for row in selected) / sum(row["encode_ms"] for row in rows)
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", nargs="+", type=Path, help="JSON files with labeled region races")
    args = parser.parse_args()
    rows = list(observations(args.labels))
    train, validation = ([row for row in rows if row["split"] == split]
                         for split in ("train", "validation"))
    counts = Counter(row["family"] for row in train)
    model = DecisionTreeClassifier(max_depth=1, min_samples_leaf=3, random_state=42)
    model.fit([[row["coverage"]] for row in train], [row["loss"] for row in train],
              sample_weight=[1 / counts[row["family"]] for row in train])
    threshold = model.tree_.threshold[0]
    train_result = summarize(train, threshold)
    validation_result = summarize(validation, threshold)
    if (model.tree_.node_count != 3 or train_result["larger"] or validation_result["larger"]
            or train_result["selected_sources"] < 3 or validation_result["selected_sources"] < 2):
        raise ValueError("The refit failed the region selection criteria")
    print(json.dumps({"choose_split_at_or_below_coverage": threshold,
                      "train": train_result, "validation": validation_result}, indent=2))


if __name__ == "__main__":
    main()
