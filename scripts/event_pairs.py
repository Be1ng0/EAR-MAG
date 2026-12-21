"""Paired event-level analysis for one task per event, with deterministic case selection."""
import argparse
import json
import random
from pathlib import Path
from statistics import mean


def metrics(row):
    r = row["rating"]
    ec, es = r["consistency_score"], r["specificity_score"]
    return ec, es, int(min(ec, es) >= 2)


def pairs(delta):
    rng = random.Random(42)
    n = len(delta)
    dist = sorted(sum(rng.choices(delta, k=n)) / n for _ in range(10000))
    return {
        "delta": mean(delta),
        "interval": [dist[249], dist[9749]],
        "wins": sum(v > 0 for v in delta),
        "ties": delta.count(0),
        "losses": sum(v < 0 for v in delta),
    }


def choose(rows):
    def priority(r):
        ec, es, passed = metrics(r)
        return passed, ec + es, min(ec, es), r["sample_id"]

    ranked = sorted(rows, key=priority)
    picks = []
    for pattern in ((True, False), (False, True), (False, False)):
        for row in ranked:
            if tuple(v >= 2 for v in metrics(row)[:2]) == pattern:
                picks.append(row)
                break
    return [r["sample_id"] for r in (picks + [r for r in ranked if r not in picks])[:3]]


def analyze(report):
    if report["errors"] or report["mock"] or report["n_samples"] != report["n_events"]:
        raise ValueError("Require complete live results with one sample per event")
    methods = report["records"]
    ids = report["sample_ids"]
    scores = {}
    for method, rows in methods.items():
        by_id = {r["sample_id"]: metrics(r) for r in rows if r["status"] == "rated"}
        if set(ids) != set(by_id) or len(rows) != len(ids):
            raise ValueError(f"Incomplete or duplicate pairs for {method}")
        scores[method] = [by_id[sid] for sid in ids]
    ours = scores.pop("full_adaptive")
    comparison = {}
    for method, other in scores.items():
        comparison[method] = {
            name: pairs([a[i] - b[i] for a, b in zip(ours, other, strict=True)])
            for i, name in enumerate(("EC", "ES", "JSR"))
        }
    return {"cases": choose(methods["full_adaptive"]), "comparisons": comparison}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    path = parser.parse_args().report
    result = analyze(json.loads(path.read_text()))
    path.with_name("paired.json").write_text(json.dumps(result, indent=2))
    print(*result["cases"])
