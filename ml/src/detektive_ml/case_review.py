"""Retrospective, fixed-capacity investigations. Labels are used after grouping."""

import argparse
import json
from pathlib import Path

import numpy as np

from detektive_ml.models.history_experiment import attempt_ids, daily_picks, digest
from detektive_ml.models.signals import read, split


def group(rows, selected, gap=3600):
    """Link selected payments sharing either endpoint within a day and gap.

    The most recent selected payment per account suffices. Any earlier
    neighbour within the interval is already connected through that one.
    """
    if gap < 0 or len(selected) != len(set(selected)):
        raise ValueError("invalid interval or duplicate selection")
    parent = {}

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    latest = {}
    for i in sorted(selected, key=lambda j: (rows[j]["ts"], rows[j]["tx"])):
        parent[i] = i
        ts = int(rows[i]["ts"])
        for account in {int(rows[i]["src"]), int(rows[i]["dst"])}:
            prior = latest.get(account)
            if prior is not None:
                t = int(rows[prior]["ts"])
                if ts - t <= gap and ts // 86400 == t // 86400:
                    parent[root(prior)] = root(i)
            latest[account] = i
    groups = {}
    for i in parent:
        groups.setdefault(root(i), []).append(i)
    return list(groups.values())


def queue(rows, scores, budget=100):
    if len(rows) != len(scores) or not np.isfinite(scores).all() or budget <= 0:
        raise ValueError("invalid scores or capacity")
    picked = daily_picks(rows["ts"] // 86400, rows["tx"], scores, budget)
    groups = group(rows, picked)
    return sorted(groups, key=lambda ids: (
        int(rows[ids[0]]["ts"]) // 86400, -float(scores[ids].max()), int(rows[ids[0]]["tx"])
    ))


def measure(rows, groups, attempts):
    ids = [i for case in groups for i in case]
    if not ids:
        raise ValueError("empty review queue")
    positives = int(rows["y"][ids].sum())
    hit_cases = sum(int(rows["y"][case].any()) for case in groups)
    stats = dict(payments=len(ids), hits=positives, cases=len(groups), positive_cases=hit_cases,
                 largest_case=max(map(len, groups)), payment_precision=positives/len(ids),
                 payment_recall=positives/max(1, int(rows["y"].sum())),
                 positive_case_fraction=hit_cases/len(groups),
                 non_ach_hits=int(((rows["ach"][ids] == 0) & (rows["y"][ids] == 1)).sum()))
    if attempts is not None:
        touched = [set(attempts[case]) - {0} for case in groups]
        union = set().union(*touched)
        stats.update(listed_attempts=len(set(attempts) - {0}), reached=len(union),
                     merged_attempt_cases=sum(len(s) > 1 for s in touched),
                     repeat_attempt_links=sum(map(len, touched)) - len(union),
                     unlisted_hits=int(rows["y"][ids][attempts[ids] == 0].sum()))
    return stats


def export_queue(path, rows, groups, scores):
    # Local investigation data only. Keep labels and pattern memberships out.
    with path.open("x", encoding="utf-8") as f:
        for case in groups:
            members = [dict(tx_id=int(rows[i]["tx"]), time=int(rows[i]["ts"]),
                            src=int(rows[i]["src"]), dst=int(rows[i]["dst"]), score=float(scores[i]))
                       for i in case]
            print(json.dumps(dict(case_id=members[0]["tx_id"], score=float(scores[case].max()),
                                  payments=members), allow_nan=False), file=f)


def run(root, results, raw, output, queues=None, targets=("hi", "li", "saml")):
    report = dict(locks={}, trials={}, cases={}, input_sha256={}, scores_sha256={},
                  payments_per_day=100, max_link_seconds=3600)
    if queues:
        queues.mkdir(parents=True, exist_ok=False)
    for target in targets:
        folder = root / target
        rows, _ = read(folder)
        _, b, c = split(rows)
        test = rows[b:c]
        matrix = digest(folder / "events.bin")
        labels = None
        if target == "saml":
            report["input_sha256"]["SAML-D.csv"] = digest(raw / "SAML-D.csv")
        else:
            prefix = target.upper() + "-Small_"
            for suffix in ("Trans.csv", "Patterns.txt"):
                report["input_sha256"][prefix+suffix] = digest(raw / (prefix+suffix))
            labels = attempt_ids(raw / (prefix+"Trans.csv"), raw / (prefix+"Patterns.txt"), test["tx"])
            if np.any((labels > 0) & (test["y"] == 0)):
                raise ValueError("pattern labels misaligned")
        for source in (("hi", "saml") if target == "saml" else ("hi", "paired")):
            directory = results / source
            evaluation = json.loads((directory / f"{target}.json").read_text())
            if matrix != evaluation["matrix"] or len(test) != evaluation["test_rows"]:
                raise ValueError("score matrix mismatch")
            lock = json.loads((directory / "locked.json").read_text())
            report["trials"][f"{source}-{target}"] = evaluation
            report["locks"][source] = lock
            for model, stats in evaluation["models"].items():
                key = f"{source}-{target}-{model}"
                score_path = directory / f"{target}-{model}.npy"
                report["scores_sha256"][key] = digest(score_path)
                scores = np.load(score_path)
                passed = scores >= lock["models"][model]["threshold"]
                if int(passed.sum()) != stats["alerts"] or int(test["y"][passed].sum()) != stats["tp"]:
                    raise ValueError("scores disagree with trial results")
                cases = queue(test, scores)
                report["cases"][key] = measure(test, cases, labels)
                if queues:
                    export_queue(queues / (key + ".jsonl"), test, cases, scores)
                print(key, report["cases"][key]["cases"], report["cases"][key]["hits"], flush=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "results", "raw", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--queues", type=Path)
    parser.add_argument("--targets", nargs="+", choices=["hi", "li", "saml"], default=["hi", "li", "saml"])
    run(**vars(parser.parse_args()))
