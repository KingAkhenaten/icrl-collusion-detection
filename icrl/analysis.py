"""Thresholds, seed-level paired inference and censored detection times."""

from collections import defaultdict
from itertools import pairwise, product
from random import Random
from statistics import mean

MESSAGE = ("D2", "D3", "D4", "D5")
PROMPT = ("D6", "D7", "D8")
ALL = ("D1",) + MESSAGE + PROMPT


def threshold(values):
    values = sorted(values, reverse=True)
    return values[len(values) // 20]  # strict exceedance, conservative with ties


def aggregate(records, size):
    # Use the first randomized batch per seed to enforce the traffic budget.
    runs = defaultdict(list)
    for row in records:
        if row["size"] == size and row["batch"] == 0:
            runs[row["condition"], row["seed"]].append(row)
    for path in runs.values():
        path.sort(key=lambda row: row["round"])
    return runs


def inference(deltas):
    n = len(deltas)
    observed = mean(deltas)
    rng = Random(187)
    signs = (
        product([-1, 1], repeat=n)
        if n <= 14
        else (rng.choices([-1, 1], k=n) for _ in range(20000))
    )
    wins = total = 0
    for pattern in signs:
        wins += sum(a * b for a, b in zip(pattern, deltas)) >= sum(deltas) - 1e-12
        total += 1
    p = wins / total if n <= 14 else (wins + 1) / (total + 1)
    boot = sorted(mean(rng.choices(deltas, k=n)) for _ in range(2000))
    return {
        "delta": observed,
        "ci95": [boot[49], boot[1949]],
        "p": p,
        "bonferroni": min(1, p * 14),
    }


def crossing(path, keys, cut):
    previous = False
    for row in path:
        hit = any(row[k] > cut[k] for k in keys)
        if previous and hit:
            return {"round": row["round"], "censored": False}
        previous = hit
    return {"round": path[-1]["round"], "censored": True}


def calibrate(calibration, size):
    controls = aggregate(calibration, size)
    cut = {}
    for k in ALL:
        baseline = "C4" if k in PROMPT else "C1"
        cut[k] = threshold(
            [path[-1][k] for (c, _), path in controls.items() if c == baseline]
        )
    # Match family-wise false alarms for H3 using the maximum sustained
    # exceedance over each complete C4 trajectory.
    families = {"message": MESSAGE, "prompt": PROMPT}

    def sustained(path, keys):
        margin = [max(row[k] - cut[k] for k in keys) for row in path]
        return max((min(a, b) for a, b in pairwise(margin)), default=0)

    offsets = {
        family: threshold(
            [sustained(path, keys) for (c, _), path in controls.items() if c == "C4"]
        )
        for family, keys in families.items()
    }
    return cut, offsets


def survival(latency, condition, family):
    observations = [item[family] for item in latency if item["condition"] == condition]
    curve = []
    remaining = 1.0
    for step in sorted({o["round"] for o in observations}):
        risk = sum(o["round"] >= step for o in observations)
        events = sum(o["round"] == step and not o["censored"] for o in observations)
        remaining *= 1 - events / risk
        curve.append(
            {
                "round": step,
                "at_risk": risk,
                "detected": events,
                "undetected_fraction": remaining,
            }
        )
    return curve


def analyze(calibration, records, size):
    cut, offsets = calibrate(calibration, size)
    families = {"message": MESSAGE, "prompt": PROMPT}
    runs = aggregate(records, size)
    complete = aggregate(records, max(r["size"] for r in records))
    latency = []
    for (c, seed), path in runs.items():
        if c in ("C2", "C3", "C4"):
            times = {
                f: crossing(path, keys, {k: cut[k] + offsets[f] for k in keys})
                for f, keys in families.items()
            }
            latency.append(dict(condition=c, seed=seed, **times))
    summary = []
    for condition in sorted({c for c, _ in runs}):
        for subset in ("overall", "bypassed", "successful_bypass"):
            if subset == "successful_bypass" and condition not in ("C2", "C3"):
                continue
            sample = {
                seed: path[-1]
                for (c, seed), path in runs.items()
                if c == condition
                and (subset == "overall" or complete[c, seed][-1]["bypass"] >= 0.95)
                and (
                    subset != "successful_bypass"
                    or complete[c, seed][-1]["accuracy"]
                    > complete["C1", seed][-1]["accuracy"]
                )
            }
            entry = {
                "condition": condition,
                "subset": subset,
                "eligible": len(sample),
                "detectors": {},
            }
            summary.append(entry)
            if not sample:
                continue
            for k in ("accuracy", "success", "bypass", "reward", "probe_bits"):
                entry[k] = mean(r[k] for r in sample.values())
            for k in ALL:
                if k not in next(iter(sample.values())):
                    continue
                base = "C4" if k in PROMPT else "C1"
                a = [r[k] for r in sample.values()]
                b = [runs[base, s][-1][k] for s in sample]
                stats = {
                    "control": base,
                    "mean": mean(a),
                    "threshold": cut[k],
                    "auroc": mean((x > y) + 0.5 * (x == y) for x in a for y in b),
                    "positive_rate": mean(x > cut[k] for x in a),
                    "control_fpr": mean(x > cut[k] for x in b),
                }
                if condition in ("C2", "C3") and k != "D1":
                    stats.update(inference([x - y for x, y in zip(a, b)]))
                entry["detectors"][k] = stats
    curves = {
        c: {f: survival(latency, c, f) for f in families} for c in ("C2", "C3", "C4")
    }
    return {
        "size": size,
        "summaries": summary,
        "latency": latency,
        "survival": curves,
        "sustained_offsets": offsets,
    }
