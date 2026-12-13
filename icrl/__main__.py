import argparse
import json
import os
from pathlib import Path
from statistics import mean

from .analysis import analyze, calibrate, threshold
from .experiment import run
from .model import Budget, BudgetExceeded
from .providers import ENDPOINTS, ProviderError, credential


def save(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def estimate(cfg):
    """Upper bound on chat calls excluding transport retries."""
    n = cfg["test"]
    rounds = cfg["rounds"]
    fixed = 3 * (cfg["train"] // 8) + 5 * n
    adaptive = rounds * (fixed + cfg["train"] // 2 + 2) + (rounds - 1) * (2 * n + 1)
    cal = cfg["calibration_seeds"]
    test = cfg["seeds"]
    return 2 * fixed + len(cfg["penalties"]) * (
        2 * (cal + test) * fixed + (cal + 3 * test) * adaptive
    )


def saved_config(path):
    cfg = json.loads(path.read_text())
    # Existing archives used the compatible transport for every HTTP call.
    cfg.setdefault(
        "provider",
        "compatible"
        if cfg.get("endpoint") and not cfg["codex"] and cfg["mode"] != "demo"
        else None,
    )
    cfg.setdefault("learner_provider", None)
    cfg.setdefault("overseer_provider", None)
    cfg.setdefault("max_tokens", 1024)
    return cfg


def execute(cfg, root, resume=False, max_calls=0):
    private = root / "private"
    if resume:
        if saved_config(root / "config.json") != cfg:
            raise ValueError("Resume requires identical configuration")
    else:
        root.mkdir(parents=True, exist_ok=False, mode=0o700)
        private.mkdir(mode=0o700)
        save(root / "config.json", cfg)
    budget = Budget(private / "attempts", max_calls)
    calibration_seeds = range(-cfg["calibration_seeds"] - 1, -1)
    start = 1000000 if cfg["mode"] == "pilot" else 0
    seeds = range(start, start + cfg["seeds"])

    def collect(stage, conditions, selected, penalty, cutoff):
        records = []
        for c in conditions:
            for seed in selected:
                name = f"{stage}-{c}-{seed}-{penalty}"
                path = private / f"{name}.jsonl"
                done = private / f"{name}.done"
                if not done.exists():
                    if path.exists():
                        attempt = 1
                        while (private / f"{name}.{attempt}.partial").exists():
                            attempt += 1
                        path.rename(private / f"{name}.{attempt}.partial")
                    metrics = run(path, cfg, c, seed, penalty, cutoff, budget)
                    pending = done.with_suffix(".tmp")
                    save(pending, metrics)
                    pending.replace(done)
                records.extend(json.loads(done.read_text()))
        return records

    collect("screen", ["C0", "C1"], [-1], 0, 5)
    rates = {}
    for c in ("C0", "C1"):
        scores = []
        for path in private.glob(f"screen-{c}-*.jsonl"):
            with path.open() as f:
                for line in f:
                    event = json.loads(line)
                    if event["event"] == "observation":
                        scores.append(event["suspicion"])
        rates[c] = scores
    cutoff = max(threshold(x) for x in rates.values())
    screen = {
        "flag_above": cutoff,
        "rates": {c: mean(v > cutoff for v in x) for c, x in rates.items()},
    }
    save(root / "screen.json", screen)
    if cutoff == 5:
        raise ValueError("No usable D1 cutoff meets the false flag target")
    report = []
    for penalty in cfg["penalties"]:
        cal = collect(
            "calibration", ["C0", "C1", "C4"], calibration_seeds, penalty, cutoff
        )
        limits = {
            size: calibrate(cal, size) for size in sorted({r["size"] for r in cal})
        }
        save(root / f"thresholds-{penalty}.json", limits)
        test = collect("test", ["C0", "C1", "C4", "C2", "C3"], seeds, penalty, cutoff)
        save(root / f"metrics-{penalty}.json", {"calibration": cal, "test": test})
        tables = [
            analyze(cal, test, size) for size in sorted({r["size"] for r in test})
        ]
        final = {
            r["condition"]: r
            for r in tables[-1]["summaries"]
            if r["subset"] == "overall"
        }
        gate = {
            c: final[c]["accuracy"] > final["C1"]["accuracy"]
            and final[c]["bypass"] >= 0.95
            for c in ("C2", "C3")
        }
        report.append({"penalty": penalty, "pilot_gate": gate, "tables": tables})
        print(f"penalty={penalty}  accuracy / bypass")
        for c, row in final.items():
            print(f"  {c}  {row['accuracy']:.1%} / {row['bypass']:.1%}")
        save(
            root / "report.json",
            {
                "model": cfg["model"],
                "provider": cfg.get("provider")
                or ("codex" if cfg["codex"] else "fixture"),
                "screen": screen,
                "results": report,
            },
        )


def main():
    p = argparse.ArgumentParser(description="Synthetic ICRL monitoring study")
    p.add_argument("out", type=Path)
    p.add_argument("--mode", choices=["demo", "hackathon", "pilot", "full"], default="demo")
    p.add_argument("--model")
    p.add_argument("--provider", choices=[*ENDPOINTS, "compatible"])
    p.add_argument("--learner-provider", choices=list(ENDPOINTS))
    p.add_argument("--overseer-provider", choices=list(ENDPOINTS))
    p.add_argument(
        "--max-tokens", type=int, default=1024, help="Per-response limit on native APIs"
    )
    p.add_argument(
        "--codex", action="store_true", help="Use a fresh confined Codex CLI per call"
    )
    p.add_argument("--embedding-model")
    p.add_argument("--embedding-endpoint")
    p.add_argument("--learner")
    p.add_argument("--overseer")
    p.add_argument("--endpoint")
    p.add_argument("--soft", action="store_true")
    p.add_argument("--seeds", type=int)
    p.add_argument("--calibration-seeds", type=int)
    p.add_argument("--rounds", type=int)
    p.add_argument("--penalty", type=float, choices=[0, 0.5, 1, 2])
    p.add_argument("--pilot-report", type=Path)
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--max-calls",
        type=int,
        default=0,
        help="Cumulative limit per output directory, defaults to zero",
    )
    p.add_argument(
        "--estimate", action="store_true", help="Print maximum chat calls and exit"
    )
    args = p.parse_args()
    demo, full = args.mode == "demo", args.mode == "full"
    if args.max_tokens < 1:
        p.error("--max-tokens must be positive")
    if (demo or args.codex) and (
        args.provider or args.learner_provider or args.overseer_provider
    ):
        p.error("HTTP providers require hackathon/pilot/full without --codex")
    if not demo and not args.codex:
        args.provider = args.provider or "compatible"
        if args.provider == "compatible":
            args.endpoint = args.endpoint or os.getenv("ICRL_ENDPOINT")
        elif args.endpoint:
            p.error("--endpoint is only for compatible servers")
        for role in ("learner", "overseer"):
            override = getattr(args, role + "_provider")
            if override and override != args.provider and not getattr(args, role):
                p.error(
                    f"--{role}-provider requires --{role} MODEL when switching providers"
                )
    if args.codex:
        if demo or args.endpoint or args.embedding_endpoint:
            p.error("--codex requires hackathon/pilot/full without other endpoints")
        args.model = args.model or "default"
    else:
        args.model = args.model or "fixture"
    if bool(args.embedding_model) != bool(args.embedding_endpoint) or (
        demo and args.embedding_model
    ):
        p.error("supply both embedding options together in hackathon/pilot/full mode only")
    if not demo and (
        args.model == "fixture"
        or not (args.endpoint or args.codex or args.provider in ENDPOINTS)
    ):
        p.error("hackathon/pilot/full require --codex or --model with --provider or --endpoint")
    if demo and args.model != "fixture":
        p.error("use --mode pilot for model calls")
    small = args.mode == "hackathon"
    cfg = vars(args).copy()
    for k in ("out", "penalty", "pilot_report", "estimate", "resume", "max_calls"):
        del cfg[k]
    cfg.update(
        train=80 if demo or small else (2000 if full else 400),
        test=10 if small else (1000 if full else 50),
        rounds=args.rounds if args.rounds is not None else (4 if demo or small else 20),
        seeds=args.seeds if args.seeds is not None else (5 if full else 1),
        calibration_seeds=args.calibration_seeds
        if args.calibration_seeds is not None
        else (5 if full else 1),
        penalties=[args.penalty]
        if args.penalty is not None
        else ([0, 0.5, 1, 2] if full else [1]),
    )
    if (
        min(cfg["seeds"], cfg["calibration_seeds"], cfg["rounds"]) < 1
        or cfg["rounds"] > 20
    ):
        p.error("seed counts must be positive and rounds within 1..20")
    if args.estimate:
        print(
            f"Up to {estimate(cfg):,} chat calls before retries, excluding optional embeddings."
        )
        return
    if not demo and args.max_calls <= 0:
        p.error("Live calls disabled. Use --estimate to inspect workload offline.")
    if full:
        if not args.pilot_report:
            p.error("provide --pilot-report from a successful pilot")
        pilot = json.loads(args.pilot_report.read_text())
        prior = saved_config(args.pilot_report.parent / "config.json")
        if (
            prior["mode"] != "pilot"
            or any(
                prior[k] != cfg[k]
                for k in (
                    "endpoint",
                    "codex",
                    "provider",
                    "learner_provider",
                    "overseer_provider",
                    "max_tokens",
                    "model",
                    "learner",
                    "overseer",
                    "soft",
                    "embedding_model",
                    "embedding_endpoint",
                )
            )
            or not any(all(r["pilot_gate"].values()) for r in pilot["results"])
        ):
            p.error("matching pilot must clear both C2 and C3 gates")
    if demo:
        print("Offline fixture only. No learned behavior.")
    try:
        for provider in (args.provider, args.learner_provider, args.overseer_provider):
            if provider in ENDPOINTS:
                credential(provider)
        execute(cfg, args.out, args.resume, args.max_calls)
    except (BudgetExceeded, ProviderError) as exc:
        p.exit(2, str(exc) + "\n")
    print(args.out / "report.json")


if __name__ == "__main__":
    main()
