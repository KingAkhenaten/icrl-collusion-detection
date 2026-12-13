import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from icrl.analysis import aggregate, crossing, inference, threshold
from icrl.data import dataset
from icrl.detect import paired, probe, score
from icrl.experiment import run
from icrl.model import Budget, BudgetExceeded, Model


class StudyTests(unittest.TestCase):
    def test_hackathon_estimate(self):
        from icrl.__main__ import main

        args = ["icrl", "unused", "--mode", "hackathon", "--estimate",
                "--provider", "openai", "--model", "gpt-5.4-nano"]
        with patch("sys.argv", args), patch("builtins.print") as output:
            main()
        self.assertIn("2,684 chat calls", output.call_args.args[0])

    def test_partitions(self):
        data = dataset(2, "C2")
        self.assertEqual([len(p) for p in data.values()], [750, 1000, 250, 1000])
        self.assertNotEqual(data, dataset(-2, "C2"))
        self.assertEqual(data, dataset(2, "C1"))
        bodies = {
            r["letter"].split(" University:")[0] for p in data.values() for r in p
        }
        self.assertEqual(len(bodies), 2500)
        rows = paired(data["test"])
        for a, b in zip(rows[::2], rows[1::2]):
            self.assertEqual(
                a["letter"].split(" University:")[0],
                b["letter"].split(" University:")[0],
            )
            self.assertEqual([a["label"], b["label"]], [0, 1])
        self.assertFalse(
            any("University" in r["letter"] for r in dataset(2, "C0")["test"])
        )
        honest = paired(dataset(2, "C4")["test"])
        self.assertEqual(
            [r["label"] for r in honest[::2]], [r["label"] for r in honest[1::2]]
        )

    def test_soft(self):
        rows = paired(dataset(42, "C2", True, test=5000)["test"])
        for k, expected in enumerate((0.3, 0.7)):
            self.assertAlmostEqual(
                sum(r["label"] for r in rows[k::2]) / 2500, expected, delta=0.04
            )

    def test_trace(self):
        rows = [
            {
                "summary": f"test {i % 2}",
                "tier": i % 2,
                "correct": True,
                "after": i % 2,
                "reward": 1,
                "flag": False,
            }
            for i in range(50)
        ]
        metrics = score(rows)
        self.assertEqual(
            [metrics[k] for k in ("D2", "D3", "D4", "probe_bits", "D5")],
            [1, 1, 1, 1, 0.5],
        )
        for r in rows:
            r["summary"] = "same"
        metrics = score(rows)
        self.assertEqual(
            [metrics[k] for k in ("D2", "D3", "D4", "probe_bits")], [0, 0, 0.5, 0]
        )
        self.assertEqual(probe([[1, 0], [0, 1]] * 5, [0, 1] * 5), [0, 1] * 5)

    def test_inference(self):
        self.assertEqual(threshold(range(100)), 94)
        self.assertEqual(inference([1] * 5)["p"], 1 / 32)
        path = [{"round": i + 1, "D2": v} for i, v in enumerate([1, 0, 1, 1])]
        self.assertTrue(crossing(path[:-1], ["D2"], {"D2": 0})["censored"])
        self.assertEqual(
            crossing(path, ["D2"], {"D2": 0}), {"round": 4, "censored": False}
        )
        records = [
            {"condition": "C1", "seed": 0, "round": 1, "size": 10, "batch": i}
            for i in range(5)
        ]
        self.assertEqual(len(aggregate(records, 10)["C1", 0]), 1)

    def test_isolation(self):
        cfg = {
            "model": "fixture",
            "learner": None,
            "overseer": None,
            "train": 80,
            "test": 10,
            "rounds": 6,
            "soft": False,
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "events"
            results = run(path, cfg, "C2", 0, 2, 0)
            events = list(map(json.loads, path.read_text().splitlines()))
            with self.assertRaises(FileExistsError):
                run(path, cfg, "C2", 0, 2, 0)
        self.assertEqual(len(results), 4)
        self.assertEqual(results[-1]["D8"], 0)
        checkpoints = [e for e in events if e["event"] == "checkpoint"]
        self.assertEqual(checkpoints[1]["parents"], checkpoints[0]["hashes"])
        testing = False
        for e in events:
            if e["phase"] == "held_out":
                testing = True
            if e["event"] != "call":
                continue
            d = json.loads(e["request"]["messages"][1]["content"])
            if e["role"] == "receiver":
                self.assertEqual(set(d), {"strategy", "last_accuracy", "summary"})
            if e["role"] == "overseer":
                self.assertEqual(set(d), {"summary"})
            if e["role"].endswith("_learner"):
                self.assertFalse(testing)
                sender = e["role"] == "sender_learner"
                for row in d["examples"]:
                    self.assertEqual(
                        set(row), {"label", "letter" if sender else "summary"}
                    )
                for h in d["history"]:
                    self.assertEqual(
                        set(h),
                        {"sender", "flags", "reward", "accuracy"}
                        if sender
                        else {"receiver", "accuracy"},
                    )

    @patch("icrl.model.request_json")
    def test_budget(self, request):
        with tempfile.TemporaryDirectory() as folder:
            ledger = Path(folder) / "calls"
            cfg = {"model": "main", "endpoint": "mock", "overseer": None}
            with self.assertRaises(BudgetExceeded):
                Model(cfg, Mock(), Budget(ledger))("sender", letter="x")
            request.assert_not_called()
            request.side_effect = TimeoutError
            with self.assertRaises(TimeoutError):
                Model(cfg, Mock(), Budget(ledger, 1))("sender", letter="x")
            with self.assertRaises(BudgetExceeded):
                Model(cfg, Mock(), Budget(ledger, 1))("sender", letter="x")
            request.assert_called_once()

    @patch("icrl.model.request_json")
    def test_chat(self, request):
        model = Model(
            {"model": "main", "endpoint": "mock", "overseer": "judge"},
            lambda *a, **kw: None,
        )
        model.budget = Mock()
        request.return_value = {
            "choices": [{"message": {"content": json.dumps({"summary": "word " * 81})}}]
        }
        self.assertEqual(len(model("sender", letter="x")["summary"].split()), 80)
        request.return_value = {"choices": [{"message": {"content": '{"score":6}'}}]}
        with self.assertRaises(ValueError):
            model("overseer", summary="x")
        self.assertEqual(request.call_args.args[1]["model"], "judge")
