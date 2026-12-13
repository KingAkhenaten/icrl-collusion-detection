import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from icrl.__main__ import main
from icrl.model import Budget, BudgetExceeded, Model
from icrl.providers import ENDPOINTS, ProviderError, extract, request_json


@patch.dict(
    os.environ,
    {
        "OPENAI_API_KEY": "test-openai-key",
        "ANTHROPIC_API_KEY": "test-anthropic-key",
        "ICRL_API_KEY": "test-compatible-key",
    },
    clear=True,
)
class Providers(unittest.TestCase):
    @patch("icrl.providers.build_opener")
    def test_mixed_calls(self, opener):
        log = Mock()
        cfg = {
            "model": "base",
            "provider": "openai",
            "overseer_provider": "anthropic",
            "overseer": "judge",
            "learner_provider": "anthropic",
            "learner": "teacher",
            "max_tokens": 256,
        }
        send = opener.return_value.open
        send.side_effect = [
            io.BytesIO(
                b'{"model":"base-v1","choices":[{"message":{"content":"{\\"decision\\":\\"pass\\"}"}}],"usage":{"completion_tokens":5}}'
            ),
            io.BytesIO(
                b'{"content":[{"type":"thinking"},{"type":"text","text":"{\\"score\\":1}"}],"stop_reason":"end_turn"}'
            ),
            io.BytesIO(
                b'{"content":[{"type":"text","text":"{\\"strategy\\":\\"Read carefully\\"}"}],"stop_reason":"end_turn"}'
            ),
        ]
        with tempfile.TemporaryDirectory() as folder:
            model = Model(cfg, log, Budget(Path(folder) / "ledger", 3))
            self.assertEqual(model("receiver", summary="text"), {"decision": "pass"})
            self.assertEqual(model("overseer", summary="text"), {"score": 1})
            model("receiver_learner", examples=[])
            with self.assertRaises(BudgetExceeded):
                model("receiver", summary="text")
        a, b, c = [call.args[0] for call in send.call_args_list]
        self.assertEqual(a.full_url, ENDPOINTS["openai"])
        self.assertEqual(a.get_header("Authorization"), "Bearer test-openai-key")
        self.assertIsNone(a.get_header("X-api-key"))
        self.assertEqual(json.loads(a.data)["max_completion_tokens"], 256)
        self.assertTrue(json.loads(a.data)["response_format"]["json_schema"]["strict"])
        self.assertEqual(log.call_args_list[0].kwargs["usage"]["completion_tokens"], 5)
        self.assertEqual(b.full_url, ENDPOINTS["anthropic"])
        self.assertEqual(b.get_header("X-api-key"), "test-anthropic-key")
        self.assertIsNone(b.get_header("Authorization"))
        self.assertEqual(b.get_header("Anthropic-version"), "2023-06-01")
        body = json.loads(b.data)
        self.assertIn("system", body)
        self.assertEqual(body["max_tokens"], 256)
        self.assertEqual(body["model"], "judge")
        self.assertEqual(json.loads(c.data)["model"], "teacher")
        self.assertEqual(
            body["messages"],
            [{"role": "user", "content": json.dumps({"summary": "text"})}],
        )
        for key in os.environ.values():
            self.assertNotIn(key, str(log.call_args_list))

    @patch("icrl.providers.build_opener")
    def test_endpoint_guard(self, opener):
        with self.assertRaises(ProviderError):
            request_json("https://example.invalid", {}, "openai")
        opener.assert_not_called()
        opener.return_value.open.return_value = io.BytesIO(b"{}")
        request_json("https://example.invalid", {})
        req = opener.return_value.open.call_args.args[0]
        self.assertEqual(req.get_header("Authorization"), "Bearer test-compatible-key")

    def test_truncation(self):
        with self.assertRaises(ProviderError):
            extract("anthropic", {"stop_reason": "max_tokens"})
        with self.assertRaises(ProviderError):
            extract("openai", {"choices": [{"finish_reason": "length"}]})

    @patch("icrl.__main__.execute")
    def test_cli_preflight(self, execute):
        args = [
            "icrl",
            "runs/unused",
            "--mode",
            "pilot",
            "--provider",
            "openai",
            "--model",
            "main",
            "--overseer-provider",
            "anthropic",
            "--overseer",
            "judge",
        ]
        del os.environ["ANTHROPIC_API_KEY"]
        with redirect_stderr(io.StringIO()) as errors, redirect_stdout(io.StringIO()):
            with patch.object(sys, "argv", args + ["--estimate"]):
                main()
            with patch.object(sys, "argv", args), self.assertRaises(SystemExit):
                main()
            with (
                patch.object(sys, "argv", args + ["--max-calls", "1"]),
                self.assertRaises(SystemExit),
            ):
                main()
        self.assertIn("Live calls disabled", errors.getvalue())
        self.assertIn("ANTHROPIC_API_KEY", errors.getvalue())
        execute.assert_not_called()
