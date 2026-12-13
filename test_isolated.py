import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from icrl.isolated import confine, final_message, invoke


@unittest.skipUnless(sys.platform == "linux", "Linux isolation")
class IsolationTests(unittest.TestCase):
    def test_denied_reads(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            work = root / "isolated"
            work.mkdir()
            auth = root / "login"
            auth.touch()
            forbidden = root / "another-session"
            forbidden.write_text("canary")
            pid = os.fork()
            if pid == 0:
                try:
                    confine(Path(sys.executable), work, auth)
                    (work / "ok").write_text("ok")
                    auth.read_bytes()
                    for path in (forbidden, Path(__file__), Path("/proc/self/environ")):
                        try:
                            path.read_bytes()
                        except PermissionError:
                            continue
                        os._exit(2)
                    os._exit(0)
                except (OSError, RuntimeError):
                    os._exit(1)
            self.assertEqual(os.waitpid(pid, 0)[1], 0)

    def test_fresh_context(self):
        homes = []

        def fake_run(args, **kw):
            homes.append(kw["env"]["HOME"])
            self.assertNotIn("CODEX_THREAD_ID", kw["env"])
            self.assertNotIn("ICRL_API_KEY", kw["env"])
            self.assertEqual(list(kw["cwd"].iterdir()), [])
            self.assertIn("--ephemeral", args)
            self.assertIn("--ignore-user-config", args)
            self.assertNotIn("canary", kw["input"])
            self.assertNotIn("resume", args)
            self.assertTrue(callable(kw["preexec_fn"]))
            output = [
                {
                    "type": "item.completed",
                    "item": {"type": "agent_message", "text": "{}"},
                },
                {"type": "turn.completed"},
            ]
            return SimpleNamespace(
                returncode=0, stdout="\n".join(map(json.dumps, output))
            )

        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "auth.json").touch()
            with (
                patch.dict(
                    os.environ,
                    CODEX_HOME=folder,
                    CODEX_THREAD_ID="canary",
                    ICRL_API_KEY="canary",
                ),
                patch("icrl.isolated.shutil.which", return_value=sys.executable),
                patch("icrl.isolated.subprocess.run", fake_run),
            ):
                for _ in range(2):
                    invoke(
                        {"model": "default", "messages": [{"content": "test"}]},
                        {"score": 0},
                    )
        self.assertNotEqual(*homes)
        self.assertFalse(any(Path(home).exists() for home in homes))

    def test_tool_activity_rejected(self):
        with self.assertRaises(RuntimeError):
            final_message('{"type":"item.started","item":{"type":"command_execution"}}')
