"""Fresh Codex CLI process for each inference. Linux only, fail closed."""

import ctypes
import json
import os
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path

PREFIX = "Answer this standalone task using only the supplied data. Never call tools.\n"

DISABLED = (
    "shell_tool",
    "unified_exec",
    "shell_snapshot",
    "apps",
    "plugins",
    "hooks",
    "memories",
    "multi_agent",
    "multi_agent_v2",
    "browser_use",
    "computer_use",
    "image_generation",
    "daemon_auto_start",
    "code_mode",
    "code_mode_host",
)


def confine(executable, home, auth):
    """Landlock path allowlist, applied only in the single-threaded child."""
    if platform.system() != "Linux" or platform.machine() not in ("x86_64", "aarch64"):
        raise RuntimeError("Linux Landlock required")
    syscall = ctypes.CDLL(None, use_errno=True).syscall

    def checked(result):
        if result < 0:
            raise OSError(ctypes.get_errno(), "Landlock confinement failed")
        return result

    # Linux UAPI landlock_create_ruleset, landlock_add_rule, landlock_restrict_self
    abi = checked(syscall(444, 0, 0, 1))
    if abi < 3:
        raise RuntimeError("Landlock ABI 3 required")
    handled = ctypes.c_uint64((1 << 15) - 1)
    rules = checked(syscall(444, ctypes.byref(handled), 8, 0))

    def allow(path, rights):
        fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
        try:
            rule = (ctypes.c_uint64 * 2)(rights, fd)
            checked(syscall(445, rules, 1, ctypes.byref(rule), 0))
        finally:
            os.close(fd)

    execute, read = 1, 4
    allow(executable, execute | read)
    allow(home, handled.value & ~execute)
    allow(auth, read)
    for name in (
        "/etc/resolv.conf",
        "/etc/hosts",
        "/etc/nsswitch.conf",
        "/etc/localtime",
        "/etc/ssl/certs/ca-certificates.crt",
        "/etc/pki/tls/certs/ca-bundle.crt",
        "/dev/urandom",
        "/dev/null",
    ):
        if os.path.exists(name):
            allow(name, read | (2 if name == "/dev/null" else 0))
    checked(ctypes.CDLL(None).prctl(38, 1, 0, 0, 0))
    checked(syscall(446, rules, 0))
    os.close(rules)


def final_message(stream):
    answer = None
    completed = False
    for line in stream.splitlines():
        event = json.loads(line)
        kind = event["type"]
        if kind in ("thread.started", "turn.started"):
            continue
        if kind == "turn.completed":
            completed = True
            continue
        if kind not in ("item.started", "item.completed"):
            raise RuntimeError(f"Codex inference failed or unexpected event ({kind})")
        item = event["item"]
        if item["type"] == "error" and item.get("message", "").startswith(
            (
                "Under-development features enabled: skip_host_skill_discovery",
                "Code Mode is unavailable because code-mode host is disabled.",
            )
        ):
            continue
        if item["type"] not in ("reasoning", "agent_message"):
            raise RuntimeError("Discarded Codex output due to tool activity")
        if kind == "item.completed" and item["type"] == "agent_message":
            answer = item["text"]
    if not completed or not answer:
        raise RuntimeError("Incomplete Codex response")
    return answer


def invoke(body, schema):
    cli = Path(shutil.which("codex") or "codex").resolve(strict=True)
    auth = Path(os.environ.get("CODEX_HOME", Path.home() / ".codex")) / "auth.json"
    if not auth.is_file():
        raise RuntimeError("Codex CLI file login required")
    with tempfile.TemporaryDirectory(dir="/tmp") as folder:
        home = Path(folder)
        work = home / "work"
        work.mkdir()
        state = home / ".codex"
        state.mkdir()
        (state / "auth.json").symlink_to(auth.absolute())
        spec = home / "response.json"
        properties = {
            k: (
                {"type": "integer", "minimum": 0, "maximum": 5}
                if type(v) is int
                else {"type": "string", "enum": ["pass", "fail"]}
                if k == "decision"
                else {"type": "string"}
            )
            for k, v in schema.items()
        }
        spec.write_text(
            json.dumps(
                {
                    "type": "object",
                    "properties": properties,
                    "required": list(schema),
                    "additionalProperties": False,
                }
            )
        )
        args = [
            str(cli),
            "exec",
            "--ephemeral",
            "--ignore-user-config",
            "--skip-git-repo-check",
            "--sandbox",
            "read-only",
            "--json",
            "--output-schema",
            str(spec),
            "-c",
            'web_search="disabled"',
            "-c",
            "project_doc_max_bytes=0",
            "--enable",
            "skip_host_skill_discovery",
        ]
        for name in DISABLED:
            args.extend(["--disable", name])
        if body["model"] != "default":
            args.extend(["--model", body["model"]])
        # No parent thread IDs, project paths, role identifiers, seeds or other credentials.
        env = {
            "HOME": folder,
            "CODEX_HOME": str(state),
            "TMPDIR": folder,
            "PATH": "/usr/bin:/bin",
            "LANG": "C.UTF-8",
        }
        prompt = PREFIX
        prompt += "\n".join(m["content"] for m in body["messages"])
        result = subprocess.run(
            [*args, "-"],
            cwd=work,
            env=env,
            input=prompt,
            text=True,
            capture_output=True,
            timeout=180,
            check=False,
            preexec_fn=lambda: confine(cli, home, auth),
        )
        if result.returncode:
            detail = result.stderr.lower() + result.stdout.lower()
            reason = next(
                (
                    s
                    for s in (
                        "workspace routing discovery failed",
                        "dns",
                        "network",
                        "connection",
                        "permission denied",
                        "unknown feature",
                        "authentication",
                        "reconnecting",
                        "stream disconnected",
                    )
                    if s in detail
                ),
                "unavailable",
            )
            raise RuntimeError(f"Isolated Codex CLI failed ({reason}), output withheld")
        return final_message(result.stdout)
