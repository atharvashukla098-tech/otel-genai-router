import json
import os
import subprocess
import sys
from pathlib import Path

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "use_in_another_app.py"


def test_example_runs_offline_and_writes_spans():
    env = {k: v for k, v in os.environ.items() if k != "GEMINI_API_KEY"}
    env["OTEL_GENAI_ROUTER_NO_DOTENV"] = "1"
    proc = subprocess.run(
        [sys.executable, str(EXAMPLE)], env=env, capture_output=True, text=True, timeout=60
    )
    assert proc.returncode == 0, proc.stderr
    line = next(ln for ln in proc.stdout.splitlines() if ln.startswith("trace file: "))
    trace = Path(line.removeprefix("trace file: "))
    spans = [json.loads(s) for s in trace.read_text(encoding="utf-8").splitlines() if s.strip()]
    assert len(spans) >= 2
    assert all(s["attributes"]["gen_ai.operation.name"] == "generate_content" for s in spans)


def test_example_live_without_key_fails_loudly():
    env = {k: v for k, v in os.environ.items() if k != "GEMINI_API_KEY"}
    env["OTEL_GENAI_ROUTER_NO_DOTENV"] = "1"
    proc = subprocess.run(
        [sys.executable, str(EXAMPLE), "--live"],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 2
    assert "GEMINI_API_KEY" in proc.stderr
