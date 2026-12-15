import os
import subprocess
import sys


def test_no_key_exits_2_without_network_client():
    env = {k: v for k, v in os.environ.items() if k != "GEMINI_API_KEY"}
    env["OTEL_GENAI_ROUTER_NO_DOTENV"] = "1"
    code = (
        "import sys; from otel_genai_router import smoke; rc = smoke.main(); "
        "assert 'google.genai' not in sys.modules; sys.exit(rc)"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=60
    )
    assert proc.returncode == 2, proc.stderr
    assert "GEMINI_API_KEY is not set" in proc.stderr


def test_thinking_check_reports_drop_or_error():
    from otel_genai_router.smoke import thinking_check

    default, low = {"reasoning_tokens": 74}, {"reasoning_tokens": 10}
    assert thinking_check(default, low) == {
        "default_thoughts": 74,
        "low_thoughts": 10,
        "dropped": True,
    }
    assert thinking_check(default, {"reasoning_tokens": 80})["dropped"] is False
    assert thinking_check(default, None, "400 bad level") == {"error": "400 bad level"}
