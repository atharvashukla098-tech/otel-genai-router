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
