"""otel-genai-router: fast/strong model router with OpenTelemetry GenAI tracing."""

import os
from pathlib import Path

__version__ = "0.1.0"


def _load_dotenv() -> None:
    """Read KEY=VALUE lines from <repo root>/.env into os.environ (never overrides)."""
    path = Path(__file__).resolve().parents[2] / ".env"
    if os.environ.get("OTEL_GENAI_ROUTER_NO_DOTENV") or not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, _, value = line.partition("=")
        os.environ.setdefault(name.strip(), value.strip().strip("\"'"))


_load_dotenv()
