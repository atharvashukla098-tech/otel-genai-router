# Poster notes (bullets only)

Facts that are true from the code today. Every measured number is a TODO to fill from
`artifacts/summary.json` after a real run. Write the proposal text yourself.

## Method (already fixed)
- Prompt set: 27 prompts, 9 classification, 9 extraction, 9 reasoning, frozen in commit `6e14c7a`.
- Prompt file SHA-256: TODO: copy `prompts_sha256` from summary.json.
- Arms: A always strong, B router, C always fast.
- Repeats per arm: 3 (planned). Calls actually completed: TODO.
- Models: fast `gemini-3.5-flash-lite`, strong `gemini-3.8-flash`. Confirmed working: TODO (smoke).
- Temperature 0. `max_output_tokens` 4096. Thinking config left at model default.
- Grading: deterministic Python only. No model-as-judge.
- Router rule v1: type-based tier, 6000-character length override, one validation escalation for
  the fast tier, backoff on 429/5xx (max 4 retries).
- Tracing: OpenTelemetry GenAI spans to JSONL, no collector.
- Cost: estimated at list price, not billed. Prices verified against official page: TODO.
- Versions: google-genai, opentelemetry, Python: TODO copy from summary.json.

## Results (all TODO)
- Pass rate, arm A (95% Wilson CI): TODO
- Pass rate, arm B (95% Wilson CI): TODO
- Pass rate, arm C (95% Wilson CI): TODO
- Estimated cost per arm, promo and standard strong price: TODO
- Latency P50 / P95 per arm: TODO
- Share of arm B calls routed fast / strong: TODO
- Escalations and provider fallbacks in arm B: TODO
- Error and 429 counts: TODO
- Charts: TODO (`artifacts/charts/`)

## Limits to state
- Small n; wide intervals; repeats not independent.
- Costs are estimates; price sources and verification status: TODO.
- One provider, one prompt set, one run date: TODO.
- Span attributes follow a semantic convention in Development status.

## Open items
- TODO: LICENSE holder name.
- TODO: public repo URL.
