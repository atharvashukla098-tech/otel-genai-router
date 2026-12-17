# Poster notes (bullets only)

Facts that are true from the code today. Every measured number is a TODO to fill from
`artifacts/summary.json` after a real run. Write the proposal text yourself.

## Method (already fixed)
- Prompt set: 27 prompts, 9 classification, 9 extraction, 9 reasoning, frozen in commit `6e14c7a`.
- Prompt file SHA-256: TODO: copy `prompts_sha256` from summary.json.
- Arms: A always strong, B router, C always fast, D always strong with `thinking_level` LOW.
- Repeats per arm: 3 (planned), so 324 keys (27 prompts x 4 arms x 3 repeats).
  Calls actually completed: TODO.
- Thinking level for arm D: LOW (see README). Arms A, B, C use the model default.
- Models: fast `gemini-3.5-flash-lite`, strong `gemini-3.8-flash`. Confirmed working: TODO (smoke).
- Temperature 0. `max_output_tokens` 4096. Thinking config left at model default for arms A, B, C.
- Grading: deterministic Python only. No model-as-judge.
- Router rule v1: type-based tier, 6000-character length override, one validation escalation for
  the fast tier, backoff on 429/5xx (max 4 retries).
- Tracing: OpenTelemetry GenAI spans to JSONL, no collector.
- Cost: estimated at list price, not billed. Prices verified against official page: confirmed on 2026-12-16 at https://aistudio.google.com/docs/pricing.md (gemini-3.5-flash-lite: $0.30/$2.50 per 1M; gemini-3.8-flash: $0.75/$3.75 promo through 2026-12-31, $1.50/$7.50 standard from 2027-01-01; output price includes thinking tokens).
- Versions: google-genai, opentelemetry, Python: TODO copy from summary.json.

## Results (all TODO)
- Pass rate, arm A (95% Wilson CI): TODO
- Pass rate, arm B (95% Wilson CI): TODO
- Pass rate, arm C (95% Wilson CI): TODO
- Pass rate, arm D (95% Wilson CI): TODO
- Arm D estimated cost, latency P50 / P95: TODO
- Arm D thoughts tokens vs arm A (from summary.json tokens.reasoning): TODO
- Re-attempted keys: TODO
- Estimated cost per arm, promo and standard strong price: TODO
- Latency P50 / P95 per arm: TODO
- Share of arm B calls routed fast / strong: TODO
- Escalations and provider fallbacks in arm B: TODO
- Error and 429 counts: TODO
- Charts: TODO (`artifacts/charts/`)

## Free-tier run (facts)
- Measured 2026-12-17 00:30 IST: gemini-3.6-flash free quota is 20 requests/day/model (quotaId GenerateRequestsPerDayPerProjectPerModel-FreeTier); reset 13:30 IST.
- Study uses --repeats 1 (27 prompts/arm) and strong model gemini-3.6-flash; gemini-3.8-flash returned 503/504 and is not used.
- Completed as of 2026-12-17: 60/81 keys across arms A, B, C (C: 27/27, B: 18/27, A: 15/27; 21 strong calls remaining across A and B).
- 2026-12-17 chunk (`run_id=5e90e8aa2e7e`, `max_retries=4`): 4 Arm A keys (`ext-07..09`, `rsn-01`) failed with upstream `504 DEADLINE_EXCEEDED` / `503 UNAVAILABLE`, burning all 20 daily strong calls before `rsn-01` Arm B hit daily `429` (`retryDelay=78827s`). Added `--max-retries` and `--stop-on-5xx` so later chunks stop early during 5xx spikes instead of exhausting daily quota.
- Per-day 429 is not retried, no arm B fallback, no row written, exit code 3.
- No repeat variance (one repeat, temperature 0).

## Limits to state
- Small n; wide intervals; repeats not independent.
- Costs are estimates; price sources and verification status: verified against https://aistudio.google.com/docs/pricing.md on 2026-12-16 (`verified_official=True`).
- One provider, one prompt set, one run date: TODO.
- Span attributes follow a semantic convention in Development status.

## Open items
- LICENSE holder: Atharva Shukla (`LICENSE`).
- Public repo URL: https://github.com/atharvashukla098-tech/otel-genai-router
