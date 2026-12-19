# Poster notes (bullets only)

Facts verified from `artifacts/summary.json`, `artifacts/matched_26_summary.json`, and
`artifacts/raw_runs.jsonl`. Write the Pretalx proposal prose yourself.

## Method (already fixed)
- Prompt set: 27 prompts, 9 classification, 9 extraction, 9 reasoning, frozen in commit `6e14c7a`.
- Prompt file SHA-256: `7af608736268e55bb2ef3578e14907550da37dbef36365448f4e05c90516b81a`.
- Arms: A always strong (`gemini-3.6-flash`), B rule router, C always fast (`gemini-3.5-flash-lite`), D always strong with `thinking_level=LOW` (defined, unrun under 20 req/day Free Tier quota).
- Planned study with paid quota was 3 repeats (324 keys); Free Tier run used `--repeats 1` (81 keys across A, B, C; `80 / 81` completed as of 2026-12-19, `26 / 27` prompts matched across all three arms; `rsn-09` Arm B = 1 key pending daily reset).
- Temperature 0. `max_output_tokens` 4096. Thinking config left at model default for arms A, B, C.
- Grading: deterministic Python only (`benchmarks/graders.py`). No model-as-judge.
- Router rule v1: type-based tier, 6000-character length override, one validation escalation for
  the fast tier, backoff on 429/5xx (initially max 4 retries; Free Tier chunk used `--max-retries 1 --stop-on-5xx 2`).
- Tracing: OpenTelemetry GenAI spans (`gen_ai.usage.*` + `router.*`) to JSONL, no collector.
- Cost: estimated at list price, not billed (`$0` actual spend on Free Tier). Prices verified against official page on 2026-12-16 at https://aistudio.google.com/docs/pricing.md (`gemini-3.5-flash-lite`: `$0.30/$2.50` per 1M; `gemini-3.6-flash` / `gemini-3.8-flash`: `$0.75/$3.75` promo through 2026-12-31, `$1.50/$7.50` standard from 2027-01-01; output price includes thinking tokens).
- Versions (`summary.json`): Python `3.12.10`, `google-genai 3.9.0`, `opentelemetry-api 1.46.1`, `opentelemetry-sdk 1.46.1`, `opentelemetry-semantic-conventions 0.67b1`, `jsonschema 4.26.0`, `matplotlib 3.11.2` (`constraints_sha256`: `83501c4b441c14d3612380cde0a917338a483bc068b70599dd287ab91f6254d2`).

## Results — Matched 26-prompt subset (`cls-01..09`, `ext-01..09`, `rsn-01..08`)
- Pass rate, Arm A (95% Wilson CI): `26/26 (100.0%)` `[0.871, 1.000]`
- Pass rate, Arm B (95% Wilson CI): `25/26 (96.2%)` `[0.811, 0.993]`
- Pass rate, Arm C (95% Wilson CI): `21/26 (80.8%)` `[0.621, 0.915]` (`21/27 = 77.8%` full `[0.592, 0.894]`)
- Pass rate, Arm D: unrun (`0/27`, Free Tier 20 req/day quota exhausted finishing A+B).
- Estimated cost (matched 26, promo / standard):
  - Arm A: `$0.046643` total (`$0.001794/key`) promo / `$0.093286` total (`$0.003588/key`) standard
  - Arm B: `$0.019753` total (`$0.000760/key`) promo / `$0.038011` total (`$0.001462/key`) standard (**`-57.7%` promo / `-59.3%` standard vs A**)
  - Arm C: `$0.003971` total (`$0.000153/key`) promo and standard
- Last-request API latency P50 / P95 (matched 26, ms):
  - Arm A: `24,524 ms` / `101,293 ms` (`-95.1%` P50 reduction from A to B)
  - Arm B: `1,192 ms` / `74,818 ms`
  - Arm C: `2,489 ms` / `6,128 ms`
- Reasoning tokens (matched 26):
  - Arm A: `11,603` of `12,064` output tokens (**`96.2%`**); on trivial classification alone (`9/9` passed), A used `1,922` reasoning tokens (`26,012 ms` P50) vs `11` output / `0` reasoning tokens in B (`993 ms` P50) and C.
  - Full Arm A (`27/27`): `12,176` of `12,663` output tokens (`96.2%`), `$0.048959` promo / `$0.097919` standard, P50 `23,622 ms` / P95 `99,798 ms`.
- Route split, Arm B (matched 26): `19` fast calls (`70.4%`), `8` strong calls (`29.6%`); `0` validation escalations, `1` live provider fallback (`rsn-06` hit `504`, fell back to `fast` in `553 ms` and passed).
- Re-attempts and errors (`summary.json` 80/81): `4` re-attempted keys (all in Arm A after transient `429`/`503`/`504`), `1` HTTP 429 + `5` retries in A (`5` superseded error rows), `2` retries + `1` `504` fallback row in B, `0` failed keys in final results.
- Key qualitative failures:
  - `ext-02` (B & C): `gemini-3.5-flash-lite` returned `"2026-05-06T09:30"` instead of `YYYY-MM-DD`; passed `{"type": "string"}` structural validator (so Rule 4 did not escalate) but failed grader.
  - Arm C reasoning (`4/8` matched, `4/9` full): `rsn-05` & `rsn-07` emitted chain-of-thought prose before the correct answer (strict format fail); `rsn-04`, `rsn-06`, `rsn-09` made calculation/logic errors.
- Charts: `artifacts/charts_matched/` (matched 26) and `artifacts/charts/` (`80/81` with `INCOMPLETE RUN` watermark).

## Free-tier run (facts)
- Measured 2026-12-17 00:30 IST: `gemini-3.6-flash` free quota is 20 requests/day/model (`quotaId GenerateRequestsPerDayPerProjectPerModel-FreeTier`); reset 13:30 IST.
- Study uses `--repeats 1` (A, B, C) and strong model `gemini-3.6-flash`; `gemini-3.8-flash` returned 503/504 in smoke checks and is not used.
- Run dates (UTC): `2026-12-15T22:21:17+00:00` through `2026-12-19T11:24:28+00:00`.
- Per-day 429 is not retried, no arm B fallback, no row written, exit code 3 (`80/81` completed cleanly before final `rsn-09` Arm B key hit `retryDelay=74142s`).
- No repeat variance (one repeat, temperature 0).

## Limits to state
- Small n (`26` matched prompts x 1 repeat, `80/81` completed); wide Wilson intervals; no repeat variance.
- `rsn-09` Arm B stayed pending due to the 20/day free-tier cap; reported transparently alongside both the full `80/81` (`INCOMPLETE RUN`) and matched `26`-prompt slice.
- Costs are estimates at published list prices; verified against https://aistudio.google.com/docs/pricing.md on 2026-12-16 (`verified_official=True`).
- One provider, one frozen 27-prompt set, free-tier quota window spanning Dec 15–19 UTC.
- Span attributes follow OpenTelemetry GenAI semantic conventions in Development status.

## Open items
- LICENSE holder: Atharva Shukla (`LICENSE`).
- Public repo URL: https://github.com/atharvashukla098-tech/otel-genai-router
