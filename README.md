# otel-genai-router

A small Python 3.12 package that sends Gemini calls through a rule-based fast/strong router and
records each call as an OpenTelemetry GenAI span (written to `artifacts/traces.jsonl`, no Docker or
collector). A benchmark compares four arms on a fixed, deterministically graded prompt set.

MIT licensed. Status: code, offline tests (`235 passed`), and Linux CI are complete, and the live Gemini free-tier study (`--repeats 1`, `gemini-3.5-flash-lite` + `gemini-3.6-flash`) has completed **`80 / 81` keys** across Arms A, B, and C (`26 / 27` matched prompts across all three arms; `rsn-09` Arm B = `1` key pending daily free-tier reset, Arm D unrun due to the 20 req/day cap). Full details and matched-26 artifacts are in [Results and charts](#results-and-charts).

## Install

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev,bench]"
```

On Linux/macOS use `.venv/bin/python`. The `gemini` extra installs `google-genai`; `otlp` installs
`opentelemetry-exporter-otlp-proto-http` so `setup_tracing(..., otlp_endpoint="...")` can export
spans over OTLP HTTP.

### Reproducible install

`constraints.txt` pins the exact versions installed in the development environment (Python 3.12):

```powershell
python -m pip install -c constraints.txt -e ".[dev,bench]"
```

Regenerate it from a working environment with `python scripts\make_constraints.py`. Windows-only
pins (for example `colorama`) are harmless on Linux. `summary.json` records the SHA-256 of
`constraints.txt` as `metadata.constraints_sha256`. The CI workflow uses the same install line and
passes on `ubuntu-latest` (GitHub Actions).

## Run offline (no API key, no network)

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m ruff format --check .
.\.venv\Scripts\python.exe -m otel_genai_router.smoke          # no key: prints a message, exit code 2
.\.venv\Scripts\python.exe benchmarks\run_benchmark.py --dry-run   # fake provider, temp output dir
```

## Run live (needs `GEMINI_API_KEY` in the environment)

```powershell
$env:GEMINI_API_KEY = "<your key>"
.\.venv\Scripts\python.exe -m otel_genai_router.smoke      # 3 calls: fast, strong, strong at arm D level
.\.venv\Scripts\python.exe benchmarks\run_benchmark.py     # writes artifacts/raw_runs.jsonl
.\.venv\Scripts\python.exe benchmarks\analyze.py           # writes artifacts/summary.json
.\.venv\Scripts\python.exe benchmarks\report.py            # writes artifacts/results_table.md
.\.venv\Scripts\python.exe benchmarks\make_charts.py       # writes artifacts/charts/*.png (300 DPI)
```

`report.py` only formats `summary.json` as markdown tables (per arm, and per arm and task type); it
computes nothing itself.

Useful `run_benchmark.py` flags: `--arms A,B,C,D`, `--repeats N` (default `3`, study uses `1`),
`--out DIR`, `--min-interval-fast SECONDS`, `--min-interval-strong SECONDS`,
`--sleep-between-keys SECONDS`, `--max-calls N`, `--max-retries N` (default `4`),
`--stop-on-daily-quota N`, `--stop-on-5xx N` (CLI default `2`), `--dry-run`.
Loop order is `repeat -> prompt -> arm` across the selected arms; note that stopping mid-loop or
running single-arm chunks leaves arm key counts uneven until all selected arms complete. `analyze.py`
reports matched-key coverage (`metadata.coverage`) and `--require-complete` rejects mismatched arms;
`report.py` and `make_charts.py` visibly mark incomplete outputs (`INCOMPLETE RUN`).

Resume: finished keys are skipped. Before appending, `run_benchmark.py` trims any incomplete trailing
fragment left by a crash so `raw_runs.jsonl` remains parseable, and validates that `--out` matches
the experiment's prompt hash, graders hash, and fast/strong model IDs. A key whose latest attempt
ended in a retryable error (transport error, 429 or 5xx) is re-run automatically with `attempt` + 1;
older rows stay in `raw_runs.jsonl`, and `analyze.py` uses only the latest attempt of each key.
`--dry-run` marks every row with `"fixture": true` and `"run_type": "synthetic"`.

## Using this from another project

Install from a local checkout (`pip install -e <path to this repo>`), or from the repository once it
is public (`pip install git+https://github.com/atharvashukla098-tech/otel-genai-router.git`). Then:

```python
from otel_genai_router.exporters import setup_tracing
from otel_genai_router.providers.gemini import GeminiProvider  # needs the gemini extra
from otel_genai_router.router import run_router
from otel_genai_router.tracer import traced_call

tracer = setup_tracing("traces.jsonl", console=False).get_tracer("my-app")
provider = GeminiProvider()  # reads GEMINI_API_KEY
allowed = {"billing", "technical", "other"}
result = run_router(
    provider,
    "Classify as billing/technical/other: ...",
    "classification",
    arm="B",
    validator=lambda text: text.strip().lower() in allowed,  # required for validation escalation
    tracer=tracer,
)
print(result.final.route, result.final.response.text)
```

Note: `run_router(..., validator=None)` escalates on broken JSON or invalid labels **only** when the
caller supplies `validator`; otherwise only empty responses trigger escalation.
`examples/use_in_another_app.py` is a runnable example (offline by default; `--live` requires
`GEMINI_API_KEY` and exits with code 2 if missing).

## Rate limits and chunked runs

The official rate-limits docs (`https://aistudio.google.com/docs/rate-limits.md`) state that project
RPM/TPM/RPD limits for standard `gemini-3.8-flash` and `gemini-3.5-flash-lite` usage are dynamic per
project and must be viewed in AI Studio (`https://aistudio.google.com/rate-limit`). Third-party
estimates are about 5 requests per minute and 20 per day for the strong model and 15 per minute
and 500 per day for the fast model. Check your own limits in AI Studio. The default pacing (4.5 s
fast, 13 s strong between requests) is deliberately conservative.

- Pacing: `--min-interval-fast`, `--min-interval-strong`, `--sleep-between-keys`, or the env vars
  `BENCH_MIN_INTERVAL_FAST`, `BENCH_MIN_INTERVAL_STRONG`, `BENCH_SLEEP_BETWEEN_KEYS`. A CLI flag
  beats the env var, which beats the built-in default. Negative or non-numeric env values exit with
  code 2.
- Daily chunks: `run_benchmark.py --max-calls 20`, then repeat on later days. `--max-calls` must be
  positive, counts provider calls including retries, and is checked between keys, so one key can
  overshoot it.
- The run ends with a summary: `done`, `failed` (split into `retryable_pending` and
  `not_retryable`), `remaining`, `run_now`, `calls`, why it stopped, and the next command.

## Running on the free tier

Measured on 2026-12-17 00:30 IST with the free Gemini API key:

- `gemini-3.6-flash` (strong model of this study) returns HTTP 429 with quotaId
  `GenerateRequestsPerDayPerProjectPerModel-FreeTier`, quotaValue `20`: 20 requests per day per
  model. The retry delay it reported was about 46787 s.
- The daily quota resets at midnight Pacific, which is 13:30 IST.
- `gemini-3.5-flash-lite` (fast model) still answered.
- `gemini-3.8-flash` returned 503/504 (overloaded), so it is not used.

Decisions:

- The study uses `--repeats 1` (108 keys: 27 prompts x 4 arms) with strong model
  `gemini-3.6-flash` (`--strong-model gemini-3.6-flash`, or env `ROUTER_STRONG_MODEL`). Strong calls
  still needed are 48 (arm A, arm D, and the reasoning prompts of arm B), so several days of quota.
  This is a threat to validity: with one repeat there is no repeat variance estimate (temperature 0).
- A per-day 429 (`PerDay` in the error) raises `DailyQuotaExhausted`. It is not retried and arm B
  does not fall back to the other tier, because a fallback would silently replace strong-model
  answers with fast-model answers. The runner writes no row for that key (it stays pending), prints
  `daily free quota exhausted for <model>; N keys done, M pending; rerun after the reset`, and
  exits with code 3. Per-minute 429s keep the backoff behavior.
- **Completed live free-tier data (`2026-12-15` to `2026-12-19`, `80 / 81` keys across Arms A, B, C):**
  `arm A: 27/27`, `arm C: 27/27`, `arm B: 26/27` (`rsn-09` Arm B = 1 key pending daily free-tier
  reset, `quota_retry_delay="74142s"`). `artifacts/matched_26_summary.json` and
  `artifacts/charts_matched/*.png` summarize the **100%-matched `26`-prompt subset** across all
  three arms (`cls-01..09`, `ext-01..09`, `rsn-01..08`), while `artifacts/summary.json`,
  `artifacts/results_table.md`, and `artifacts/charts/*.png` record all `80` completed keys with an
  explicit `INCOMPLETE RUN` marker. Arm D remains unrun (`0/27`) due to the `20` req/day free cap.

Daily sequence (after 13:30 IST):

```powershell
.\.venv\Scripts\python.exe benchmarks\run_benchmark.py --status --repeats 1 --arms A,B,C,D --strong-model gemini-3.6-flash
.\.venv\Scripts\python.exe benchmarks\run_benchmark.py --repeats 1 --arms A,B,C --strong-model gemini-3.6-flash --max-retries 1 --stop-on-5xx 2
```

Use `--max-retries 1 --stop-on-5xx 2` on the `20/day` Free Tier so transient `503`/`504` high-demand
spikes abort after at most 2 failed keys (~4 calls) instead of spending the whole daily allowance
retrying one outage. The runner exits with code `3` when stopped on daily quota or upstream 5xx.

When `--status` shows nothing left to run, run `analyze.py`, `make_charts.py` and `report.py`.
`--status` reads `raw_runs.jsonl` only (no network) and prints done / error / pending keys per arm
and the number of strong-model calls still needed. Arm B validation escalations are not predictable
and not counted.
## Router rule (v1, frozen before any run)

1. `classification` or `extraction` goes to the fast model (`gemini-3.5-flash-lite`).
2. `reasoning` goes to the strong model (`gemini-3.8-flash`).
3. A prompt longer than 6000 characters goes to the strong model regardless of type. No prompt in
   the set is that long; only unit tests exercise this rule.
4. If the fast output fails a cheap structural check (empty; not parseable JSON or fails the
   prompt's schema; not exactly one allowed label), the strong model is asked once. The router
   never sees the answer key.
5. On 429 or 5xx, retry the same model up to 4 times with exponential backoff (2, 4, 8, 16 s, about
   20% jitter, capped at 60 s). Arm B then falls back once to the other tier.

Model IDs can be overridden with `ROUTER_FAST_MODEL` and `ROUTER_STRONG_MODEL`.

## Arms

- A: always strong (retries only).
- B: router rules 1 to 5.
- C: always fast (retries only, no escalation).
- D: always strong (retries only, no fallback, no escalation) with `thinking_level` set to `LOW`.
  A, B and C send no thinking setting, so they use the model default.

Arm D was added before any benchmark run (no `artifacts/raw_runs.jsonl` existed), in commit
`d84f6d8`. It is defined outside the frozen router-rule docstring; the rule text is unchanged.

Why `LOW` and not `MINIMAL`: the installed `google.genai.types.ThinkingConfig` has the field
`thinking_level` (alongside the older `thinking_budget`), and `types.ThinkingLevel` has the members
`MINIMAL, LOW, MEDIUM, HIGH, XHIGH`. The Google Cloud page for Gemini 3.8 Flash
(`docs.cloud.google.com/gemini/platform/models/gemini/3-8-flash`, read as a search snippet) says
`MINIMAL` is not available for that model and returns a validation error, and that the supported
values are `LOW`, `MEDIUM` (default) and `HIGH`. A third-party page says the same. The AI Studio
thinking page could not be read (JavaScript only), so this is not confirmed against it. `LOW` is
the lowest documented level. Override it with env `ROUTER_ARM_D_THINKING_LEVEL`.

Smoke check of arm D (one run on 2026-12-16, 3 requests planned): the fast call succeeded. The
strong model returned HTTP 503 `UNAVAILABLE` ("high demand") on the default-thinking call in two
separate runs, so no strong call completed and the `LOW` versus default thoughts-token comparison
was not observed. It is unverified whether `LOW` is accepted and whether it reduces thoughts tokens.
Re-run `python -m otel_genai_router.smoke` and read `thinking_check` in `artifacts/smoke.json`.

## Prompt set and graders

`benchmarks/prompts.jsonl` holds 27 fixed prompts (9 classification, 9 extraction, 9 reasoning),
frozen in commit `6e14c7a` before any benchmark run. `tests/test_prompts_frozen.py` pins its SHA-256,
so editing the prompts or the router rule fails a test. Graders in `benchmarks/graders.py` are
deterministic Python (exact label, JSON fields with schema validation, numeric and structural
checks). No model grades another model. Output format is strict: extra prose fails, for every arm.

## What is recorded

- `artifacts/raw_runs.jsonl`: one row per routed attempt (initial call, plus a second row when arm B escalates or falls back), summarizing internal retries via `retries`, `http_429_count`, `thinking_level` (null for A, B, C), `trace_id`, `run_type` (`live` vs `synthetic`), `fixture`, `prompts_sha256`, `config_fingerprint`, last-request `latency_ms`, and `total_latency_ms` (including retries/backoff when recorded). Failed final attempts count as failures in pass rate.
- `artifacts/provider_requests.jsonl`: one row per individual provider HTTP request, including transient `429`/`5xx` requests that later succeeded on retry (`status`, `error_type`, `error_code`, `latency_ms`, `request_index`).
- `artifacts/traces.jsonl`: one OpenTelemetry span per logical call (`router.run_id`,
  `router.prompt_id`, `router.repeat` correlate back to `raw_runs.jsonl`; prompt/response text omitted).
  `router.latency_ms` records last-request provider call time (excluding benchmark pacing waits), while
  `router.total_ms` is the full span wall clock (including retries, backoff, and any wrapper waits).
- `artifacts/summary.json`: pass rate with Wilson 95% intervals, latency P50/P95, token counts,
  estimated cost, library versions, model IDs, git commit, and the prompt file hash.

## Honesty notes

- Costs are estimates computed from list prices in `src/otel_genai_router/pricing.py`, not billed
  amounts. The free tier bills 0.
- Every price in `pricing.py` (`verified_official=True`) was confirmed on 2026-12-16 against the
  official Gemini API / AI Studio pricing doc (`https://aistudio.google.com/docs/pricing.md`):
  `gemini-3.5-flash-lite` at `$0.30` input / `$2.50` output per 1M tokens, and `gemini-3.8-flash` at
  `$0.75 / $3.75` promotional through 2026-12-31 and `$1.50 / $7.50` standard from 2027-01-01.
  Per-project Free Tier RPM/RPD quotas are not published in that doc and must still be checked at
  https://aistudio.google.com/rate-limit.
- The official pricing doc explicitly states "Output price (including thinking tokens)", so
  `providers/gemini.py` maps output tokens as `candidates + thoughts`. Exact raw `usage_metadata`
  fields printed by `smoke` remain worth checking on `gemini-3.8-flash`.
- SDK call: the adapter uses `client.models.generate_content` with `temperature=0` and
  `max_output_tokens=4096`. `client.interactions.create` exists in the installed `google-genai`
  3.9.0, but its request body is untyped, so it was not used. The choice is isolated in
  `providers/gemini.py`. Which call Google recommends today is unverified.
- Sample size is small: the free-tier live study runs 27 prompts with `--repeats 1` (108 keys
  total across 4 arms; the synthetic fixture uses 2 repeats / 54 keys per arm across 3 arms).
  `summary.json`'s `metadata.note_small_n` computes actual prompt/repeat/arm counts from the rows.
- Span attribute names follow the OpenTelemetry GenAI semantic conventions (status: Development) as
  read on 2026-12-16. They may change.
- Quota limit: free-tier `gemini-3.6-flash` is capped at 20 requests per day per project
  (`quotaId GenerateRequestsPerDayPerProjectPerModel-FreeTier`, resetting 13:30 IST). Under that
  cap, `--repeats 1` across Arms A, B, and C (81 keys) took multi-day runs (`80/81` complete;
  `rsn-09` Arm B pending next reset, Arm D unrun). Paid tier removes this cap for 3+ repeats and Arm D.
- Known grader looseness: `rsn-08` accepts a numeric answer within 0.5, so a non-integer such as
  463.9 would pass. `cls-02`, `cls-05` and `ext-04` (location) have mild answer ambiguity. The
  prompt set is frozen with a pinned hash, so these are disclosed instead of changed.
- The adapter sets a 120 s HTTP timeout per request, and any transport error is recorded as a
  retryable failed call. An early development check on `gemini-3.8-flash` once returned
  `candidates_token_count` as null with `thoughts_token_count` 94; however, across all 27 completed
  live strong calls on `gemini-3.6-flash`, both `candidates_token_count` (`1`–`62` visible tokens)
  and `thoughts_token_count` (`117`–`1,484` tokens) populated consistently (`output_tokens` =
  `candidates + thoughts`).

## Threats to validity

- Small n: 27 prompts x 1 repeat per arm in the free-tier study (`--repeats 1`, no repeat variance).
- Latency metrics differ: benchmark summaries and charts plot **last-request API latency**
  (`latency_ms`, excluding pacing waits and prior retry/backoff sleeps); `total_latency_ms` records
  end-to-end duration including retries/backoff; OTel `router.total_ms` covers the whole span.
- Thinking settings differ: arms A, B and C use the model default level, arm D uses `LOW`, and the
  fast model's default is unchanged.
- Promotional pricing for the strong model ends 2026-12-31. Both price points are reported; promo
  costs apply only to calls made before that date.
- Grader looseness for `rsn-08`, `cls-02`, `cls-05` and `ext-04` is disclosed above, and the output
  format is strict for every arm.
- One provider and 27 domain-neutral prompts.
- `temperature=0` may not make these models deterministic.
- Token accounting (`candidates + thoughts`) matches Google's published pricing rule ("Output price
  (including thinking tokens)") and populated cleanly on all 27 `gemini-3.6-flash` calls, though exact
  internal server billing formulas remain unobservable on `$0` Free Tier calls.
- A resumed run can span several days, and the model may change between them.
- Free-tier daily quota forces one repeat per key (--repeats 1), so there is no repeat variance.
  The strong model is fixed to gemini-3.6-flash for every strong row.

## Results and charts

Live free-tier run (`--repeats 1`, fast `gemini-3.5-flash-lite`, strong `gemini-3.6-flash`;
`80 / 81` keys complete, `26 / 27` prompts matched across Arms A, B, and C; `rsn-09` Arm B pending
daily free-tier reset). All costs are list-price estimates (Free Tier billed `$0`); see
`artifacts/results_table.md` (`80/81`) and `artifacts/matched_26_results_table.md` (`26/27`
matched).

### Matched 26-prompt comparison (`cls-01..09`, `ext-01..09`, `rsn-01..08`)

| Arm | Policy | Keys | Pass rate (95% Wilson CI) | Est. cost promo / std (USD) | Latency P50 / P95 (ms) | Reasoning tokens |
| --- | --- | --- | --- | --- | --- | --- |
| A | Always strong (`gemini-3.6-flash`) | 26 | 26/26 (100.0%) [0.871, 1.000] | $0.046643 / $0.093286 | 24,524 / 101,293 | 11,603 (`96.2%` of output) |
| B | Rule router (fast + strong) | 26 | 25/26 (96.2%) [0.811, 0.993] | $0.019753 / $0.038011 | 1,192 / 74,818 | 4,676 |
| C | Always fast (`gemini-3.5-flash-lite`) | 26 | 21/26 (80.8%) [0.621, 0.915] | $0.003971 / $0.003971 | 2,489 / 6,128 | 0 |

Full `80/81` totals in `artifacts/results_table.md`: Arm A `27/27 (100.0%)` (`12,176` reasoning
tokens of `12,663` output, `$0.048959` promo / `$0.097919` std), Arm B `25/26 (96.2%)`, Arm C
`21/27 (77.8%)`.

Key measured findings from OTel spans and deterministic grades:
- **Cost & latency vs. quality (matched `n=26`):** Rule-based routing cut estimated cost by
  **57.7%** (promo) / **59.3%** (standard) and median API latency by **95.1%** (`24,524 ms` →
  `1,192 ms`, ~20.6x faster) at a `-3.8` percentage-point pass-rate difference (`25/26` vs `26/26`),
  while avoiding Always Fast's collapse on reasoning (`4/8 = 50.0%` matched, `4/9 = 44.4%` full).
- **Hidden thinking-token tax on trivial classification:** All 3 arms scored `9/9 (100.0%)` on
  classification, where `B` and `C` returned `11` total output tokens (`0` reasoning tokens, `993 ms`
  P50 in B, `$0.000017`/call), whereas Always Strong (`A`) generated **`1,922` reasoning tokens**
  (`26,012 ms` P50, `$0.000841`/call promo — ~49x promo / ~98x standard cost).
- **Structural JSON Schema limits (`ext-02`):** In `B` and `C`, `gemini-3.5-flash-lite` returned
  `"2026-05-06T09:30"` instead of `YYYY-MM-DD`, which passed the schema's `{"type": "string"}` check
  (`0` Rule 4 escalations) while failing the deterministic grader (`8/9 = 88.9%` extraction).
- **Live timeout fallback (`rsn-06` Arm B):** `gemini-3.6-flash` hit `504 DEADLINE_EXCEEDED` after
  `119.4 s` and 1 retry, fell back (`provider_error_504`) to `gemini-3.5-flash-lite`, answered in
  `553 ms`, and passed.

![Matched 26-prompt per-task breakdown](artifacts/charts_matched/task_type_breakdown.png)
![Matched 26-prompt cost vs pass rate](artifacts/charts_matched/cost_vs_passrate.png)
![Matched 26-prompt latency P50/P95](artifacts/charts_matched/latency_p50_p95.png)
![Matched 26-prompt routing split](artifacts/charts_matched/routing_split.png)

Charts built from `tests/fixtures/` carry a `"SYNTHETIC FIXTURE"` watermark and are refused in
`artifacts/`. Full-run (`80/81`) charts with `"INCOMPLETE RUN"` watermarks live in
`artifacts/charts/`.

## Layout

```
src/otel_genai_router/   pricing, tracer, router, exporters, smoke, providers/
benchmarks/              prompts.jsonl, graders.py, run_benchmark.py, analyze.py, report.py,
                         make_charts.py, make_task_chart.py
artifacts/               live raw logs, summary JSON, markdown tables, 300 DPI charts
examples/                use_in_another_app.py
scripts/                 make_constraints.py
tests/                   offline tests (fake provider, in-memory exporter)
docs/poster_notes.md     factual poster notes from summary.json
```
