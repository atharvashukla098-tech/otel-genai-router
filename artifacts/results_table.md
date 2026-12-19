## Per arm (INCOMPLETE RUN)

| Arm | Keys | Pass rate | Wilson 95% | Cost promo total (USD) | Cost promo/key (USD) | Cost standard total (USD) | Cost standard/key (USD) | Latency P50 (ms) | Latency P95 (ms) | Tokens in | Tokens out | Tokens reasoning | Rows fast | Rows strong | Fallback rows | Validation escalations | Provider fallbacks | HTTP 429 | Retries | Failed keys | Re-attempted keys |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 27 | 27/27 (100.0%) | [0.875, 1.000] | 0.048959 | 0.001813 | 0.097919 | 0.003627 | 23622 | 99798 | 1964 | 12663 | 12176 | 0 | 27 | 0 | 0 | 0 | 1 | 5 | 0 | 4 |
| B | 26 | 25/26 (96.2%) | [0.811, 0.993] | 0.019753 | 0.000760 | 0.038011 | 0.001462 | 1192 | 74818 | 1871 | 5181 | 4676 | 19 | 8 | 1 | 0 | 1 | 0 | 2 | 0 | 0 |
| C | 27 | 21/27 (77.8%) | [0.592, 0.894] | 0.004097 | 0.000152 | 0.004097 | 0.000152 | 2411 | 6121 | 1964 | 1403 | 0 | 27 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

## Per arm and task type (INCOMPLETE RUN)

| Arm | Task type | Keys | Pass rate | Wilson 95% | Cost promo/key (USD) | Cost standard/key (USD) | Latency P50 (ms) | Latency P95 (ms) | Tokens in | Tokens out | Tokens reasoning | Rows fast | Rows strong | Fallback rows | HTTP 429 | Retries | Failed keys | Re-attempted keys |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | classification | 9 | 9/9 (100.0%) | [0.701, 1.000] | 0.000841 | 0.001681 | 26012 | 63313 | 423 | 1933 | 1922 | 0 | 9 | 0 | 0 | 3 | 0 | 0 |
| A | extraction | 9 | 9/9 (100.0%) | [0.701, 1.000] | 0.002182 | 0.004364 | 31328 | 90993 | 596 | 5117 | 4725 | 0 | 9 | 0 | 1 | 2 | 0 | 3 |
| A | reasoning | 9 | 9/9 (100.0%) | [0.701, 1.000] | 0.002417 | 0.004835 | 17561 | 96810 | 945 | 5613 | 5529 | 0 | 9 | 0 | 0 | 0 | 0 | 1 |
| B | classification | 9 | 9/9 (100.0%) | [0.701, 1.000] | 0.000017 | 0.000017 | 993 | 6023 | 423 | 11 | 0 | 9 | 0 | 0 | 0 | 0 | 0 | 0 |
| B | extraction | 9 | 8/9 (88.9%) | [0.565, 0.980] | 0.000138 | 0.000138 | 821 | 1229 | 596 | 427 | 0 | 9 | 0 | 0 | 0 | 0 | 0 | 0 |
| B | reasoning | 8 | 8/8 (100.0%) | [0.676, 1.000] | 0.002294 | 0.004576 | 16595 | 110073 | 852 | 4743 | 4676 | 1 | 8 | 1 | 0 | 2 | 0 | 0 |
| C | classification | 9 | 9/9 (100.0%) | [0.701, 1.000] | 0.000017 | 0.000017 | 2958 | 5619 | 423 | 11 | 0 | 9 | 0 | 0 | 0 | 0 | 0 | 0 |
| C | extraction | 9 | 8/9 (88.9%) | [0.565, 0.980] | 0.000138 | 0.000138 | 2011 | 5442 | 596 | 425 | 0 | 9 | 0 | 0 | 0 | 0 | 0 | 0 |
| C | reasoning | 9 | 4/9 (44.4%) | [0.189, 0.733] | 0.000300 | 0.000300 | 4684 | 6553 | 945 | 967 | 0 | 9 | 0 | 0 | 0 | 0 | 0 | 0 |

## Metadata

- git commit: 8e9555fe51d02ab67dda3c5468a9b9ac9d955c21
- git dirty: False
- prompts sha256: 7af608736268e55bb2ef3578e14907550da37dbef36365448f4e05c90516b81a
- models: gemini-3.5-flash-lite, gemini-3.6-flash
- python: 3.12.10
- thinking level by arm: {"A": null, "B": null, "C": null}
- fixture: False
- coverage: {"arms": {"A": {"keys": 27, "missing_from_union": 0}, "B": {"keys": 26, "missing_from_union": 1}, "C": {"keys": 27, "missing_from_union": 0}}, "complete": false, "matched_keys": 26, "union_keys": 27}
- sample size note: n is small (27 prompts x 1 repeat(s) across 3 arm(s); incomplete coverage across arms); confidence intervals are wide and repeats of the same prompt are not independent samples.
- latency definition: latency_ms per key: sum of the last-request provider call duration of each attempt row (excludes pacing and prior retry/backoff sleeps); latency_total_ms covers retries/backoff when recorded; OTel span duration covers retries, backoff sleeps, and wrapper waits.
- re-attempted keys: {"by_arm": {"A": 4, "B": 0, "C": 0}, "keys": 4}
- cost note: Estimated at published API list price from token counts; not a billed amount.
