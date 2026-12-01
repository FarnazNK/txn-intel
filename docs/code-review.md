# Engineering and statistical review

Review of main at 959c74d46fa0ec9580cc12736d224025f87ce3ee. Static inspection, not a penetration test or independent experiment.

| Severity | Finding | Status in this PR |
| --- | --- | --- |
| Critical | Anomaly statistics computed over all dates before random split (app/ml/models/anomaly.py) | Open: redesign point-in-time training and serving features |
| High | Churn selects threshold on test labels | Proposed fix: validation-only threshold |
| High | Churn random split overlaps 60-day forward labels | Open: purged chronological split |
| High | Recommendation popularity computed over held-out transactions | Open: global-time split and train-only popularity |
| High | API has no authentication or tenant authorization | Open: local synthetic-only; do not expose service publicly |
| High | SQL agent allowlist is declared but not enforced; read-only is not authorization | Open: restrict DB role and replace free-form queries with scoped structured operations |
| High | Merchant totals multiply with customer/transaction join | Proposed fix: separate aggregation |
| High | KS compares outputs to simulated beta scores rather than model reference | Proposed fix: suppress unsupported KS and report unavailable |
| Medium | PSI ignores values outside reference range | Proposed fix: infinite outer bins |
| Medium | Unbounded request parameters and nonfinite features | Proposed fix: validation |
| Medium | Inference uses heuristic thresholds | Open: persist and consume validated policy |
| Medium | Archived chart provenance and research artifact reproducibility | Open: publish original generated plots directly from CI artifact and verify values |

Joblib artifacts must be trusted. Existing tests are not a full security or leakage gate. Proposed regression tests cover bounds, PSI and threshold freezing; integration tests for merchant totals and the remaining issues are still needed. Do not merge until CI passes and changes are reviewed.
