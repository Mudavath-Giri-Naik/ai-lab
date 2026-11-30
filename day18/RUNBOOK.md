# Day 18 operational runbook

Scope: single-worker local training policy assistant. The corpus contains the 20 training policies from the earlier RAG lab. Use HTTPS, managed secrets, shared rate-limit state and appropriate access control before public deployment. The current rate limiter and circuit state are per process; do not scale workers without shared enforcement.

## Alert thresholds (proposed, not production measurements)

| Signal | Trigger | Action | Owner |
|---|---|---|---|
| Availability | health fails twice in 1 min | inspect container logs and restart if safe | service owner |
| Error rate | 5xx > 5% over 5 min | check provider status and circuit state | on-call engineer |
| p95 latency | > 3 seconds for 5 min | inspect retrieval and generation separately | on-call engineer |
| Cost | daily cost > 2x established baseline | review provider usage and token budgets | AI owner |
| Quality | <27/30 on regression suite | block release and inspect failing questions | AI/QA owner |
| Unauthorized access | suspected key leak or unexpected access | revoke credentials, inspect audit logs | security owner |

The API reports local request counts, errors, degraded responses and rolling p95 at /metrics. Latency is measured to response headers, not the end of a streamed response. Provider cost alerts need external usage data; the table defines proposed thresholds, not configured alert rules.

## Incident actions
1. Confirm /health, /metrics and recent status logs without exposing the bearer token.
2. For 429, respect Retry-After and lower demand; do not increase retries blindly.
3. For 5xx or timeout, use the circuit breaker, fallback and cited local response. Check provider availability before resetting circuits.
4. For a bad model or prompt release, restore the previous known-good Git commit, model configuration and lockfile together. Rebuild the immutable image, run tests and evals, then switch traffic. Keep the old image until health and correctness checks pass. Never roll back secrets to revoked values.
5. Record start/end time, observed impact, root cause, fix and prevention. Verify 30 labelled questions and auth/rate-limit checks after recovery.

## Version release checklist
- Record Git commit, prompt version, primary/fallback model identifiers, dependency lock and policy corpus version.
- Require CI tests, 27/30 answer gate and Docker smoke check before promoting.
- Confirm the provider is allowed to process the training corpus. Keep secrets in environment variables or a secret manager, not the image.
- Do not claim a hosted CI run or production deployment until it is observed.
