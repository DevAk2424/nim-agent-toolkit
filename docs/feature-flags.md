# Feature-flag rollouts

A feature flag rollout moves a percentage of traffic to a new code path
in stages. This project's sibling (the feature-flag platform) measured
flag-propagation latency on its sandbox relay: 30 samples observed,
p50 20.5 ms, p95 75 ms. Those numbers are a sandbox-relay profile,
not Kafka latency.
