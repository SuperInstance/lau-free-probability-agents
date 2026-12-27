# Thor proving ground — lau-free-probability-agents 0.2.0

Measured 2026-12-26 (AKST) on two boxes, `CARGO_BUILD_JOBS=2`, sequential:
ProArt (WSL, x86_64, cargo 1.93.1) and Jetson AGX Thor (aarch64, cargo 1.100.1).
Reproduce: `cargo run --example proving_ground` (deterministic, seeded/fixed inputs).

| check | ProArt | Thor |
|---|---|---|
| tests passed | 143 | 143 |
| test exit | 0 | 0 |
| clippy --all-targets -D warnings exit | 0 | 0 |
| fmt --check exit | 0 | 0 |
| cargo test wall (incl. compile/contention) | 50s | 29s |

Proving-ground example output (parity: **MATCH**):

```
ProArt: PROVING lau-free-probability-agents pdf0=0.318309886 m4=2.000000000 mp_max=2.914213562 k2=1.000000000 checksum=6232523448
Thor:   PROVING lau-free-probability-agents pdf0=0.318309886 m4=2.000000000 mp_max=2.914213562 k2=1.000000000 checksum=6232523448
```

License: MIT (manifest + LICENSE file checked). Metadata: homepage,
documentation (docs.rs), readme, keywords, categories completed 2026-12-26.
