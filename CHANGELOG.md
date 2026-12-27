# Changelog

## 0.2.1

Hardening release: version 0.2.0->0.2.1; README install snippet version synced; README related-crates cross-links; CI: fmt + clippy --all-targets + timeout/concurrency caps; lib unwrap() x2 removed.

## 0.2.0

Breaking: several results change.

- Eigenvalues of matrices above side 200 were the diagonal entries.
- Marchenko-Pastur `cdf` for c > 1 did not reach 1; `cauchy_transform` took
  the wrong root below the support (semicircle too).
- Semicircle `r_transform(z)` is `σ²z`.
- Fisher information is `(4π²/3)∫f³`; Marchenko-Pastur and uniform entropy
  are exact.
- `predict_product` gives the product law, not the sum of cumulants.
- `check_freeness_criterion` centres after taking powers.
- S-transforms work to any order and products stop at the shorter one.
- Unknown values are NaN or empty; sizes are limited.
