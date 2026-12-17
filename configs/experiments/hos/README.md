# Analytical-summary (HOS) configs

- `hos_npe_compressor_*.yaml` / `hos_npe_budget_*.yaml` — the representative two-stage runs
  (StatsCompressorNoPatch → NPE) for PS, ℓ₁, HOS and HOS+scattering.
- `hos_compressor.yaml`, `hos_posterior.yaml` — the earlier `cosmoford/hos_compressor.py` variants.
- `ps_*.yaml` — legacy `cosmoford.models.RegressionModel` with HOS / scattering features added
  to (or replacing) the CNN.
- `ablation/` — the statistic ablation behind `ablation_study.md` (feature families, number of
  scales, SNR ranges, scattering J/L/pooling/geometry, PS normalization). `*_matrix.yaml` and
  `ablation_repeats.yaml` are run lists, not Lightning configs.

Note: configs that use the power spectrum set `ps_normalization: log` (log10 only), which is how
these experiments were run. The model default, `fixed_zscore`, is the original CNN+PS behaviour.
