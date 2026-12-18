# Quantum-Safe Hybrid Authentication for Constrained Distributed Systems

Code and data for the paper *"Quantum-Safe Hybrid Authentication for Constrained Distributed Systems: A Learning-Augmented, Latency- and Resource-Aware Approach."*

The repository contains:

| File | Purpose |
|---|---|
| `sim.py` | HyPACE compositional latency model, the reference emulator, the six authentication families (C1–C6), primitive-cost tables and link profiles |
| `exp_a.py` | Latency characterisation, the scenario dataset, and Method A (gradient-boosted quantile regression with HyPACE features and split-conformal calibration, leave-one-device-out evaluation) |
| `exp_b.py` | Method B: shielded LinUCB crypto-agility controller, baselines and ablations (10 seeds × 3 devices; 400,000 emulated handshakes per outcome pool) |
| `figs.py` | Reproduces every figure in the paper |
| `res_a.json`, `res_b.json` | Results used for all tables and figures (floats rounded to 5 significant digits; CCDF samples thinned to every 4th point) |
| `sensitivity.py`, `sens_control.py`, `fastsend.c` | Sensitivity to the assumed parameters (Section 3.4, Table 10); run order in `SENSITIVITY.md` |
| `res_sens.json`, `res_ctrl.json` | Results behind Table 10 |
| `fig6_tikz.tex` | LaTeX source of Figure 6, drawn from `res_b.json` |
| `exp_b_noC4.py`, `res_b_noC4.json` | Method B repeated without C4 (FN-DSA), because FIPS 206 is not yet published (Section 3.3, Table 9) |

## Requirements

Python 3.10+ and the packages in `requirements.txt`:

```bash
pip install -r requirements.txt
```

## Reproducing the results

```bash
python exp_a.py     # characterisation + Method A  -> res_a.json, train_rows.pkl  (~5 min on a laptop CPU)
python exp_b.py     # Method B controller           -> res_b.json                  (~5 min)
python figs.py      # figures fig1.png ... fig6.png
```

All experiments use fixed random seeds.

## Important note on the data

All results are produced by a **calibrated simulation**, not by hardware measurements. Measured anchors are the RP2040 (Cortex-M0+) ML-KEM/ML-DSA latencies of Chhetri et al. (arXiv:2603.19340) and the Raspberry Pi 4 liboqs throughputs reported by Berger et al. (arXiv:2503.10238). Every other parameter is an explicit modelling assumption and is listed in `sim.py` and in Tables 3–4 of the paper. To validate on hardware, replace the emulator in `sim.simulate()` with measured handshake traces.

## Changes in v1.1

- `exp_b.py` draws session outcomes from 400,000 handshakes per pool instead of 20,000, and `res_b.json` is updated. On the RP2040 the smaller pools left enough sampling error to change the ranking of two near-tied families.
- The sensitivity analysis was added.
- Method B was repeated without C4; the advantage of the controller over the optimiser disappears in that case.

## Citation

If you use this code, please cite the paper (citation details will be added on publication).

## License

MIT (see `LICENSE`).

## Revision (v1.2): validation and stronger baselines

| File | Purpose |
|---|---|
| `validate_hypace.py` | Validates HyPACE's flight-and-timer model against measured TLS 1.3 handshakes (Paquin, Stebila & Tamvada, PQCrypto 2020, doi:10.1007/978-3-030-44223-1_5). |
| `paquin2020_measured_quantiles.csv` | Their published median (percent05) and p95 (percent095) handshake times, read from github.com/xvzcf/pq-tls-benchmark (emulation-exp/data/sig), rounded to 0.01 ms. |
| `exp_a2.py` | Experiment A plus stronger baselines (HyPACE + conformal, linear quantile regression, heteroscedastic Gaussian GBR); writes `res_a2.json`. |
| `exp_b2.py` | Experiment B plus stronger bandit baselines (LinTS, epsilon-greedy, Lagrangian LinUCB); writes `res_b2.json`. |

Run `python validate_hypace.py`, then `python exp_a.py` (creates `train_rows.pkl`), `python exp_a2.py` and `python exp_b2.py`. The original policies and predictors reproduce the v1.0 results exactly; the new baselines use separate random streams.

Note: `exp_b2.py` reruns Method B with 20,000 emulated handshakes per outcome pool, as in the JPDC manuscript; `exp_b.py` (v1.1) uses 400,000.
