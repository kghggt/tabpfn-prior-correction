# Certified minimax-regret thresholds for tabular foundation models under prevalence uncertainty

Companion repository for the manuscript

> **Certified minimax-regret thresholds for tabular foundation models under prevalence uncertainty**
> Lingfeng Wang, Ming Li, Jianlong Chang — prepared for *Neurocomputing*

This repository contains the analysis code, tests and aggregate results for the study. It is the replication package referenced in the manuscript's Data and code availability statement. It excludes individual labels, row indices, model checkpoints and original source tables; datasets are identified by OpenML ID or UCI DOI in `panel.csv`, `followup.csv`, `temporal.csv` and `uci_sources.csv`.

## Layout

| Path | Contents |
|---|---|
| `DESIGN.md`, `INTERVAL.md`, `SWEEP.md`, `TEMPORAL.md` | Analysis plans recorded locally before the corresponding evaluations |
| `certified.py`, `interval.py`, `pilot.py`, `pilot_study.py`, `rival_check.py` | Endpoint certificates, interval decisions, pilot-count calculations and rival bounds |
| `results/` | Aggregate result tables (CSV) and check records (JSON) |
| `tests/`, `audit/` | Unit tests and audit outputs |
| `REPLICATION.txt` | Verification commands, study stages and instructions for full inference |

## Verify from the aggregate summaries

The verification commands operate on the supplied numerical summaries and require neither row-level data nor model weights. See `REPLICATION.txt` for the complete list.

```sh
sha256sum -c SHA256SUMS
python -m pip install -r requirements-analysis.txt
python -m unittest discover -s tests -v
python replay_tables.py
python extend_tables.py --verify
```

Full inference additionally requires the provider-authorized model checkpoints and network access to the original OpenML and UCI sources; see `REPLICATION.txt` for details.

## License

The code is licensed under the MIT License (`LICENSE`). The frozen results are made available under the Creative Commons Attribution 4.0 International License (CC BY 4.0), as stated at the end of `LICENSE`.
