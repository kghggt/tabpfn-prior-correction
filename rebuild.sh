#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
sha256sum -c design.sha256
sha256sum -c sweep.sha256
sha256sum -c interval.sha256
sha256sum -c temporal.sha256
python -m unittest discover -s tests -v
python analyze.py --audit
python verify_scores.py
python secondary.py
python exploratory.py
python render.py
python replay_tables.py
python additions.py follow sweep
python verify_extra.py
python ranges.py
python transfer.py
python extend_tables.py
python gap_check.py
python gap_check.py --verify
python stress.py
python stress.py --verify
python transfer.py --verify
python extend_tables.py --verify
python extended_render.py
python audit/interval_check.py
python cert_audit.py
python check_certificate.py
python pilot_study.py
python fallback_check.py
python pilot_frequency.py
python pilot_frequency.py --verify
python temporal_eval.py
python rival_check.py
python rival_check.py --verify
python cert_audit.py --verify
python pilot_study.py --verify
python temporal_eval.py --verify
python evidence.py --raw
if [[ -f ../submission/source/build.sh ]]; then bash ../submission/source/build.sh; fi
