#!/usr/bin/env bash
# Stage order for the CACC (arXiv 2610.32235) falsification run. GPU stages run on Modal (one preemptible A100 at a time).
# CPU stages need python3 with numpy+scipy and a checkout of the authors' repo at the pinned commit:
#   git clone https://github.com/drongzzz0/CACC-nips cacc-pinned && git -C cacc-pinned checkout 8fdf207705958fdeaaebaaad153cd045dc4d7e34
set -euo pipefail
cd "$(dirname "$0")"
export CACC_DIR="${CACC_DIR:-$PWD/../../cacc-pinned}"
case "${1:-analyze}" in
  prep)      modal run scripts/modal_app.py --stage prep ;;
  base)      python3 scripts/pipeline.py reqs && modal run scripts/modal_app.py --stage gen --req raw_requests.jsonl --out raw_samples.jsonl.gz ;;
  pools)     python3 scripts/pipeline.py trainsets && python3 scripts/pipeline.py pools ;;
  completions) modal run scripts/modal_app.py --stage gen --req completion_requests.jsonl --out completion_samples.jsonl.gz ;;
  finalize)  python3 scripts/pipeline.py finalize ;;
  train)     modal run scripts/modal_app.py --stage train ;;
  score)     for v in vcand:vcand vzero: vrel:vrel; do modal run scripts/modal_app.py --stage score --name "pairs_${v%%:*}" --adapter "${v##*:}"; done ;;
  analyze)   python3 scripts/analyze.py && python3 scripts/stats.py && python3 scripts/audit.py ;;
  falsify)   python3 scripts/falsify.py ;;   # needs only results/perq_*.csv
  *) echo "usage: run.sh prep|base|pools|completions|finalize|train|score|analyze|falsify"; exit 2 ;;
esac
