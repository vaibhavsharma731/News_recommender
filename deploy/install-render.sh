#!/usr/bin/env bash
set -eu
python -m pip install -r requirements-serving.txt
if [ "${NEWSREC_LIVE_BACKEND:-}" = cpu ]; then
    python -m pip install --index-url https://download.pytorch.org/whl/cpu torch
    python -m pip install sentence-transformers gliner==0.2.30 sentencepiece
fi
