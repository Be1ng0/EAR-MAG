#!/bin/sh
set -eu
cd "$(dirname "$0")"
PY=python3
if [ -x .venv/bin/python ]; then PY=.venv/bin/python; fi
"$PY" - <<'PY'
import sys
def deny_network(event,args):
    if event in ("socket.connect","socket.getaddrinfo","socket.sendto"):
        raise RuntimeError("Local pilot does not permit network access")
sys.addaudithook(deny_network)
from config import Config
from schemas.prediction_io import MODES
from scripts.build_bus_pilot import DATA,EXP
from scripts.run_batch import run
from scripts.validate_outputs import main as audit
from scripts.preview import preview
from scripts.bus_evidence import main as evidence
cfg=Config.load(mock_llm=True,mock_media=True,enable_video=False,enable_web_search=False)
if cfg.embedding_model:
    raise RuntimeError("Disable remote embeddings before pilot")
for mode in MODES:
    if run(cfg,DATA,EXP,mode):
        raise RuntimeError(mode)
sys.argv=["validate_outputs","--exp_name",EXP.name,"--data",str(DATA)]
audit()
preview(DATA,EXP)
evidence()
PY
