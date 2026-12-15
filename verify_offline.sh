#!/bin/sh
set -eu
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
    python3 -m venv .venv
fi
PY=.venv/bin/python
"$PY" -m pip install --disable-pip-version-check --no-cache-dir --no-index --find-links wheelhouse -r requirements-macos-arm64-py313.lock --quiet
"$PY" -m pytest -q
"$PY" -m scripts.check_package
"$PY" -m scripts.validate_outputs --mode all --exp_name demo
"$PY" -m scripts.run_batch --mode all --exp_name replay --enable_video --mock_llm --mock_media --no-enable_web_search
"$PY" -m scripts.validate_outputs --mode all --exp_name replay
"$PY" -m scripts.preview --exp_name replay
printf '\n%s\n' "复测通过，打开 outputs/replay/index.html 查看结果。"
