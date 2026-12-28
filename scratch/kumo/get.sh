#!/bin/bash
# Kumo Tabular (nvidia/Kumo-Tabular, licence OpenMDW-1.1, no sign-up, released Sep 28, 2026; files of commit c5893d4 of Oct 14, 2026) and its code (structured-data-models 0.3.0, Apache-2.0, Nov 20, 2026), both from before the cutoff of the competition (Dec 14, 2026). Everything goes into scratch/kumo, nothing into .venv.
cd "$(dirname "${BASH_SOURCE[0]}")"; B=https://huggingface.co/nvidia/Kumo-Tabular/resolve/c5893d418e162b9f841ae179dc767afefff73831; mkdir -p weights/small weights/medium pkg dl
for f in LICENSE README.md config.json small/classifier.pt medium/classifier.pt; do [ -s weights/$f ] || curl -sfL -m 1500 "$B/$f" -o weights/$f.part && [ -e weights/$f.part ] && mv weights/$f.part weights/$f; done
W=structured_data_models-0.3.0-py3-none-any.whl; [ -s dl/$W ] || curl -sfL -m 300 "$(curl -s https://pypi.org/pypi/structured-data-models/0.3.0/json | tr ',' '\n' | grep -o 'https://files[^"]*py3-none-any.whl' | head -1)" -o dl/$W
[ -d pkg/sdm ] || python -m zipfile -e dl/$W pkg 2>/dev/null || ../../.venv/Scripts/python -m zipfile -e dl/$W pkg
if [ -e SHA256.txt ]; then sha256sum -c SHA256.txt; else sha256sum weights/LICENSE weights/config.json weights/small/classifier.pt weights/medium/classifier.pt dl/$W > SHA256.txt; cat SHA256.txt; fi
# one small library that the package imports (Apache-2.0)
[ -d pkg/safetensors ] || (cd ../.. && uv pip install -q --no-deps --target scratch/kumo/pkg --python .venv/Scripts/python safetensors==0.6.2)
