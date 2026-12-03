#!/usr/bin/env bash
# Build the thesis PDF: copy the source files listed in the appendix, then run XeLaTeX via tectonic.
# Usage: bash thesis/build.sh   (from the repo root or from thesis/)
set -euo pipefail
cd "$(dirname "$0")"
ROOT=..
mkdir -p appendix/src

for f in fgtn_neck.py heads.py make_class_weight.py selfcheck.py \
         ava22_swin-tiny_fgtn_32x2x1-10e.py \
         ava22_swin-tiny_fgtn-ms-acrn-focal_32x2x1-10e.py; do
  cp "$ROOT/projects/fgtn_ava/$f" appendix/src/
done

# Danh mục tài liệu tham khảo theo yêu cầu trình bày (CV 139/ĐT): sinh từ refs.bib
python tools/make_refs.py

if command -v tectonic >/dev/null; then
  tectonic --keep-logs main.tex
else
  latexmk -xelatex -interaction=nonstopmode main.tex
fi
echo "-> thesis/main.pdf"
