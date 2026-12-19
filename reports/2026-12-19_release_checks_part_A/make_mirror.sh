#!/bin/bash
# Copy one December model out of views-models (read only there) into a folder of its own.
set -euo pipefail
S=$1; VM=$2; m=$3
R=$S/a8/mirror; D=$R/models/$m
mkdir -p $D/artifacts $D/data/raw $D/data/generated $D/data/processed $D/logs $D/reports $D/notebooks
touch $R/.gitignore
cp $VM/models/$m/main.py $VM/models/$m/README.md $VM/models/$m/requirements.txt $D/ 2>/dev/null || true
mkdir -p $D/configs && cp $VM/models/$m/configs/*.py $D/configs/
cp $VM/models/$m/artifacts/forecasting_delivery_20261216/forecasting_model_* $D/artifacts/
cp $VM/reports/2026-12-16_fao_run/_input/$m/forecasting_datafactory_df.parquet* $D/data/raw/
( cd $D/artifacts && for f in *.pt; do echo "$(cat $f.sha256)  $f" | sha256sum -c - ; done )
