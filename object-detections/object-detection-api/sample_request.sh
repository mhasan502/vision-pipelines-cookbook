#!/usr/bin/env bash

set -euo pipefail

image_path="${1:-/tmp/object-detection-api-sample.jpg}"

if [ "$#" -eq 0 ]; then
  curl -fsSL "https://ultralytics.com/images/bus.jpg" -o "${image_path}"
fi

curl -X POST -F "file=@${image_path}" http://localhost:8000/predict
