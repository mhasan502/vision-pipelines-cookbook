#!/usr/bin/env bash

set -euo pipefail

image_path="${1:-/tmp/image-classification-api-sample.jpeg}"

if [ "$#" -eq 0 ]; then
  curl -fsSL "https://github.com/EliSchwartz/imagenet-sample-images/blob/master/n02950826_cannon.JPEG?raw=true" -o "${image_path}"
fi

curl -X POST -F "file=@${image_path}" http://localhost:8000/predict
