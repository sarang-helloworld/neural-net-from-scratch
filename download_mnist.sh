#!/bin/bash
# Downloads MNIST into ./data and unzips it.
set -e
mkdir -p data && cd data
BASE="https://ossci-datasets.s3.amazonaws.com/mnist"
for f in train-images-idx3-ubyte train-labels-idx1-ubyte t10k-images-idx3-ubyte t10k-labels-idx1-ubyte; do
  if [ ! -f "$f" ]; then
    curl -fLO "$BASE/$f.gz"
    gunzip "$f.gz"
  fi
done
echo "Done. Files in $(pwd):"; ls -l
