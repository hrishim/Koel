#!/bin/bash
# Install the audio.cpp runtime and the Drama 3 English + Hindi weights for Koel.
#
#   bash scripts/setup_drama3.sh                                  # personal install in ~/.koel
#   sudo -u koel env HOME=/opt/koel KOEL_MODELS_DIR=/opt/koel/models \
#       bash scripts/setup_drama3.sh                              # system service
#
# Set DRAMA3_GGUF=/path/to/file.gguf to copy weights that are already downloaded.
set -euo pipefail

VERSION=v0.9.9
BASE=https://github.com/0xShug0/audio.cpp/releases/download/$VERSION
RUNTIME=${KOEL_AUDIOCPP_DIR:-$HOME/.koel/audiocpp}
MODEL_DIR=${KOEL_MODELS_DIR:-$HOME/.koel/models}/drama3
GGUF=drama3-en-hi-rtx4080_q4k_primary.gguf
SHA256=66f6fdaa0129360b362d243528fb7a092f014c4a1f33ab07900ac1a1399a70ab

mkdir -p "$RUNTIME" "$MODEL_DIR"

if [ ! -x "$RUNTIME/audiocpp_server" ]; then
    echo "Installing audio.cpp $VERSION in $RUNTIME (~0.9 GB download)..."
    TMP=$(mktemp -d)
    trap 'rm -rf "$TMP"' EXIT
    curl -fL --retry 3 -o "$TMP/cudart.tgz" "$BASE/audio-$VERSION-cudart-ubuntu-x64-cuda12.8.tar.gz"
    curl -fL --retry 3 -o "$TMP/bin.tgz" "$BASE/audio-$VERSION-bin-ubuntu-x64-cuda12.8-colab.tar.gz"
    tar xzf "$TMP/cudart.tgz" -C "$RUNTIME"
    tar xzf "$TMP/bin.tgz" -C "$RUNTIME"
fi

if [ ! -f "$MODEL_DIR/$GGUF" ]; then
    echo "Installing weights in $MODEL_DIR (14.4 GB)..."
    if [ -n "${DRAMA3_GGUF:-}" ]; then
        cp "$DRAMA3_GGUF" "$MODEL_DIR/$GGUF.part"
    else
        curl -fL --retry 3 -C - -o "$MODEL_DIR/$GGUF.part" \
            "https://huggingface.co/ps-naman/drama-3-en-hi-gguf/resolve/main/$GGUF"
    fi
    echo "$SHA256  $MODEL_DIR/$GGUF.part" | sha256sum -c -
    mv "$MODEL_DIR/$GGUF.part" "$MODEL_DIR/$GGUF"
fi
echo "Done."
