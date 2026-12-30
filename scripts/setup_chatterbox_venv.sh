#!/bin/bash
# Create the isolated sidecar venv for Chatterbox TTS.
#
# chatterbox-tts pins transformers==5.2.0, which conflicts with the main Koel
# venv (transformers==4.57.3 for qwen-tts). This venv runs as a subprocess
# spawned by the ChatterboxBackend and never shares an interpreter with the
# main server.
#
# Usage:
#   bash scripts/setup_chatterbox_venv.sh [--main-venv /path] [--venv-dir /path]
#
# --main-venv  Path to the main Koel venv (auto-detected if not specified).
# --venv-dir   Where to create the chatterbox venv
#              (default: ~/.koel/chatterbox_venv).
#              Set to /opt/koel/.koel/chatterbox_venv when installing as the
#              koel system user (whose home is /opt/koel).
#
# The resulting Python binary path must match KOEL_CHATTERBOX_PYTHON
# (default: ~/.koel/chatterbox_venv/bin/python).
#
# torch is stripped from the chatterbox venv and inherited from the main venv
# via a .pth file, avoiding a duplicate ~5 GB torch install.

set -e

VENV_DIR="${HOME}/.koel/chatterbox_venv"
MAIN_VENV=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --venv-dir)
            VENV_DIR="$2"
            shift 2
            ;;
        --main-venv)
            MAIN_VENV="$2"
            shift 2
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 1
            ;;
    esac
done

if [[ -z "$MAIN_VENV" ]]; then
    if [[ -n "$VIRTUAL_ENV" ]]; then
        MAIN_VENV="$VIRTUAL_ENV"
    elif [[ -d "/opt/koel/.venv" ]]; then
        MAIN_VENV="/opt/koel/.venv"
    elif [[ -d "${HOME}/Projects/Koel/.venv" ]]; then
        MAIN_VENV="${HOME}/Projects/Koel/.venv"
    else
        echo "ERROR: could not find main Koel venv. Pass --main-venv /path/to/venv" >&2
        exit 1
    fi
fi

MAIN_SITE=$("${MAIN_VENV}/bin/python" -c "import site; pkgs=[p for p in site.getsitepackages() if 'site-packages' in p]; print(pkgs[0])")
if [[ -z "$MAIN_SITE" ]]; then
    echo "ERROR: could not determine site-packages for ${MAIN_VENV}" >&2
    exit 1
fi

echo "Main venv      : ${MAIN_VENV}"
echo "Main site      : ${MAIN_SITE}"
echo "Chatterbox env : ${VENV_DIR}"
echo ""

echo "Creating chatterbox sidecar venv..."
# Use the same Python binary as the main venv to guarantee ABI compatibility
"${MAIN_VENV}/bin/python" -m venv "${VENV_DIR}"

echo "Upgrading pip..."
"${VENV_DIR}/bin/pip" install --upgrade pip --quiet

echo "Installing chatterbox-tts (transformers==5.2.0 + deps)..."
"${VENV_DIR}/bin/pip" install "chatterbox-tts" --quiet

CHATTERBOX_SITE=$("${VENV_DIR}/bin/python" -c "import site; pkgs=[p for p in site.getsitepackages() if 'site-packages' in p]; print(pkgs[0])")

# Strip torch + CUDA packages installed by chatterbox-tts deps.
# The main venv's torch is inherited via the .pth file added below,
# avoiding a duplicate ~5 GB install and CUDA version mismatches.
echo "Removing torch + CUDA packages (will inherit from main venv)..."
"${VENV_DIR}/bin/pip" uninstall -y \
    torch torchaudio torchvision \
    nvidia-cublas-cu13 nvidia-cuda-cupti-cu13 nvidia-cuda-nvrtc-cu13 \
    nvidia-cuda-runtime-cu13 nvidia-cudnn-cu13 nvidia-cufft-cu12 \
    nvidia-cufile-cu13 nvidia-curand-cu10 nvidia-cusolver-cu12 \
    nvidia-cusparse-cu12 nvidia-cusparselt-cu13 nvidia-nccl-cu13 \
    nvidia-nvjitlink-cu13 nvidia-nvshmem-cu13 nvidia-nvtx-cu13 \
    cuda-toolkit cuda-bindings cuda-pathfinder \
    2>/dev/null || true
# Also remove stray directories not tracked by pip
rm -rf "${CHATTERBOX_SITE}/torch" "${CHATTERBOX_SITE}/torchaudio" \
       "${CHATTERBOX_SITE}/torchgen" "${CHATTERBOX_SITE}/functorch" \
       "${CHATTERBOX_SITE}/nvidia" "${CHATTERBOX_SITE}/cuda" 2>/dev/null || true
echo "${MAIN_SITE}" > "${CHATTERBOX_SITE}/koel_main_venv.pth"
echo "Added .pth: ${CHATTERBOX_SITE}/koel_main_venv.pth → ${MAIN_SITE}"

echo ""
echo "Verifying imports..."
"${VENV_DIR}/bin/python" -c "from chatterbox.tts_turbo import ChatterboxTurboTTS; print('  chatterbox.tts_turbo OK')"
"${VENV_DIR}/bin/python" -c "from chatterbox.tts import ChatterboxTTS; print('  chatterbox.tts OK')"
"${VENV_DIR}/bin/python" -c "from chatterbox.mtl_tts import ChatterboxMultilingualTTS; print('  chatterbox.mtl_tts OK')"

echo ""
echo "Chatterbox sidecar venv ready at: ${VENV_DIR}"
echo "Set KOEL_CHATTERBOX_PYTHON=${VENV_DIR}/bin/python in your environment."
