#!/bin/bash
# Create the isolated sidecar venv for indic-parler.
#
# parler-tts==0.2.2 requires transformers==4.46.1, which conflicts with
# qwen-tts (transformers==4.57.3) in the main Koel venv.  This venv is
# launched as a subprocess by the IndicParlerBackend and never shares an
# interpreter with the main server.
#
# Usage:
#   bash scripts/setup_parler_venv.sh [--main-venv /path/to/koel/venv] [--venv-dir /path/to/parler_venv]
#
# --main-venv  Path to the main Koel venv (auto-detected from VIRTUAL_ENV or
#              common locations if not specified).
# --venv-dir   Where to create the parler venv (default: ~/.koel/parler_venv).
#              Set this to /opt/koel/.koel/parler_venv when installing as the
#              koel system user (whose home is /opt/koel).
#
# The resulting Python binary path must match KOEL_PARLER_PYTHON (default:
# ~/.koel/parler_venv/bin/python — resolves to /opt/koel/.koel/parler_venv
# when running as the koel service user).
#
# The script creates the parler venv and adds a .pth file so it inherits
# torch and other large packages from the main Koel venv (avoiding a
# duplicate ~3 GB torch download).  parler-tts and transformers==4.46.1 are
# installed directly in the parler venv and take precedence over the main
# venv versions.

set -e

VENV_DIR="${HOME}/.koel/parler_venv"
MAIN_VENV=""

# Parse args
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

# Auto-detect main venv from VIRTUAL_ENV or common locations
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

# Find main venv's site-packages (first non-empty result)
MAIN_SITE=$("${MAIN_VENV}/bin/python" -c "import site; pkgs=[p for p in site.getsitepackages() if 'site-packages' in p]; print(pkgs[0])")
if [[ -z "$MAIN_SITE" ]]; then
    echo "ERROR: could not determine site-packages for ${MAIN_VENV}" >&2
    exit 1
fi

echo "Main venv : ${MAIN_VENV}"
echo "Main site : ${MAIN_SITE}"
echo "Parler env: ${VENV_DIR}"
echo ""

echo "Creating parler sidecar venv..."
# Use the same Python binary as the main venv to guarantee ABI compatibility
"${MAIN_VENV}/bin/python" -m venv "${VENV_DIR}"

echo "Upgrading pip..."
"${VENV_DIR}/bin/pip" install --upgrade pip --quiet

echo "Installing parler-tts==0.2.2 + transformers==4.46.1..."
"${VENV_DIR}/bin/pip" install \
    "parler-tts==0.2.2" \
    "transformers==4.46.1" \
    "numpy" \
    --use-deprecated=legacy-resolver \
    --quiet

# Add a .pth file so the parler venv inherits torch (and other large packages)
# from the main Koel venv.  The parler venv's own site-packages are earlier
# in sys.path, so parler-tts and transformers==4.46.1 installed above take
# precedence over whatever is in the main venv.
PARLER_SITE=$("${VENV_DIR}/bin/python" -c "import site; pkgs=[p for p in site.getsitepackages() if 'site-packages' in p]; print(pkgs[0])")

# parler-tts's transitive deps pull in a torch + CUDA bundle that may not match
# the system CUDA driver.  Remove all of it so the main venv's torch (inherited
# via .pth below) is used instead — avoiding a duplicate install and version mismatch.
echo "Removing torch + CUDA packages pulled in by parler-tts deps (will use main venv torch)..."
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
rm -rf "${PARLER_SITE}/torch" "${PARLER_SITE}/torchaudio" \
       "${PARLER_SITE}/torchgen" "${PARLER_SITE}/functorch" \
       "${PARLER_SITE}/nvidia" "${PARLER_SITE}/cuda" 2>/dev/null || true
echo "${MAIN_SITE}" > "${PARLER_SITE}/koel_main_venv.pth"
echo "Added .pth: ${PARLER_SITE}/koel_main_venv.pth → ${MAIN_SITE}"

echo ""
echo "Verifying imports..."
"${VENV_DIR}/bin/python" -c "
import transformers, parler_tts, torch
print(f'  transformers : {transformers.__version__}')
print(f'  parler_tts   : {parler_tts.__version__}')
print(f'  torch        : {torch.__version__}')
print(f'  CUDA available: {torch.cuda.is_available()}')
"

echo ""
echo "Parler sidecar venv ready: ${VENV_DIR}/bin/python"
