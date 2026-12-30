#!/usr/bin/env bash
# Koel TTS Server — setup script for Ubuntu Linux
# Run as root from the Koel project directory:
#   sudo bash scripts/setup.sh
set -euo pipefail

INSTALL_DIR="/opt/koel"
MODELS_DIR="/opt/koel/models"
KOEL_USER="koel"
SERVICE_NAME="koel"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Colours
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

info()  { echo -e "${GREEN}[koel]${NC} $*"; }
warn()  { echo -e "${YELLOW}[koel]${NC} $*"; }

# ── 1. Root check ─────────────────────────────────────────────────────────────
if [[ "$EUID" -ne 0 ]]; then
    echo "Please run as root: sudo bash scripts/setup.sh"
    exit 1
fi

info "Installing Koel from: $REPO_DIR"

# ── 2. System dependencies ────────────────────────────────────────────────────
info "Installing system packages..."
apt-get update -qq
apt-get install -y \
    python3 \
    python3-venv \
    python3-pip \
    sox \
    ffmpeg \
    git

# ── 3. Create koel system user ────────────────────────────────────────────────
if ! id "$KOEL_USER" &>/dev/null; then
    info "Creating system user: $KOEL_USER"
    useradd --system --shell /bin/false --home-dir "$INSTALL_DIR" "$KOEL_USER"
else
    warn "User '$KOEL_USER' already exists, skipping"
fi

# ── 4. Install directory ──────────────────────────────────────────────────────
info "Setting up install directory: $INSTALL_DIR"
mkdir -p "$INSTALL_DIR"
mkdir -p "$MODELS_DIR"

# Copy project files (or symlink if running from /opt/koel already)
if [[ "$REPO_DIR" != "$INSTALL_DIR" ]]; then
    info "Copying project files to $INSTALL_DIR..."
    rsync -a --exclude='.venv' --exclude='__pycache__' --exclude='.git' \
        "$REPO_DIR/" "$INSTALL_DIR/"
fi

chown -R "$KOEL_USER:$KOEL_USER" "$INSTALL_DIR"

# ── 5. Python virtual environment ─────────────────────────────────────────────
info "Creating Python virtual environment..."
python3.12 -m venv "$INSTALL_DIR/.venv"
"$INSTALL_DIR/.venv/bin/pip" install --upgrade pip -q

info "Installing Koel and all backend dependencies (this may take several minutes)..."
"$INSTALL_DIR/.venv/bin/pip" install -e "$INSTALL_DIR[all]" -q

# f5-tts pulls in torchcodec from PyPI, which is compiled against a different
# PyTorch/FFmpeg combination than what is installed on this system. Koel's
# F5-TTS backend bypasses torchaudio.load with a soundfile patch, so
# torchcodec is not needed at runtime.
info "Removing torchcodec (incompatible with system FFmpeg; not needed by Koel)..."
"$INSTALL_DIR/.venv/bin/pip" uninstall torchcodec -y 2>/dev/null || true

chown -R "$KOEL_USER:$KOEL_USER" "$INSTALL_DIR/.venv"

# ── 6. Sidecar venvs ─────────────────────────────────────────────────────────
# indic-parler runs in an isolated subprocess with its own venv
# (parler-tts==0.2.2 + transformers==4.46.1) to avoid a version conflict
# with qwen-tts (transformers==4.57.3).
#
# The koel service user's home is $INSTALL_DIR, so KOEL_PARLER_PYTHON
# defaults to $INSTALL_DIR/.koel/parler_venv/bin/python.
PARLER_VENV_DIR="$INSTALL_DIR/.koel/parler_venv"
info "Creating indic-parler sidecar venv at $PARLER_VENV_DIR..."
bash "$INSTALL_DIR/scripts/setup_parler_venv.sh" \
    --venv-dir "$PARLER_VENV_DIR" \
    --main-venv "$INSTALL_DIR/.venv"

CHATTERBOX_VENV_DIR="$INSTALL_DIR/.koel/chatterbox_venv"
info "Creating chatterbox sidecar venv at $CHATTERBOX_VENV_DIR..."
bash "$INSTALL_DIR/scripts/setup_chatterbox_venv.sh" \
    --venv-dir "$CHATTERBOX_VENV_DIR" \
    --main-venv "$INSTALL_DIR/.venv"

chown -R "$KOEL_USER:$KOEL_USER" "$INSTALL_DIR/.koel"

# ── 7. systemd service ────────────────────────────────────────────────────────
info "Installing systemd service..."
cp "$INSTALL_DIR/systemd/koel.service" /etc/systemd/system/koel.service
systemctl daemon-reload
systemctl enable "$SERVICE_NAME"

# ── 8. Download model weights ─────────────────────────────────────────────────
info "Downloading model weights to $MODELS_DIR (this will take a while)..."

KOEL_BIN="$INSTALL_DIR/.venv/bin/koel"

info "Downloading veena..."
KOEL_MODELS_DIR="$MODELS_DIR" "$KOEL_BIN" pull veena

info "Downloading qwen3-tts..."
KOEL_MODELS_DIR="$MODELS_DIR" "$KOEL_BIN" pull qwen3-tts

info "Downloading chatterbox-turbo..."
KOEL_MODELS_DIR="$MODELS_DIR" "$KOEL_BIN" pull chatterbox-turbo

info "Downloading f5-tts..."
KOEL_MODELS_DIR="$MODELS_DIR" "$KOEL_BIN" pull f5-tts

# Last, and allowed to fail: its owners require a Hugging Face login and accepted terms
info "Downloading indic-parler..."
PARLER_SKIPPED=""
if ! KOEL_MODELS_DIR="$MODELS_DIR" "$KOEL_BIN" pull indic-parler; then
    PARLER_SKIPPED=1
fi

chown -R "$KOEL_USER:$KOEL_USER" "$MODELS_DIR"

# ── 9. Done ───────────────────────────────────────────────────────────────────
echo ""
info "Setup complete!"
echo ""
echo "  Next steps:"
echo "  1. Start the server:"
echo "       systemctl start koel"
echo ""
echo "  2. Check status:"
echo "       systemctl status koel"
echo "       journalctl -u koel -f"
if [[ -n "$PARLER_SKIPPED" ]]; then
    echo ""
    warn "Indic Parler was skipped because its download failed."
    echo "  It covers Tamil, Telugu, Kannada and other Indian languages. To add it, accept"
    echo "  the terms at https://huggingface.co/ai4bharat/indic-parler-tts and run:"
    echo "       sudo -u $KOEL_USER env HOME=$INSTALL_DIR HF_TOKEN=hf_your_token KOEL_MODELS_DIR=$MODELS_DIR $KOEL_BIN pull indic-parler"
fi
