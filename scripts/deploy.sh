#!/bin/bash
# Deploy Koel source changes to /opt/koel and restart the service.
set -e

SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DST=/opt/koel

echo "Syncing source files..."
# rsync the entire koel package and cli — picks up any new or changed files
sudo rsync -a --delete \
    --exclude='__pycache__' --exclude='*.pyc' --exclude='*.pyo' \
    "$SRC/koel/" "$DST/koel/"
sudo rsync -a --delete \
    --exclude='__pycache__' --exclude='*.pyc' --exclude='*.pyo' \
    "$SRC/cli/" "$DST/cli/"
sudo cp "$SRC/pyproject.toml" "$DST/pyproject.toml"

echo "Syncing dependencies..."
REQ_TMP=$(mktemp)
python3 - "$DST/pyproject.toml" > "$REQ_TMP" <<'EOF'
import sys, tomllib
with open(sys.argv[1], "rb") as f:
    p = tomllib.load(f)
deps = list(p["project"]["dependencies"])
for extra in p["project"].get("optional-dependencies", {}).values():
    deps += extra
# exclude self-referential extras e.g. koel[parler,veena,qwen]
print("\n".join(d for d in deps if not d.lower().startswith("koel")))
EOF
sudo /opt/koel/.venv/bin/pip install -r "$REQ_TMP" --upgrade --quiet
rm "$REQ_TMP"

# Note: the indic-parler sidecar venv (/opt/koel/.koel/parler_venv/) is not
# updated here — its deps are pinned and only change when setup_parler_venv.sh
# is re-run manually. The worker script is rsync'd above with the rest of koel/.

echo "Restarting service..."
sudo systemctl restart koel

echo "Status:"
sudo systemctl status koel --no-pager
