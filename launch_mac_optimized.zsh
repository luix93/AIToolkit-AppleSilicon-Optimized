#!/usr/bin/env zsh
# Launch ostris/ai-toolkit Web UI on macOS WITHOUT `manager update --auto`
# downgrading PyTorch 2.15.0 back to manager/spec.py's 2.13.0 pin.
#
# Usage:
#   ./launch_mac_optimized.zsh [/path/to/ai-toolkit]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
AITK_DIR="${1:-$SCRIPT_DIR/_ai_toolkit}"

if [[ ! -d "$AITK_DIR" ]]; then
  echo "ai-toolkit directory not found at: $AITK_DIR" >&2
  exit 1
fi

export AITK_MPS_OPT="${AITK_MPS_OPT:-1}"
export AITK_MPS_CONVROT_BWD="${AITK_MPS_CONVROT_BWD:-w8a16_pack}"

cd "$AITK_DIR"
exec "$AITK_DIR/.venv/bin/python" -m manager launch
