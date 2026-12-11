#!/usr/bin/env bash
set -euo pipefail

# Sync icso-core Markdown docs into CoreHub docs/spokes/icso-core/
# Usage: bash scripts/sync_docs_to_corehub.sh [--dry-run|--apply]

MODE="${1:---dry-run}"
SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/docs"
COREHUB_DIR="/Users/chatchawichchaihong/Documents/CoreHub"
DEST_DIR="${COREHUB_DIR}/docs/spokes/icso-core"

FILES=(
  "index.md"
  "Q1_PAPER_OUTLINE.md"
  "ROADMAP_BACKLOG.md"
  "RELEASE_CHECKLIST.md"
  "ECOSYSTEM_ACTION_PLAN.md"
)

if [[ "${MODE}" != "--dry-run" && "${MODE}" != "--apply" ]]; then
  echo "Usage: $0 [--dry-run|--apply]" >&2
  exit 1
fi

if [[ ! -d "${COREHUB_DIR}" ]]; then
  echo "[PLANNED / SKIPPED - MISSING ARTIFACT: ${COREHUB_DIR}]"
  exit 0
fi

echo "[SYNC] mode=${MODE} src=${SRC_DIR} dest=${DEST_DIR}"
if [[ "${MODE}" == "--apply" ]]; then
  mkdir -p "${DEST_DIR}"
fi

for f in "${FILES[@]}"; do
  if [[ -f "${SRC_DIR}/${f}" ]]; then
    echo "[DOC_OK] ${f}"
    if [[ "${MODE}" == "--apply" ]]; then
      cp "${SRC_DIR}/${f}" "${DEST_DIR}/${f}"
    fi
  else
    echo "[MISSING] ${SRC_DIR}/${f}" >&2
    exit 1
  fi
done

echo "SYNC_ICSO_COREHUB_OK"
