#!/usr/bin/env bash
set -euo pipefail

# [WIP] Release Tagging & 4-Spoke Cargo.toml Dependency Switch Script
# Usage:
#   bash scripts/release_spokes.sh --dry-run   (default, safe inspection)
#   bash scripts/release_spokes.sh --apply     (backs up Cargo.toml -> Cargo.toml.bak, validates)

MODE="${1:---dry-run}"
TAG="v0.1.0"
REPO_URL="https://github.com/chatchawich-c/ICSO-Core.git"
ICSO_DEP="icso-core = { git = \"${REPO_URL}\", tag = \"${TAG}\", default-features = false }"

SPOKES=(
  "/Users/chatchawichchaihong/Documents/StromaCore"
  "/Users/chatchawichchaihong/Documents/InvariaCore"
  "/Users/chatchawichchaihong/Documents/AetioCore"
  "/Users/chatchawichchaihong/Documents/AnemoCore"
)

if [[ "${MODE}" != "--dry-run" && "${MODE}" != "--apply" ]]; then
  echo "Usage: $0 [--dry-run|--apply]" >&2
  exit 1
fi

echo "[RELEASE] mode=${MODE} tag=${TAG} dep=${ICSO_DEP}"
for s in "${SPOKES[@]}"; do
  if [[ -f "${s}/Cargo.toml" ]]; then
    dirty=$(git -C "${s}" status -s 2>/dev/null | wc -l | tr -d ' ')
    echo "[SPOKE_OK] ${s} (dirty_files=${dirty})"
    if [[ "${MODE}" == "--apply" ]]; then
      cp "${s}/Cargo.toml" "${s}/Cargo.toml.bak"
      echo "[APPLIED_BACKUP] ${s}/Cargo.toml.bak (manual/scripted dep injection & cargo check pending remote tag ${TAG})"
    fi
  else
    echo "[PLANNED / SKIPPED - MISSING ARTIFACT: ${s}/Cargo.toml]"
  fi
done
