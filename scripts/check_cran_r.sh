#!/usr/bin/env bash
set -euo pipefail

# [PLANNED] CRAN-readiness check script for R package (crates/icso-r + R/)
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if ! command -v R >/dev/null 2>&1; then
  echo "[PLANNED / SKIPPED - MISSING ARTIFACT: R binary not found]"
  exit 0
fi

cd "${ROOT_DIR}"
R CMD build .
R CMD check --as-cran icso_0.1.0.tar.gz
