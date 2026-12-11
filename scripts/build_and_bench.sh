#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="/tmp/icso_venv"
WHEEL_DIR="${ROOT_DIR}/target/wheels"

rm -rf "${VENV_DIR}" "${WHEEL_DIR}"
python3 -m venv "${VENV_DIR}"
"${VENV_DIR}/bin/pip" install --no-input --disable-pip-version-check -q maturin numpy

"${VENV_DIR}/bin/maturin" build --release --strip \
  --manifest-path "${ROOT_DIR}/crates/icso-py/Cargo.toml" \
  --out "${WHEEL_DIR}"

"${VENV_DIR}/bin/pip" install --no-input --disable-pip-version-check -q "${WHEEL_DIR}"/*.whl
"${VENV_DIR}/bin/python" -c "import icso; print('ICSO_IMPORT_OK', icso.__version__)"
"${VENV_DIR}/bin/python" "${ROOT_DIR}/benchmarks/bench_icso.py" --wheel-dir "${WHEEL_DIR}"

rm -rf "${VENV_DIR}"
echo "=== BUILD AND BENCHMARK PASSED ==="
