#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 ]]; then
    echo "Usage: $0 <input.mlir> <output.blob> [vpux_bin_dir=.] [arch=NPU40XX]"
    exit 1
fi

INPUT_MLIR="$1"
OUTPUT_BLOB="$2"
VPUX_BIN_DIR="${3:-.}"
ARCH="${4:-NPU40XX}"
ELF_MLIR="${OUTPUT_BLOB%.blob}.elf.mlir"

echo "[1/2] Lowering ${INPUT_MLIR} -> NPU ELF dialect (${ARCH})..."
"${VPUX_BIN_DIR}/vpux-opt" "--vpu-arch=${ARCH}" "--default-hw-mode" "${INPUT_MLIR}" -o "${ELF_MLIR}"

echo "[2/2] Exporting vpux-elf binary blob -> ${OUTPUT_BLOB}"
"${VPUX_BIN_DIR}/vpux-translate" "--vpu-arch=${ARCH}" "--export-ELF" "${ELF_MLIR}" -o "${OUTPUT_BLOB}"

echo "Done: ${OUTPUT_BLOB}"
