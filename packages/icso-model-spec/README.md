# icso-model-spec

Separates **Interchange** (`manifest.json` + `.npz`, compatible with `safetensors` when installed later) from **Flat Little-Endian Edge Binary** (`.icso`, 32-byte fixed header + IEEE 802.3 CRC32 + 8-byte aligned sections for ARM/MCU `#![no_std]`).
