#!/usr/bin/env python3
"""Verify that PEFT LoRA-B tensors changed from their zero initialization."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from safetensors.torch import load_file


def resolve_adapter(path: Path) -> Path:
    if path.is_file():
        return path
    candidates = (
        path / "lora_adapter" / "adapter_model.safetensors",
        path / "adapter_model.safetensors",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"Could not find adapter_model.safetensors below {path}. "
        "Pass a checkpoint directory or the safetensors file directly."
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("path", help="checkpoint directory or adapter_model.safetensors path")
    args = parser.parse_args()

    adapter_path = resolve_adapter(Path(args.path))
    state_dict = load_file(str(adapter_path), device="cpu")
    lora_b = {name: tensor for name, tensor in state_dict.items() if "lora_B" in name}
    if not lora_b:
        raise RuntimeError(f"No LoRA-B tensors found in {adapter_path}.")

    nonzero = {name: int(tensor.count_nonzero()) for name, tensor in lora_b.items()}
    changed = {name: count for name, count in nonzero.items() if count > 0}

    print(f"adapter: {adapter_path}")
    print(f"LoRA-B tensors: {len(lora_b)}")
    print(f"nonzero LoRA-B tensors: {len(changed)}")
    for name, count in changed.items():
        print(f"{name}: {count} nonzero elements")

    if not changed:
        print("LoRA-B remains all zero: no optimizer update was observed.", file=sys.stderr)
        return 1

    print("LoRA-B changed from PEFT's zero initialization: optimizer updates occurred.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
