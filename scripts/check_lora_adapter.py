#!/usr/bin/env python3
"""Verify that PEFT LoRA-B tensors changed from their zero initialization."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file


def resolve_weights(path: Path) -> tuple[Path, bool]:
    """Find an exported adapter, or fall back to the actor FSDP model shard."""
    if path.is_file():
        return path, path.suffix == ".safetensors"

    adapter_candidates = (
        path / "lora_adapter" / "adapter_model.safetensors",
        path / "adapter_model.safetensors",
    )
    for candidate in adapter_candidates:
        if candidate.is_file():
            return candidate, True

    shard_candidates = sorted(path.glob("model_world_size_*_rank_0.pt"))
    if not shard_candidates:
        shard_candidates = sorted(path.glob("model_world_size_*_rank_*.pt"))
    if shard_candidates:
        return shard_candidates[0], False

    raise FileNotFoundError(
        f"Could not find a LoRA adapter or FSDP model shard below {path}. "
        "Pass the actor checkpoint directory, adapter_model.safetensors, or model_world_size_*_rank_*.pt."
    )


def load_state_dict(path: Path, is_adapter: bool) -> dict[str, torch.Tensor]:
    if is_adapter:
        return load_file(str(path), device="cpu")
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("path", help="actor checkpoint directory, adapter file, or model shard")
    args = parser.parse_args()

    weights_path, is_adapter = resolve_weights(Path(args.path))
    state_dict = load_state_dict(weights_path, is_adapter)
    lora_b = {name: tensor for name, tensor in state_dict.items() if "lora_B" in name}
    if not lora_b:
        raise RuntimeError(f"No LoRA-B tensors found in {weights_path}.")

    nonzero = {name: int(tensor.count_nonzero()) for name, tensor in lora_b.items()}
    changed = {name: count for name, count in nonzero.items() if count > 0}

    print(f"weights: {weights_path}")
    print(f"source: {'exported adapter' if is_adapter else 'FSDP model shard'}")
    if not is_adapter:
        print("warning: adapter export is missing; inspecting the saved model shard instead.")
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
