#!/usr/bin/env python
from __future__ import annotations

import importlib.util
import os
import sys


REQUIRED_MODULES = [
    "torch",
    "transformers",
    "datasets",
    "peft",
    "pytorch_lightning",
    "goatools",
    "obonet",
    "Bio",
    "torch_geometric",
    "esm",
]

OPTIONAL_MODULES = [
    "unsloth",
    "flash_attn",
    "bitsandbytes",
    "vllm",
]


def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _print_module_status(names: list[str], required: bool) -> bool:
    ok = True
    for name in names:
        present = _has_module(name)
        prefix = "OK" if present else ("MISSING" if required else "OPTIONAL-MISSING")
        print(f"{prefix:>16}  {name}")
        ok &= present or not required
    return ok


def main() -> int:
    print("== BioReason-Pro Training Environment Check ==")
    print(f"python: {sys.executable}")
    print(f"version: {sys.version.split()[0]}")

    try:
        import torch

        print(f"torch: {torch.__version__}")
        print(f"torch.cuda.is_available: {torch.cuda.is_available()}")
        print(f"torch.cuda.device_count: {torch.cuda.device_count()}")
        if torch.cuda.is_available():
            for idx in range(torch.cuda.device_count()):
                print(f"cuda[{idx}]: {torch.cuda.get_device_name(idx)}")
    except Exception as exc:
        print(f"FAILED to import torch: {exc}")
        return 1

    print("\n[required modules]")
    required_ok = _print_module_status(REQUIRED_MODULES, required=True)

    print("\n[optional modules]")
    _print_module_status(OPTIONAL_MODULES, required=False)

    print("\n[repo imports]")
    try:
        from esm.models.esm3 import ESM3  # noqa: F401
        print(f"{'OK':>16}  esm.models.esm3")
    except Exception as exc:
        print(f"{'FAILED':>16}  esm.models.esm3 ({exc})")
        required_ok = False

    try:
        from bioreason2.models.protein_llm import ProteinLLMModel  # noqa: F401
        print(f"{'OK':>16}  bioreason2.models.protein_llm")
    except Exception as exc:
        print(f"{'FAILED':>16}  bioreason2.models.protein_llm ({exc})")
        required_ok = False

    print("\n[path hints]")
    for env_name in ["HF_HOME", "HF_HUB_CACHE", "WANDB_MODE"]:
        print(f"{env_name}={os.environ.get(env_name, '')}")

    if required_ok:
        print("\nEnvironment looks usable for BioReason-Pro training.")
        return 0

    print("\nEnvironment is still missing required training dependencies.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
