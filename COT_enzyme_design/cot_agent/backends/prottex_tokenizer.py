from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ProtTeXTokenization:
    tokens: list[str]
    detokenize_ready: bool = False


class ProtTeXTokenizerAdapter:
    """Reserved integration point for ProtTeX structure tokenization."""

    def tokenize_pdb(self, pdb_path: str) -> ProtTeXTokenization:
        del pdb_path
        return ProtTeXTokenization(tokens=[], detokenize_ready=False)

