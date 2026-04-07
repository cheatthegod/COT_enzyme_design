#!/usr/bin/env python
"""
Generate per-GO-term embeddings using Qwen3-4B as the encoder.

Produces one GO_XXXXXXX.safetensors file per GO term (2560-dim bfloat16 tensor),
to be used as --precomputed_embeddings_path in train_protein_llm.py.

Usage:
    python generate_go_embeddings.py \
        --obo_path bioreason2/dataset/go-basic.obo \
        --model_path .hf_snapshots/bioreason-pro-sft \
        --output_dir go_embeddings \
        --batch_size 64 \
        --device cuda
"""

import argparse
import os
import re
import sys
import torch
import obonet
from safetensors.torch import save_file
from transformers import AutoTokenizer, AutoModel
from tqdm import tqdm


NAMESPACES = {"biological_process", "molecular_function", "cellular_component"}


def load_go_terms(obo_path: str) -> list[tuple[str, str]]:
    """Load GO terms with name+definition, filtering to the 3 main namespaces."""
    graph = obonet.read_obo(obo_path)
    terms = []
    for node_id, data in graph.nodes(data=True):
        if not node_id.startswith("GO:"):
            continue
        namespace = data.get("namespace", "")
        if namespace not in NAMESPACES:
            continue
        name = data.get("name", "")
        raw_def = data.get("def", "")
        # Strip citations from definition: "text" [GOC:xxx, PMID:...]
        clean_def = re.sub(r'\s*\[.*?\]', '', raw_def).strip('"').strip()
        text = f"{name}: {clean_def}" if clean_def else name
        terms.append((node_id, text))
    print(f"Loaded {len(terms)} GO terms from {len(graph.nodes())} total nodes.")
    return terms


@torch.no_grad()
def embed_texts(
    texts: list[str],
    tokenizer,
    model,
    batch_size: int,
    device: str,
    max_length: int = 128,
) -> torch.Tensor:
    """Mean-pool last hidden states over all tokens for each text."""
    all_embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        enc = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        out = model(**enc, output_hidden_states=True)
        # Use last hidden state, mean over non-padding tokens
        hidden = out.hidden_states[-1]  # (B, L, D)
        mask = enc["attention_mask"].unsqueeze(-1).float()  # (B, L, 1)
        mean_emb = (hidden * mask).sum(dim=1) / mask.sum(dim=1)  # (B, D)
        all_embeddings.append(mean_emb.cpu().to(torch.bfloat16))
    return torch.cat(all_embeddings, dim=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--obo_path", required=True, help="Path to go-basic.obo")
    parser.add_argument("--model_path", required=True, help="Path or HF id of Qwen3-4B model")
    parser.add_argument("--output_dir", required=True, help="Directory to write GO_*.safetensors files")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max_length", type=int, default=128, help="Max tokens per GO term text")
    parser.add_argument("--resume", action="store_true", help="Skip already-generated files")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Load GO terms
    terms = load_go_terms(args.obo_path)

    if args.resume:
        existing = {f.replace("GO_", "GO:").replace(".safetensors", "")
                    for f in os.listdir(args.output_dir) if f.endswith(".safetensors")}
        terms = [(gid, txt) for gid, txt in terms if gid not in existing]
        print(f"Resuming: {len(terms)} terms remaining.")

    if not terms:
        print("All terms already generated. Done.")
        return

    # Load model
    print(f"Loading tokenizer from {args.model_path} ...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"Loading model from {args.model_path} ...")
    model = AutoModel.from_pretrained(
        args.model_path,
        dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    model = model.to(args.device)
    model.eval()

    # Check embedding dimension
    hidden_size = model.config.hidden_size
    print(f"Model hidden_size = {hidden_size}")
    if hidden_size != 2560:
        print(f"WARNING: expected 2560 but got {hidden_size}. The GO encoder requires 2560-dim embeddings.")

    go_ids = [t[0] for t in terms]
    texts = [t[1] for t in terms]

    print(f"Generating embeddings for {len(texts)} GO terms (batch_size={args.batch_size}) ...")
    embeddings = embed_texts(texts, tokenizer, model, args.batch_size, args.device, args.max_length)

    print(f"Saving {len(embeddings)} embeddings to {args.output_dir} ...")
    for go_id, emb in tqdm(zip(go_ids, embeddings), total=len(go_ids), desc="Saving"):
        filename = go_id.replace("GO:", "GO_") + ".safetensors"
        path = os.path.join(args.output_dir, filename)
        save_file({"embedding": emb}, path)  # shape (2560,) — go_graph_encoder checks shape[0] == 2560

    print(f"\nDone. {len(go_ids)} GO term embeddings saved to {args.output_dir}")


if __name__ == "__main__":
    main()
