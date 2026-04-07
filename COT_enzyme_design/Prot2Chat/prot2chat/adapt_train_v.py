import argparse
import gc
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from peft import LoraConfig, PeftModel, get_peft_model
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

import preprocess


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_BASE_MODEL = SCRIPT_DIR / "base_model"
DEFAULT_LORA_PATH = SCRIPT_DIR / "lora_wight" / "lora_weights_1_400000.pth"
DEFAULT_ADAPTER_CHECKPOINT = SCRIPT_DIR / "adapter_weight" / "adapter_model_and_optimizer_1_400000.pth"
DEFAULT_PDB_DIR = SCRIPT_DIR / "pdbs"
DEFAULT_TRAIN_JSON = SCRIPT_DIR / "QA_data" / "splits_seed42_val10" / "train.json"
DEFAULT_VAL_JSON = SCRIPT_DIR / "QA_data" / "splits_seed42_val10" / "val.json"
DEFAULT_OUTPUT_ROOT = SCRIPT_DIR / "train_outputs"


class DynamicPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self) -> torch.Tensor:
        return self.pe


class ProteinStructureSequenceAdapter(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        num_heads: int,
        num_queries: int,
        max_len: int = 512,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.num_heads = num_heads
        self.num_queries = num_queries
        self.max_len = max_len

        self.linear_proj = nn.Linear(input_dim, output_dim)
        self.pos_encoder = DynamicPositionalEncoding(output_dim, max_len=max_len)
        self.learnable_queries = nn.Parameter(torch.randn(num_queries, output_dim))
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=output_dim,
            num_heads=num_heads,
            batch_first=True,
        )
        self.output_proj = nn.Linear(output_dim, output_dim)
        self.question_proj = nn.Linear(output_dim, output_dim)
        self.layer_norm1 = nn.LayerNorm(output_dim)
        self.layer_norm2 = nn.LayerNorm(output_dim)
        self.layer_norm3 = nn.LayerNorm(output_dim)

    def forward(self, x: torch.Tensor, h_state: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, _ = x.size()

        if seq_len < self.max_len:
            pad_size = self.max_len - seq_len
            padding = torch.zeros(batch_size, pad_size, self.input_dim, device=x.device, dtype=x.dtype)
            x = torch.cat([x, padding], dim=1)
        elif seq_len > self.max_len:
            x = x[:, : self.max_len, :]

        x_proj = self.layer_norm1(self.linear_proj(x))
        pe = self.pos_encoder()
        x_pos_encoded = x_proj + pe[:, : x_proj.size(1), :]

        queries = self.learnable_queries.unsqueeze(0).expand(batch_size, -1, -1)
        queries = queries + self.question_proj(h_state).unsqueeze(1)
        queries = self.layer_norm2(queries)
        queries_pos_encoded = pe[:, : self.num_queries * 2 : 2, :] + queries

        attn_output, _ = self.cross_attention(queries_pos_encoded, x_pos_encoded, x_pos_encoded)
        attn_output = self.layer_norm3(attn_output)
        return self.output_proj(attn_output)


class MultiModalDataset(Dataset):
    def __init__(
        self,
        data: List[Dict],
        tokenizer,
        max_text_length: int,
        max_prompt_length: int,
    ) -> None:
        self.data = data
        self.tokenizer = tokenizer
        self.max_text_length = max_text_length
        self.max_prompt_length = max_prompt_length

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = self.data[idx]
        pdb_name = item["pdb"]
        conversations = item["conversations"]

        input_ids_list = []
        attention_mask_list = []
        target_mask_list = []
        prompt_ids_list = []
        prompt_attention_list = []

        for prompt_text, answer_text in conversations:
            prompt = f"Human: {prompt_text}\nAssistant: "
            prompt_encoded = self.tokenizer(
                prompt,
                return_tensors="pt",
                max_length=self.max_prompt_length,
                truncation=True,
            )
            prompt_ids = prompt_encoded.input_ids[0]
            prompt_attention = prompt_encoded.attention_mask[0]
            prompt_len = prompt_ids.size(0)

            answer_encoded = self.tokenizer(
                f"{answer_text}<|end_of_text|>\n",
                return_tensors="pt",
                max_length=self.max_text_length,
                truncation=True,
            )
            full_input_ids = torch.cat([prompt_ids, answer_encoded.input_ids[0]], dim=0)
            full_attention_mask = torch.cat([prompt_attention, answer_encoded.attention_mask[0]], dim=0)

            target_mask = torch.zeros_like(full_input_ids)
            target_mask[prompt_len:-1] = 1

            input_ids_list.append(full_input_ids)
            attention_mask_list.append(full_attention_mask)
            target_mask_list.append(target_mask)
            prompt_ids_list.append(prompt_ids)
            prompt_attention_list.append(prompt_attention)

        input_ids = torch.cat(input_ids_list, dim=0)
        attention_mask = torch.cat(attention_mask_list, dim=0)
        target_mask = torch.cat(target_mask_list, dim=0)
        prompt_ids = torch.cat(prompt_ids_list, dim=0)
        prompt_attention = torch.cat(prompt_attention_list, dim=0)

        if input_ids.size(0) < self.max_text_length:
            pad_len = self.max_text_length - input_ids.size(0)
            input_ids = torch.cat(
                [
                    input_ids,
                    torch.full((pad_len,), self.tokenizer.pad_token_id, dtype=torch.long),
                ]
            )
            attention_mask = torch.cat([attention_mask, torch.zeros(pad_len, dtype=torch.long)])
            target_mask = torch.cat([target_mask, torch.zeros(pad_len, dtype=torch.long)])
        elif input_ids.size(0) > self.max_text_length:
            input_ids = input_ids[: self.max_text_length]
            attention_mask = attention_mask[: self.max_text_length]
            target_mask = target_mask[: self.max_text_length]

        return {
            "pdb": pdb_name,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "target_mask": target_mask,
            "p_input_ids": prompt_ids,
            "p_attention_mask": prompt_attention,
        }


def collate_batch(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    input_ids = torch.stack([item["input_ids"] for item in batch])
    attention_mask = torch.stack([item["attention_mask"] for item in batch])
    target_mask = torch.stack([item["target_mask"] for item in batch])

    pad_token_id = 0
    max_prompt_len = max(item["p_input_ids"].size(0) for item in batch)
    p_input_ids = []
    p_attention_mask = []

    for item in batch:
        prompt_ids = item["p_input_ids"]
        prompt_attention = item["p_attention_mask"]
        pad_len = max_prompt_len - prompt_ids.size(0)
        if pad_len > 0:
            prompt_ids = torch.cat(
                [prompt_ids, torch.full((pad_len,), pad_token_id, dtype=torch.long)],
                dim=0,
            )
            prompt_attention = torch.cat(
                [prompt_attention, torch.zeros(pad_len, dtype=torch.long)],
                dim=0,
            )
        p_input_ids.append(prompt_ids)
        p_attention_mask.append(prompt_attention)

    return {
        "pdb": [item["pdb"] for item in batch],
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "target_mask": target_mask,
        "p_input_ids": torch.stack(p_input_ids),
        "p_attention_mask": torch.stack(p_attention_mask),
    }


def parse_args() -> argparse.Namespace:
    default_run_dir = DEFAULT_OUTPUT_ROOT / time.strftime("%Y%m%d_%H%M%S")

    parser = argparse.ArgumentParser(description="Train Prot2Chat adapter + LoRA.")
    parser.add_argument("--model_path", type=Path, default=DEFAULT_BASE_MODEL)
    parser.add_argument("--lora_path", type=Path, default=DEFAULT_LORA_PATH)
    parser.add_argument("--adapter_checkpoint", type=Path, default=DEFAULT_ADAPTER_CHECKPOINT)
    parser.add_argument("--train_json", type=Path, default=DEFAULT_TRAIN_JSON)
    parser.add_argument("--val_json", type=Path, default=DEFAULT_VAL_JSON)
    parser.add_argument("--pdb_dir", type=Path, default=DEFAULT_PDB_DIR)
    parser.add_argument("--output_dir", type=Path, default=default_run_dir)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--num_epochs", type=int, default=2)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=16)
    parser.add_argument("--max_text_length", type=int, default=1024)
    parser.add_argument("--max_prompt_length", type=int, default=512)
    parser.add_argument("--max_protein_length", type=int, default=512)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--adapter_lr", type=float, default=1e-4)
    parser.add_argument("--lora_lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--save_every_steps", type=int, default=1000)
    parser.add_argument("--eval_every_steps", type=int, default=1000)
    parser.add_argument("--max_val_batches", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--torch_dtype",
        choices=["auto", "float32", "float16", "bfloat16"],
        default="auto",
    )
    parser.add_argument(
        "--mixed_precision",
        choices=["no", "fp16", "bf16"],
        default=(
            "bf16"
            if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
            else "fp16"
            if torch.cuda.is_available()
            else "no"
        ),
    )
    parser.add_argument("--resume_optimizer", action="store_true")
    parser.add_argument("--input_dim", type=int, default=1152)
    parser.add_argument("--output_dim", type=int, default=4096)
    parser.add_argument("--num_heads", type=int, default=16)
    parser.add_argument("--num_queries", type=int, default=256)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_torch_dtype(dtype_name: str) -> torch.dtype:
    if dtype_name == "float32":
        return torch.float32
    if dtype_name == "float16":
        return torch.float16
    if dtype_name == "bfloat16":
        return torch.bfloat16
    if torch.cuda.is_available():
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float32


def resolve_autocast_dtype(device: torch.device, precision_name: str) -> Optional[torch.dtype]:
    if precision_name == "no":
        return None
    if device.type != "cuda":
        return None
    if precision_name == "bf16":
        if device.type == "cuda" and not torch.cuda.is_bf16_supported():
            raise ValueError("Current GPU does not support bf16. Please use --mixed_precision fp16.")
        return torch.bfloat16
    return torch.float16


def load_json(path: Path) -> List[Dict]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def log_message(message: str, log_file: Path) -> None:
    print(message, flush=True)
    with log_file.open("a", encoding="utf-8") as handle:
        handle.write(message + "\n")


def build_model_and_tokenizer(args: argparse.Namespace, device: torch.device):
    model_dtype = resolve_torch_dtype(args.torch_dtype)
    model = AutoModelForCausalLM.from_pretrained(
        str(args.model_path),
        torch_dtype=model_dtype,
        low_cpu_mem_usage=True,
    )

    if args.lora_path.exists():
        model = PeftModel.from_pretrained(model, str(args.lora_path), is_trainable=True)
    else:
        lora_config = LoraConfig(
            r=8,
            lora_alpha=16,
            target_modules=["q_proj", "v_proj"],
            lora_dropout=0.1,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_config)

    tokenizer = AutoTokenizer.from_pretrained(str(args.model_path))
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model.to(device)
    return model, tokenizer


def load_adapter(args: argparse.Namespace, device: torch.device):
    adapter = ProteinStructureSequenceAdapter(
        input_dim=args.input_dim,
        output_dim=args.output_dim,
        num_heads=args.num_heads,
        num_queries=args.num_queries,
        max_len=args.max_protein_length,
    ).to(device)

    checkpoint = None
    if args.adapter_checkpoint.exists():
        checkpoint = torch.load(str(args.adapter_checkpoint), map_location="cpu")
        state_dict = checkpoint.get("adapter_model_weight", checkpoint)
        missing_keys, unexpected_keys = adapter.load_state_dict(state_dict, strict=False)
        if missing_keys:
            print(f"Missing adapter keys: {missing_keys}", flush=True)
        if unexpected_keys:
            print(f"Unexpected adapter keys: {unexpected_keys}", flush=True)

    return adapter, checkpoint


def build_dataloader(
    data: List[Dict],
    tokenizer,
    args: argparse.Namespace,
    shuffle: bool,
) -> DataLoader:
    dataset = MultiModalDataset(
        data=data,
        tokenizer=tokenizer,
        max_text_length=args.max_text_length,
        max_prompt_length=args.max_prompt_length,
    )
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate_batch,
    )


def protein_batch_from_pdbs(
    pdb_names: List[str],
    pdb_dir: Path,
    max_protein_length: int,
    input_dim: int,
    device: torch.device,
) -> torch.Tensor:
    batch_outputs = []
    for pdb_name in pdb_names:
        pdb_tensor = preprocess.get_mpnn_emb(str(pdb_dir / pdb_name)).unsqueeze(0).to(device)
        if pdb_tensor.size(1) < max_protein_length:
            pad_len = max_protein_length - pdb_tensor.size(1)
            padding = torch.zeros((1, pad_len, input_dim), device=device, dtype=pdb_tensor.dtype)
            pdb_tensor = torch.cat([pdb_tensor, padding], dim=1)
        elif pdb_tensor.size(1) > max_protein_length:
            pdb_tensor = pdb_tensor[:, :max_protein_length, :]
        batch_outputs.append(pdb_tensor)
    return torch.cat(batch_outputs, dim=0)


def save_checkpoint(
    output_dir: Path,
    checkpoint_name: str,
    adapter: nn.Module,
    optimizer: torch.optim.Optimizer,
    model,
    tokenizer,
    epoch: int,
    global_step: int,
    average_loss: float,
) -> None:
    checkpoint_dir = output_dir / checkpoint_name
    lora_dir = checkpoint_dir / "lora"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "adapter_model_weight": adapter.state_dict(),
            "optimizer_weight": optimizer.state_dict(),
            "epoch": epoch,
            "global_step": global_step,
            "average_loss": average_loss,
        },
        checkpoint_dir / "adapter_model_and_optimizer.pth",
    )
    model.save_pretrained(lora_dir)
    tokenizer.save_pretrained(lora_dir)


def evaluate(
    model,
    adapter: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    args: argparse.Namespace,
    device: torch.device,
    autocast_dtype: Optional[torch.dtype],
) -> float:
    if dataloader is None:
        return float("nan")

    model.eval()
    adapter.eval()
    total_loss = 0.0
    total_batches = 0

    with torch.no_grad():
        for batch_idx, batch in enumerate(dataloader, start=1):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            target_mask = batch["target_mask"].to(device)
            p_input_ids = batch["p_input_ids"].to(device)
            p_attention_mask = batch["p_attention_mask"].to(device)

            with autocast(
                device_type=device.type,
                dtype=autocast_dtype or torch.float32,
                enabled=autocast_dtype is not None,
            ):
                h_state = model(
                    input_ids=p_input_ids,
                    attention_mask=p_attention_mask,
                    output_hidden_states=True,
                ).hidden_states[-1][:, -1, :]

                batch_mpnn_outputs = protein_batch_from_pdbs(
                    pdb_names=batch["pdb"],
                    pdb_dir=args.pdb_dir,
                    max_protein_length=args.max_protein_length,
                    input_dim=args.input_dim,
                    device=device,
                )
                adapter_outputs = adapter(batch_mpnn_outputs, h_state)
                inputs_embeds = model.get_input_embeddings()(input_ids)
                inputs_embeds = torch.cat([adapter_outputs, inputs_embeds], dim=1)
                attention_mask = torch.cat(
                    [
                        torch.ones(
                            (adapter_outputs.size(0), adapter_outputs.size(1)),
                            device=device,
                            dtype=attention_mask.dtype,
                        ),
                        attention_mask,
                    ],
                    dim=1,
                )
                labels = torch.where(
                    target_mask.bool(),
                    input_ids,
                    torch.full_like(input_ids, -100),
                )
                outputs = model(inputs_embeds=inputs_embeds, attention_mask=attention_mask)
                logits = outputs.logits[:, adapter_outputs.size(1) :]
                shift_logits = logits[:, :-1, :].contiguous()
                shift_labels = labels[:, 1:].contiguous()
                loss = criterion(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1),
                )

            total_loss += loss.item()
            total_batches += 1
            if args.max_val_batches > 0 and batch_idx >= args.max_val_batches:
                break

    model.train()
    adapter.train()
    return total_loss / max(total_batches, 1)


def train() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    log_file = args.output_dir / "train.log"

    os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    set_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested, but CUDA is not available.")
    autocast_dtype = resolve_autocast_dtype(device, args.mixed_precision)

    log_message(f"Using device: {device}", log_file)
    log_message(f"Output directory: {args.output_dir}", log_file)
    log_message(f"Base model: {args.model_path}", log_file)
    log_message(f"LoRA path: {args.lora_path}", log_file)
    log_message(f"Adapter checkpoint: {args.adapter_checkpoint}", log_file)

    train_data = load_json(args.train_json)
    val_data = load_json(args.val_json) if args.val_json.exists() else []
    log_message(f"Train samples: {len(train_data)}", log_file)
    log_message(f"Validation samples: {len(val_data)}", log_file)

    model, tokenizer = build_model_and_tokenizer(args, device)
    adapter, adapter_checkpoint = load_adapter(args, device)

    if hasattr(model, "print_trainable_parameters"):
        model.print_trainable_parameters()

    train_loader = build_dataloader(train_data, tokenizer, args, shuffle=True)
    val_loader = build_dataloader(val_data, tokenizer, args, shuffle=False) if val_data else None

    adapter_params = [param for param in adapter.parameters() if param.requires_grad]
    lora_params = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(
        [
            {"params": adapter_params, "lr": args.adapter_lr},
            {"params": lora_params, "lr": args.lora_lr},
        ],
        weight_decay=args.weight_decay,
    )

    if args.resume_optimizer and adapter_checkpoint and "optimizer_weight" in adapter_checkpoint:
        optimizer.load_state_dict(adapter_checkpoint["optimizer_weight"])
        log_message("Loaded optimizer state from adapter checkpoint.", log_file)

    scaler = GradScaler(enabled=device.type == "cuda" and autocast_dtype == torch.float16)
    criterion = nn.CrossEntropyLoss(ignore_index=-100)

    model.train()
    adapter.train()
    optimizer.zero_grad(set_to_none=True)

    global_step = 0
    start_time = time.time()

    for epoch in range(1, args.num_epochs + 1):
        running_loss = 0.0
        epoch_start = time.time()

        for batch_idx, batch in enumerate(train_loader, start=1):
            global_step += 1

            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            target_mask = batch["target_mask"].to(device)
            p_input_ids = batch["p_input_ids"].to(device)
            p_attention_mask = batch["p_attention_mask"].to(device)

            with torch.no_grad():
                with autocast(
                    device_type=device.type,
                    dtype=autocast_dtype or torch.float32,
                    enabled=autocast_dtype is not None,
                ):
                    h_state = model(
                        input_ids=p_input_ids,
                        attention_mask=p_attention_mask,
                        output_hidden_states=True,
                    ).hidden_states[-1][:, -1, :]

            batch_mpnn_outputs = protein_batch_from_pdbs(
                pdb_names=batch["pdb"],
                pdb_dir=args.pdb_dir,
                max_protein_length=args.max_protein_length,
                input_dim=args.input_dim,
                device=device,
            )

            with autocast(
                device_type=device.type,
                dtype=autocast_dtype or torch.float32,
                enabled=autocast_dtype is not None,
            ):
                adapter_outputs = adapter(batch_mpnn_outputs, h_state)
                inputs_embeds = model.get_input_embeddings()(input_ids)
                inputs_embeds = torch.cat([adapter_outputs, inputs_embeds], dim=1)
                attention_mask = torch.cat(
                    [
                        torch.ones(
                            (adapter_outputs.size(0), adapter_outputs.size(1)),
                            device=device,
                            dtype=attention_mask.dtype,
                        ),
                        attention_mask,
                    ],
                    dim=1,
                )
                labels = torch.where(
                    target_mask.bool(),
                    input_ids,
                    torch.full_like(input_ids, -100),
                )
                outputs = model(inputs_embeds=inputs_embeds, attention_mask=attention_mask)
                logits = outputs.logits[:, adapter_outputs.size(1) :]
                shift_logits = logits[:, :-1, :].contiguous()
                shift_labels = labels[:, 1:].contiguous()
                loss = criterion(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1),
                )

            running_loss += loss.item()
            loss_for_backward = loss / args.gradient_accumulation_steps

            if scaler.is_enabled():
                scaler.scale(loss_for_backward).backward()
            else:
                loss_for_backward.backward()

            if batch_idx % args.gradient_accumulation_steps == 0 or batch_idx == len(train_loader):
                if scaler.is_enabled():
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            elapsed = time.time() - start_time
            avg_time = elapsed / global_step
            remaining_steps = (args.num_epochs - epoch) * len(train_loader) + (len(train_loader) - batch_idx)
            eta_seconds = int(avg_time * remaining_steps)
            eta = time.strftime("%H:%M:%S", time.gmtime(eta_seconds))
            avg_loss = running_loss / batch_idx

            log_message(
                f"Epoch [{epoch}/{args.num_epochs}] Step [{batch_idx}/{len(train_loader)}] "
                f"GlobalStep [{global_step}] Loss {loss.item():.4f} AvgLoss {avg_loss:.4f} ETA {eta}",
                log_file,
            )

            if args.save_every_steps > 0 and global_step % args.save_every_steps == 0:
                save_checkpoint(
                    output_dir=args.output_dir,
                    checkpoint_name=f"checkpoint-step-{global_step:06d}",
                    adapter=adapter,
                    optimizer=optimizer,
                    model=model,
                    tokenizer=tokenizer,
                    epoch=epoch,
                    global_step=global_step,
                    average_loss=avg_loss,
                )
                save_checkpoint(
                    output_dir=args.output_dir,
                    checkpoint_name="checkpoint-last",
                    adapter=adapter,
                    optimizer=optimizer,
                    model=model,
                    tokenizer=tokenizer,
                    epoch=epoch,
                    global_step=global_step,
                    average_loss=avg_loss,
                )
                log_message(f"Saved checkpoint at global step {global_step}.", log_file)

            if val_loader and args.eval_every_steps > 0 and global_step % args.eval_every_steps == 0:
                val_loss = evaluate(
                    model=model,
                    adapter=adapter,
                    dataloader=val_loader,
                    criterion=criterion,
                    args=args,
                    device=device,
                    autocast_dtype=autocast_dtype,
                )
                log_message(f"Validation loss at global step {global_step}: {val_loss:.4f}", log_file)
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

        epoch_loss = running_loss / max(len(train_loader), 1)
        epoch_time = time.time() - epoch_start
        log_message(
            f"Epoch [{epoch}/{args.num_epochs}] completed. AvgLoss {epoch_loss:.4f}. "
            f"EpochTime {epoch_time:.1f}s",
            log_file,
        )

        if val_loader:
            val_loss = evaluate(
                model=model,
                adapter=adapter,
                dataloader=val_loader,
                criterion=criterion,
                args=args,
                device=device,
                autocast_dtype=autocast_dtype,
            )
            log_message(f"Validation loss after epoch {epoch}: {val_loss:.4f}", log_file)

        save_checkpoint(
            output_dir=args.output_dir,
            checkpoint_name=f"checkpoint-epoch-{epoch:02d}",
            adapter=adapter,
            optimizer=optimizer,
            model=model,
            tokenizer=tokenizer,
            epoch=epoch,
            global_step=global_step,
            average_loss=epoch_loss,
        )
        save_checkpoint(
            output_dir=args.output_dir,
            checkpoint_name="checkpoint-last",
            adapter=adapter,
            optimizer=optimizer,
            model=model,
            tokenizer=tokenizer,
            epoch=epoch,
            global_step=global_step,
            average_loss=epoch_loss,
        )
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    log_message("Training finished.", log_file)


if __name__ == "__main__":
    train()
