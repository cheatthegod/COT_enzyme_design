import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, set_seed


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = REPO_ROOT / "model" / "ProtTeX"
DEFAULT_TRAIN_FILE = REPO_ROOT / "train_data" / "prottex_smoke_train.jsonl"
DEFAULT_VAL_FILE = REPO_ROOT / "train_data" / "prottex_smoke_val.jsonl"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs" / "prottex_lora_run1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune ProtTeX with prompt/response data.")
    parser.add_argument("--model_path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--train_file", type=Path, default=DEFAULT_TRAIN_FILE)
    parser.add_argument("--val_file", type=Path, default=DEFAULT_VAL_FILE)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--max_length", type=int, default=1024)
    parser.add_argument("--num_train_epochs", type=float, default=3.0)
    parser.add_argument("--per_device_train_batch_size", type=int, default=1)
    parser.add_argument("--per_device_eval_batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=16)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--save_steps", type=int, default=100)
    parser.add_argument("--eval_steps", type=int, default=100)
    parser.add_argument("--save_total_limit", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--resume_from_checkpoint", type=str, default=None)
    parser.add_argument("--merge_lora", action="store_true")
    parser.add_argument("--full_finetune", action="store_true")
    parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--lora_dropout", type=float, default=0.1)
    parser.add_argument(
        "--lora_target_modules",
        type=str,
        default="q_proj,v_proj",
        help="Comma-separated module names for LoRA.",
    )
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
    return parser.parse_args()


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


def load_records(path: Path) -> List[Dict]:
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    if path.suffix == ".jsonl":
        records = []
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        return records

    if path.suffix == ".json":
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        if not isinstance(data, list):
            raise ValueError(f"Expected a JSON list in {path}")
        return data

    raise ValueError(f"Unsupported dataset format: {path}")


class PromptResponseDataset(Dataset):
    def __init__(self, records: List[Dict], tokenizer, max_length: int) -> None:
        self.records = records
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.records)

    def _build_prompt_text(self, record: Dict) -> str:
        prompt = record["prompt"]
        system = record.get("system")
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        if hasattr(self.tokenizer, "apply_chat_template") and self.tokenizer.chat_template:
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

        return f"User: {prompt}\nAssistant: "

    def _build_full_text(self, record: Dict) -> str:
        prompt = record["prompt"]
        response = record["response"]
        system = record.get("system")
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.extend(
            [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": response},
            ]
        )

        if hasattr(self.tokenizer, "apply_chat_template") and self.tokenizer.chat_template:
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
            )

        return f"User: {prompt}\nAssistant: {response}{self.tokenizer.eos_token or ''}"

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        record = self.records[idx]
        if "prompt" not in record or "response" not in record:
            raise KeyError("Each record must contain 'prompt' and 'response' keys.")

        prompt_text = self._build_prompt_text(record)
        full_text = self._build_full_text(record)

        prompt_ids = self.tokenizer(
            prompt_text,
            add_special_tokens=False,
            return_attention_mask=False,
        )["input_ids"]
        full_tokens = self.tokenizer(
            full_text,
            add_special_tokens=False,
            truncation=True,
            max_length=self.max_length,
            return_attention_mask=True,
        )

        input_ids = torch.tensor(full_tokens["input_ids"], dtype=torch.long)
        attention_mask = torch.tensor(full_tokens["attention_mask"], dtype=torch.long)
        labels = input_ids.clone()
        prompt_len = min(len(prompt_ids), input_ids.size(0))
        labels[:prompt_len] = -100

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }


class SupervisedDataCollator:
    def __init__(self, tokenizer) -> None:
        self.tokenizer = tokenizer

    def __call__(self, features: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        input_ids = pad_sequence(
            [feature["input_ids"] for feature in features],
            batch_first=True,
            padding_value=self.tokenizer.pad_token_id,
        )
        attention_mask = pad_sequence(
            [feature["attention_mask"] for feature in features],
            batch_first=True,
            padding_value=0,
        )
        labels = pad_sequence(
            [feature["labels"] for feature in features],
            batch_first=True,
            padding_value=-100,
        )
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }


def ensure_optimizer_mode_methods(optimizer) -> None:
    if optimizer is None:
        return

    if not hasattr(optimizer, "train"):
        optimizer.train = lambda: None
    if not hasattr(optimizer, "eval"):
        optimizer.eval = lambda: None


def maybe_merge_lora(
    args: argparse.Namespace,
    torch_dtype: torch.dtype,
    tokenizer,
) -> Optional[Path]:
    if args.full_finetune or not args.merge_lora:
        return None

    merged_dir = args.output_dir / "merged_model"
    base_model = AutoModelForCausalLM.from_pretrained(
        str(args.model_path),
        torch_dtype=torch_dtype,
        low_cpu_mem_usage=True,
    )
    merged_model = PeftModel.from_pretrained(base_model, str(args.output_dir))
    merged_model = merged_model.merge_and_unload()
    merged_model.save_pretrained(merged_dir)
    tokenizer.save_pretrained(merged_dir)
    return merged_dir


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)

    torch_dtype = resolve_torch_dtype(args.torch_dtype)
    tokenizer = AutoTokenizer.from_pretrained(str(args.model_path))
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        str(args.model_path),
        torch_dtype=torch_dtype,
        low_cpu_mem_usage=True,
    )

    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False

    if not args.full_finetune:
        target_modules = [item.strip() for item in args.lora_target_modules.split(",") if item.strip()]
        lora_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=target_modules,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()

    train_records = load_records(args.train_file)
    val_records = load_records(args.val_file) if args.val_file.exists() else []

    train_dataset = PromptResponseDataset(train_records, tokenizer, args.max_length)
    eval_dataset = PromptResponseDataset(val_records, tokenizer, args.max_length) if val_records else None
    data_collator = SupervisedDataCollator(tokenizer)

    use_fp16 = args.mixed_precision == "fp16" and torch.cuda.is_available()
    use_bf16 = args.mixed_precision == "bf16" and torch.cuda.is_available()

    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        eval_steps=args.eval_steps,
        save_total_limit=args.save_total_limit,
        evaluation_strategy="steps" if eval_dataset is not None else "no",
        save_strategy="steps",
        logging_strategy="steps",
        report_to="none",
        dataloader_num_workers=args.num_workers,
        remove_unused_columns=False,
        fp16=use_fp16,
        bf16=use_bf16,
        gradient_checkpointing=args.gradient_checkpointing,
        load_best_model_at_end=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        tokenizer=tokenizer,
    )

    trainer.create_optimizer()
    ensure_optimizer_mode_methods(trainer.optimizer)

    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    trainer.save_model()
    tokenizer.save_pretrained(args.output_dir)
    trainer.save_state()

    merged_dir = maybe_merge_lora(args, torch_dtype, tokenizer)
    if merged_dir is not None:
        print(f"Merged model saved to: {merged_dir}")


if __name__ == "__main__":
    main()
