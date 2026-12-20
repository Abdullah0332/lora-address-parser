"""Fine-tune a small chat model with LoRA to emit address fields as JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .generator import read_jsonl
from .llm import DEFAULT_BASE_MODEL, render_prompt
from .prompts import build_messages, format_target

IGNORE_INDEX = -100  # label value that the cross-entropy loss skips


def encode_example(tokenizer, record: dict, max_length: int) -> dict[str, list[int]]:
    """Tokenise one record with the loss masked on the prompt tokens."""
    prompt = render_prompt(tokenizer, record["text"])
    conversation = build_messages(record["text"]) + [
        {"role": "assistant", "content": format_target(record["fields"])}
    ]
    full = tokenizer.apply_chat_template(conversation, tokenize=False)
    if not full.startswith(prompt):
        raise ValueError("chat template does not render the prompt as a prefix of the dialogue")
    answer = full[len(prompt):]

    # Tokenised separately so the prompt ids match inference, which tokenises the prompt alone.
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(answer, add_special_tokens=False)["input_ids"]
    input_ids = prompt_ids + answer_ids
    if len(input_ids) > max_length:
        raise ValueError(
            f"record {record.get('id')} has {len(input_ids)} tokens, more than "
            f"--max-length {max_length}"
        )
    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": [IGNORE_INDEX] * len(prompt_ids) + answer_ids,
    }


def train(args: argparse.Namespace) -> None:
    from peft import LoraConfig, get_peft_model
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        DataCollatorForSeq2Seq,
        Trainer,
        TrainingArguments,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_set = [encode_example(tokenizer, r, args.max_length) for r in read_jsonl(args.train)]
    val_set = [encode_example(tokenizer, r, args.max_length) for r in read_jsonl(args.val)]

    model = AutoModelForCausalLM.from_pretrained(args.base_model)
    lora_config = LoraConfig(
        task_type="CAUSAL_LM",
        r=args.rank,
        lora_alpha=args.alpha,
        lora_dropout=args.dropout,
        target_modules=args.target_modules,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    training_args = TrainingArguments(
        output_dir=str(args.output),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        logging_steps=25,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        report_to="none",
        seed=args.seed,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_set,
        eval_dataset=val_set,
        data_collator=DataCollatorForSeq2Seq(tokenizer, label_pad_token_id=IGNORE_INDEX),
    )
    trainer.train()

    model.save_pretrained(str(args.output))
    tokenizer.save_pretrained(str(args.output))
    config = {key: str(value) if isinstance(value, Path) else value
              for key, value in vars(args).items()}
    (args.output / "train_args.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"saved LoRA adapter to {args.output}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="LoRA fine-tuning for address parsing.")
    parser.add_argument("--train", type=Path, default=Path("data/train.jsonl"))
    parser.add_argument("--val", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("outputs/lora-qwen-0.5b"))
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--max-length", type=int, default=384)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--alpha", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument(
        "--target-modules",
        nargs="+",
        default=["q_proj", "k_proj", "v_proj", "o_proj"],
        help="names of the linear layers that get LoRA matrices",
    )
    parser.add_argument("--seed", type=int, default=13)
    return parser


def main(argv: list[str] | None = None) -> None:
    train(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
