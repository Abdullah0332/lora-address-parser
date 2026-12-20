"""Inference with a Hugging Face chat model, with or without a LoRA adapter."""

from __future__ import annotations

from pathlib import Path

from .prompts import build_messages, parse_model_output
from .schema import Fields

DEFAULT_BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def pick_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def render_prompt(tokenizer, address_text: str) -> str:
    """The chat-formatted prompt, ending where the assistant's answer starts."""
    return tokenizer.apply_chat_template(
        build_messages(address_text), tokenize=False, add_generation_prompt=True
    )


class HFPredictor:
    """Parses addresses by greedy decoding from a chat model."""

    def __init__(
        self,
        base_model: str = DEFAULT_BASE_MODEL,
        adapter_dir: Path | None = None,
        max_new_tokens: int = 128,
        device: str | None = None,
    ) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = device or pick_device()
        self.max_new_tokens = max_new_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(base_model)
        model = AutoModelForCausalLM.from_pretrained(base_model)
        if adapter_dir is not None:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, str(adapter_dir))
        self.model = model.to(self.device).eval()

    def __call__(self, address_text: str) -> tuple[Fields, bool]:
        import torch

        prompt = render_prompt(self.tokenizer, address_text)
        inputs = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        inputs = inputs.to(self.device)
        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
        answer = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        return parse_model_output(answer)
