import pytest

from address_parser.prompts import format_target
from address_parser.schema import empty_fields
from address_parser.train_lora import IGNORE_INDEX, build_parser, encode_example


class CharTokenizer:
    """Stand-in tokenizer: one token per character, ChatML-like template."""

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        assert tokenize is False
        text = "".join(f"<{m['role']}>{m['content']}</end>" for m in messages)
        return text + "<assistant>" if add_generation_prompt else text

    def __call__(self, text, add_special_tokens=True):
        assert add_special_tokens is False
        return {"input_ids": [ord(ch) for ch in text]}


RECORD = {
    "id": "train-000000",
    "text": "Hauptstr. 1, 10115 Berlin",
    "fields": {**empty_fields(), "street": "Hauptstraße", "house_number": "1",
               "postal_code": "10115", "city": "Berlin"},
}


def decode(ids):
    return "".join(chr(i) for i in ids)


def test_loss_is_masked_on_the_prompt_and_kept_on_the_answer():
    example = encode_example(CharTokenizer(), RECORD, max_length=2000)
    labels, input_ids = example["labels"], example["input_ids"]
    assert len(labels) == len(input_ids) == len(example["attention_mask"])

    prompt_length = labels.count(IGNORE_INDEX)
    assert all(label == IGNORE_INDEX for label in labels[:prompt_length])
    assert labels[prompt_length:] == input_ids[prompt_length:]

    assert decode(input_ids[:prompt_length]).endswith("<assistant>")
    assert decode(labels[prompt_length:]) == format_target(RECORD["fields"]) + "</end>"


def test_too_long_example_is_rejected():
    with pytest.raises(ValueError, match="max-length"):
        encode_example(CharTokenizer(), RECORD, max_length=10)


def test_template_that_rewrites_the_prompt_is_rejected():
    class ShiftingTokenizer(CharTokenizer):
        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
            text = super().apply_chat_template(messages, tokenize, add_generation_prompt)
            return text if add_generation_prompt else "<bos>" + text

    with pytest.raises(ValueError, match="prefix"):
        encode_example(ShiftingTokenizer(), RECORD, max_length=2000)


def test_cli_defaults():
    args = build_parser().parse_args([])
    assert args.rank == 16 and args.alpha == 32
    assert args.target_modules == ["q_proj", "k_proj", "v_proj", "o_proj"]
