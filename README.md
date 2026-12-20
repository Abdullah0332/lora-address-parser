# lora-address-parser

Parses a messy postal address into seven JSON fields. It exists to measure whether a
0.5B-parameter chat model with a LoRA adapter fixes the cases where a rule-based parser
fails, and what that costs on the cases the rules already get right.

```
$ python -m address_parser.baseline "Hauptstr. 12a, Whg. 3, D-10115 Berlin"
{
  "street": "Hauptstraße",
  "house_number": "12a",
  "unit": "3",
  "postal_code": "10115",
  "city": "Berlin",
  "state": null,
  "country": "DE"
}
```

The repository has four parts:

1. A generator for synthetic addresses in seven formats (DE, AT, CH, NL, FR, US, GB) with
   controlled noise.
2. A rule-based parser, used as the baseline. This is what produced the output above.
3. A LoRA fine-tuning script for a small open chat model (`Qwen/Qwen2.5-0.5B-Instruct`).
4. One evaluation script that scores all three parsers (rules, base model, fine-tuned model)
   with the same field-level exact match metric.

Status: parts 1, 2 and 4 run and are tested. The fine-tuning script is written and its
tokenisation logic is unit-tested, but **no model has been trained or evaluated yet**. There
are no LLM numbers in this README. See [Not run yet](#not-run-yet).

Regular expressions handle "street, postal code city" well. They break when a recipient
name, a floor note and the address arrive as one string without separators, because nothing
marks where the name ends and the street starts. A language model can use what the words
mean, which is the reason to compare the two.

## How it works

```mermaid
flowchart LR
    L[lexicon.py<br/>street parts, cities] --> G[generator.py<br/>clean address + noise]
    G --> TR[data/train.jsonl<br/>data/val.jsonl]
    G --> TE[data/test.jsonl<br/>held-out names]
    TR --> T[train_lora.py<br/>PEFT LoRA]
    T --> A[LoRA adapter]
    TE --> E[evaluate.py]
    B[baseline.py<br/>rules] --> E
    M[base model] --> E
    A --> E
    E --> R[results/*.json<br/>exact match per field]
```

### Output schema

Seven fields, always all present, `null` when the address does not contain one:
`street`, `house_number`, `unit`, `postal_code`, `city`, `state`, `country`.

The task is extraction with light normalisation:

- Street types are written in full (`Str.` becomes `Straße`, `St` becomes `Street`).
- `country` is an ISO 3166-1 alpha-2 code, and only set when the text states the country
  (`Germany`, `Deutschland`, `DE`, or a `D-` prefix on the postal code). It is not inferred.
- `state` is the two-letter US code, also when the text says `Illinois`.
- Typos and transliteration are kept as written. `Muenchen` stays `Muenchen`. Correcting them
  needs a gazetteer, which is a different task.

### Synthetic data (`generator.py`, `lexicon.py`)

All data in this project is synthetic. A record starts as a clean address built from word
lists: a street base plus a street type (`Haupt` + `straße`, `Main` + ` Street`,
`Rue ` + `de la Paix`), a real city name, and a random postal code in the right format. The
postal code does not belong to the city next to it.

Noise is then applied with fixed probabilities (constants at the top of `generator.py`):

| noise | example | changes gold fields? |
|---|---|---|
| abbreviated street type | `Hauptstr.`, `Main St`, `Av. Victor Hugo` | no |
| layout | separate lines, commas, or one line with no separators | no |
| locality first | `10115 Berlin, Hauptstr. 12` | no |
| case | `HAUPTSTRASSE 5`, `hauptstraße 5` | no |
| country form | omitted, name, code, or `D-10115` | sets `country` or leaves it null |
| compact postal code | `LS14AB`, `1012AB` | no |
| glued house number | `Hauptstr.12` | no |
| recipient line | `c/o Anna Weber`, `Smith Ltd` | no (belongs to no field) |
| floor or building note | `2. OG`, `3rd Floor` | no (belongs to no field) |
| missing postal code | | `postal_code` is null |
| typo | `Belrin` | yes, gold keeps the typo |
| transliteration | `Muehlenstrasse`, `Eglise` | yes, gold keeps it |

Every record stores which noise it received, so results can be broken down by noise type.

The test split uses street bases and cities that the train and validation splits never see
(every fourth lexicon entry is held out). A model that memorises the training names gets no
credit for it on the test split.

### Baseline (`baseline.py`)

A fixed sequence of regular expressions: take out the unit, then the country, then the postal
code (and the US state in front of it), read the city next to the postal code, and parse the
first remaining line that looks like "street + number" or "number + street". It has no list
of cities or streets. It knows postal code formats, country names, US states and street-type
abbreviations.

### LoRA fine-tuning (`train_lora.py`, `prompts.py`, `llm.py`)

Each training example is a chat: a system prompt that describes the schema, the address as
the user message, and the JSON as the assistant message. The loss is computed on the
assistant message only; prompt tokens are labelled -100. LoRA matrices (rank 16, alpha 32) go
on the attention projections `q_proj`, `k_proj`, `v_proj`, `o_proj`, and only those are
trained and saved.

`prompts.py` builds the prompt and parses the model's answer. It has no torch dependency. If
the model returns something that is not a JSON object, every field counts as missing and the
record is counted in `invalid output rate`.

### Metric (`metrics.py`)

Exact match per field after lower-casing and collapsing whitespace. `casefold` also maps `ß`
to `ss`, so `Hauptstraße` equals `HAUPTSTRASSE`. Two numbers per field:

- accuracy over all records, where "both null" counts as a match
- accuracy over the records where gold has a value, because the first number flatters fields
  that are usually empty

Plus full-record exact match: all seven fields right.

## How to run

Python 3.10 or newer. The generator, the baseline and the evaluation of the baseline use only
the standard library.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# 1. Generate the data (seeded, so this reproduces the same files)
python -m address_parser.generator --out data --n-train 8000 --n-val 500 --n-test 2000 --seed 13

# 2. Parse one address with the rules
python -m address_parser.baseline "12 High St, Leeds LS1 4AB, UK"

# 3. Score the baseline
python -m address_parser.evaluate --data data/test.jsonl --predictor baseline \
    --out results/baseline_test.json
```

`data/*.jsonl` is git-ignored. `data/sample/test_sample.jsonl` holds the first 40 test
records so the format is visible without running anything.

Training and model evaluation (not run yet):

```bash
pip install -r requirements-train.txt

# before: the base model without fine-tuning
python -m address_parser.evaluate --data data/test.jsonl --predictor hf \
    --out results/base_model_test.json

# train
python -m address_parser.train_lora --train data/train.jsonl --val data/val.jsonl \
    --output outputs/lora-qwen-0.5b

# after: the base model with the adapter
python -m address_parser.evaluate --data data/test.jsonl --predictor hf \
    --adapter outputs/lora-qwen-0.5b --out results/lora_test.json
```

No API key is needed. `.env.example` documents `HF_TOKEN`, which is only used when
`--base-model` is a gated model.

## Tests

```bash
pytest -q
```

54 tests. They cover the generator (determinism, held-out pools, gold fields consistent with
the text), the baseline (hand-written addresses per country, plus a score floor on generated
data), the metric, prompt building and output parsing, and the label masking in
`train_lora.encode_example` using a stand-in tokenizer. None of them need torch.
`.github/workflows/tests.yml` runs the same command on Python 3.10 and 3.12.

## Results

Synthetic data only. These numbers say how the rules do on this generator's output. They are
not a measurement on real addresses.

Produced with the two commands from "How to run" (generator with `--seed 13`, then
`evaluate --data data/test.jsonl --predictor baseline`). The full report is in
`results/baseline_test.json`.

Rule-based baseline, 2,000 synthetic test records, full-record exact match **91.5%**:

| field | accuracy % | records with a value | accuracy % when present |
|---|---|---|---|
| street | 92.0 | 2000 | 92.0 |
| house_number | 95.2 | 2000 | 95.2 |
| unit | 100.0 | 369 | 100.0 |
| postal_code | 99.7 | 1905 | 100.0 |
| city | 97.1 | 2000 | 97.1 |
| state | 99.7 | 295 | 97.6 |
| country | 100.0 | 1021 | 100.0 |

Almost all errors are in one place. "Hard noise" means the record has a recipient line, a
floor note or no postal code:

| layout, hard noise | records | full-record exact match % |
|---|---|---|
| comma, hard noise | 336 | 99.1 |
| comma, no hard noise | 458 | 100.0 |
| multiline, hard noise | 331 | 98.8 |
| multiline, no hard noise | 466 | 100.0 |
| single_line, hard noise | 167 | 3.6 |
| single_line, no hard noise | 242 | 98.8 |

With line breaks or commas the rules can drop a recipient line because it is a separate
segment. On one line, `Mr Taylor 29 London Close Bath UK` gives the rules nothing to split
on, and they fail on nearly every such record.

Per country:

| locale | records | full-record exact match % |
|---|---|---|
| AT | 165 | 95.8 |
| CH | 154 | 92.2 |
| DE | 695 | 90.8 |
| FR | 232 | 93.5 |
| GB | 279 | 91.0 |
| NL | 180 | 93.3 |
| US | 295 | 87.8 |

On the 500-record validation split (same street and city pool as training) the baseline
scores 90.4% full-record exact match (`results/baseline_val.json`).

What the tables show:

- Without recipient lines, floor notes or missing postal codes the rules solve nearly all of
  it: the three "no hard noise" rows are between 98.8% and 100%. A rule-based score on
  synthetic data mostly measures how many assumptions the generator and the rules share.
  Both were written by the same person, so they share a lot.
- The room for a fine-tuned model is the 8.5% of records the rules get wrong, mainly the 167
  single-line records with hard noise. A model that reaches 95% overall but drops below the
  rules on the easy 90% would be a worse parser for most inputs. The per-layout table is
  there to catch that.

## Not run yet

| what | status | what it needs |
|---|---|---|
| LoRA training (`train_lora.py`) | written, never executed | `pip install -r requirements-train.txt` (several GB), download of the base model from Hugging Face (about 1 GB), a GPU or Apple Silicon. Training time is not measured. |
| Base model evaluation, "before" (`evaluate --predictor hf`) | written, never executed | same packages and model download; 2,000 greedy generations |
| Fine-tuned evaluation, "after" (`evaluate --predictor hf --adapter ...`) | written, never executed | a trained adapter |
| GitHub Actions workflow | written, never executed | pushing the repository to GitHub |
| Python 3.10 and 3.12 | not tested locally | the tests were run on Python 3.13.9 only |

Because the training script has not run, expect to fix something on first contact with real
library versions. The parts most likely to need attention are the `TrainingArguments` names
(they change between transformers releases; `eval_strategy` needs 4.41 or newer) and the
LoRA `--target-modules` if you use a base model with different layer names.

## Limitations

- The data is synthetic and the lexicon is small: 20 to 60 street bases and 16 to 44 cities
  per country. Real addresses have a much longer tail (PO boxes, rural routes, building
  names, districts, addresses in other scripts).
- The baseline was written by the person who wrote the generator and was tuned by looking at
  failures on generated training records. Its score here is an upper bound on what these
  rules would do on real data.
- The baseline assumes a postal code is present and uses it as the anchor. Without one it
  gets 75.8% of records right. It also splits a separator-free "city street number" line by
  taking the first word as the city, which is wrong for multi-word cities.
- Postal codes are random and do not match their city, so a model trained on this data
  learns nothing about which code belongs where.
- Exact match is strict. `Main Street` against `Main St` is a miss, the same as an empty
  prediction.
- The country is never inferred. A parser that fills in `DE` for `10115 Berlin` is marked
  wrong when the text did not say so. That is a choice of task definition; a production
  parser would probably want the inference.
- Seven countries, all in Latin script.

## Next steps

1. Run the base model and the fine-tuned model and add both rows to the results, with the
   per-layout breakdown next to the baseline's.
2. Evaluate on real data. OpenAddresses publishes open address points per country; rendering
   those through the same noise functions would replace the small lexicon and give real
   street, city and postal code combinations.
3. Hand-label a few hundred real messy addresses (for example from public company imprint
   pages) as a test set that no generator has touched.
4. Try constrained decoding so the model can only emit valid JSON with the seven keys, and
   compare the invalid output rate with and without it.
5. Add a `recipient` field. Dropping the name line is enough for geocoding, but a real
   intake pipeline wants it.

## License

MIT, see [LICENSE](LICENSE).
