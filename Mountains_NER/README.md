# Mountains NER

A named entity recognition (NER) model that finds **mountain peak names** in English text - for example *Mount Hoverla*, *Ben Nevis*, *Cerro Torre*, *Everest*. The model is a microsoft/deberta-v3-base encoder fine-tuned for token classification with a BIO tagging scheme (O, B-MOUNTAIN, I-MOUNTAIN).

## Task definition

The model is trained to extract only **individual peaks/summits** - a mountain the text treats as something that can be climbed, ascended, viewed, or stood on, including its "Mount ..." / "... Peak" forms (*Mount Hoverla*, *Denali Peak*). It is explicitly trained to **ignore**:

- **Mountain ranges and general geographic regions** - "the Carpathians", "the Himalayas", "the Alps" are ranges, not single peaks, and are not tagged.
- **Look-alike names that are not mountains** - person names/surnames, brands, products, companies, and sports teams that happen to sound like a mountain (e.g. *Emily Peak*, *Montblanc pens*, *Alpine FC*, *Summit Financial Group*) must **not** be tagged, even when a real mountain is mentioned in the very same sentence.

Fictional or legendary peaks are treated as mountains too, as long as the text grammatically presents them as one (climbed, viewed, has a summit/ridge, etc.) - the goal is to learn the *syntactic role* of a mountain name, not to memorize a gazetteer of real-world peaks.

## About model

- **Architecture:** **microsoft/deberta-v3-base** plus a token classification head (3 labels: O, B-MOUNTAIN, I-MOUNTAIN).
- **Training:** AutoTokenizer with a data collator for token classification, Hugging Face Trainer, fp16, gradient accumulation, evaluated every epoch with seqeval (precision/recall/F1), best checkpoint kept automatically.
- **Link to model weighs:** [Deym0s/mountain-ner-deberta-v3](https://huggingface.co/Deym0s/mountain-ner-deberta-v3)

## Project structure

```
Mountains_NER/
├── data/
│   ├── raw_dataset.jsonl          # LLM-generated samples, before tokenization
│   ├── processed_dataset.jsonl    # tokenized texts with aligned BIO tags, used for training
│   └── inference_dataset.jsonl    # small held-out set (with ground truth) used for demo/evaluation
├── models/
│   └── mountain-ner-model-final/  # final fine-tuned model + tokenizer, download from Hugging Face Hub or train locally
├── notebooks/
│   ├── dataset_creation.ipynb     # generates raw_dataset.jsonl via an LLM, then builds processed_dataset.jsonl
│   ├── dataset_analysis.ipynb     # EDA: category balance, text length, mountain-name frequency
│   └── demo_inference.ipynb       # loads the final model, runs qualitative + quantitative inference demos
├── reports/                       # improvement ideas report (PDF)
├── src/
│   ├──download_weights.py         # fetches the model weights from Hugging Face Hub for any user
│   ├── train.py                   # trains the token classification model end-to-end
│   └── inference.py               # CLI script for running the trained model on a single text
├── requirements.txt
└── README.md
```

## Dataset generation process

There is no large ready-made dataset of labeled mountain names, so the dataset is **synthetically generated with an LLM** (llama-3.3-70b-versatile, served via the Groq API) instead of manual annotation - see the dataset creation notebook (notebooks/dataset_creation.ipynb).

**1. Prompted generation.** For every sample, a random scenario/style pair and a random region (e.g. "the Ukrainian Carpathians", "the Japanese Alps") are combined into a prompt. The LLM is instructed with strict extraction rules (extract only peaks/summits being climbed/viewed/ascended; never extract ranges, rivers, or cities; never extract a mountain-sounding word used as a person's name, brand, or team) and must return raw JSON with the generated text plus the list of mountain names inside it, validated against a Pydantic schema.

**2. Four sample categories**, sampled according to the target distribution defined in the notebook:

| Category | Share | Purpose |
|----------|-------|---------|
| **Positive** | 35% | Text with one or more real (or fictional-but-grammatically-real) mountains - teaches the model what a mountain mention actually looks like across many styles (news, blog, folklore, academic, etc.). |
| **Negative** | 25% | Text with **no** mountains at all (city walks, ocean trenches, deserts, tech conferences) - teaches the model to output the "outside" tag and not hallucinate mountains where there are none. |
| **Decoy** | 20% | Text containing a mountain-*sounding* word that is **not** a mountain - a surname (*Mr. Everest*), a brand (*Patagonia jacket*), a sports team (*Alpine FC*), a company (*Summit Financial Group*) - teaches the model to suppress false positives on look-alike names. |
| **Mixed** | 20% | The hardest and most important case: a **real mountain and a decoy in the same text** (e.g. wearing a *Montblanc* watch while climbing *Ben Nevis*) - teaches the model to tell them apart from context rather than from the surface form of the word. |

**3. Validation and retries.** Every generated sample is checked before being kept: extracted mountain names must literally occur in the generated text, positive/mixed samples must contain at least one mountain, and negative/decoy samples must contain none. Samples that fail these checks are retried a limited number of times or discarded, and generation is resumable - it skips categories that already have enough samples in the raw dataset file.

**4. BIO tagging.** The raw text/mountains pairs are converted to token-level tags: the text is tokenized with a blank spaCy English tokenizer, each mountain name's character span is located and mapped to token indices, and tokens are labeled B-MOUNTAIN / I-MOUNTAIN / O. The result is the processed dataset file, which is what the training script actually trains on.

The inference dataset file is a separate, smaller batch generated the same way and held out from training - it is only used in the demo notebook for qualitative stress tests and quantitative precision/recall/F1 evaluation.

## Setting up the project from scratch

### 1. Clone the repository and install dependencies

```bash
git clone https://github.com/Deyym0s/Quantum_Task.git
cd Mountains_NER
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Get the model weights - download from Hugging Face OR train it yourself

**Option A - download the ready-made weights from the Hugging Face Hub** (fast, recommended):

```bash
python src/download_weights.py
```

The script installs `huggingface_hub` automatically if it's missing, and downloads the
weights into `models/mountain-ner-model-final/`. If the weights are already present in
that folder, the script does nothing; use the `--force` flag to re-download anyway.

**Option B - train the model yourself** (requires a GPU and some time):

```bash
python src/train.py
```

The script reads `data/processed_dataset.jsonl`, fine-tunes `microsoft/deberta-v3-base`,
and saves the best checkpoint to the same `models/mountain-ner-model-final/` folder once training finishes.

### 3. Run inference on a single sample via the CLI

```bash
python src/inference.py --text "Climbers reached the summit of Mount Hoverla at dawn."
```

By default the script loads the model from `models/mountain-ner-model-final`; a custom
path can be passed with `--model_path`.

### 4. Demo notebook

Open `notebooks/demo_inference.ipynb` - it runs the model on three cases, plus qualitative and quantitative evaluation.

## Possible improvements

See the improvement ideas report (reports/Mountains_NER_Report.pdf) for the full report on limitations and ideas to improve the solution further.
