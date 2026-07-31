from pathlib import Path
import numpy as np
import evaluate
import logging
from datasets import load_dataset
from transformers.trainer_callback import PrinterCallback
from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    DataCollatorForTokenClassification,
    TrainingArguments,
    Trainer,
    TrainerCallback
)


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = f"{BASE_DIR}/../data/processed_dataset.jsonl"
MODEL_OUTPUT_DIR = f"{BASE_DIR}/../models/mountain-ner-model"
FINAL_MODEL_PATH = f"{BASE_DIR}/../models/mountain-ner-model-final"

# Base pre-trained checkpoint fine-tuned for token classification
MODEL_CHECKPOINT = "microsoft/deberta-v3-base"

# BIO tagging scheme: only one entity type (MOUNTAIN)
LABEL_LIST = ["O", "B-MOUNTAIN", "I-MOUNTAIN"]
LABEL2ID = {label: i for i, label in enumerate(LABEL_LIST)}
ID2LABEL = {i: label for i, label in enumerate(LABEL_LIST)}

SEED = 42
MAX_LEN = 512

# Small learning rate + gradient accumulation to emulate a larger effective batch on limited VRAM
LEARNING_RATE = 1e-5
BATCH_SIZE = 4
GRADIENT_ACCUMULATION_STEPS = 4
NUM_EPOCHS = 10
WEIGHT_DECAY = 0.01


seqeval_metric = evaluate.load("seqeval")

logging.getLogger("transformers").setLevel(logging.ERROR)


class ConsoleLogCallback(TrainerCallback):
    """
    Prints training/eval metrics as a clean table instead of raw dicts and tqdm bars.
    """
    def on_train_begin(self, args, state, control, **kwargs):
        print("\n" + "=" * 75)
        print(
            f"{'Epoch':^8} | {'Train Loss':^12} | {'Eval Loss':^11} | {'Precision':^11} | {'Recall':^9} | {'F1-Score':^9}")
        print("=" * 75)

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if metrics:
            epoch = f"{metrics.get('epoch', 0):.2f}"
            eval_loss = f"{metrics.get('eval_loss', 0):.4f}"
            precision = f"{metrics.get('eval_precision', 0):.4f}"
            recall = f"{metrics.get('eval_recall', 0):.4f}"
            f1 = f"{metrics.get('eval_f1', 0):.4f}"

            train_loss = "N/A"
            if state.log_history:
                for log in reversed(state.log_history):
                    if "loss" in log:
                        train_loss = f"{log['loss']:.4f}"
                        break

            print(f"{epoch:^8} | {train_loss:^12} | {eval_loss:^11} | {precision:^11} | {recall:^9} | {f1:^9}")
            print("-" * 75)


def load_and_split_data(data_path, test_size=0.2):
    """
    Loads the JSON dataset and splits it into train/validation subsets.
    """
    print(f"Load data from {data_path}...")

    raw_dataset = load_dataset("json", data_files=data_path, split="train")

    dataset = raw_dataset.train_test_split(test_size=test_size, seed=SEED)

    print(f"Train set size: {len(dataset['train'])}")
    print(f"Validation set size: {len(dataset['test'])}")

    return dataset


def tokenize_and_align_labels(examples, tokenizer, label2id):
    """
    Tokenizes pre-split word lists and aligns BIO tags with the resulting subtokens.
    Only the first subtoken of each word keeps the label; the rest are masked with -100.
    """
    tokenized_inputs = tokenizer(
        examples["tokens"],
        truncation=True,
        is_split_into_words=True,
        max_length=MAX_LEN
    )

    labels = []

    for i, label in enumerate(examples["ner_tags"]):
        word_ids = tokenized_inputs.word_ids(batch_index=i)
        previous_word_idx = None
        label_ids = []

        for word_idx in word_ids:
            if word_idx is None:
                label_ids.append(-100)
            elif word_idx != previous_word_idx:
                label_ids.append(label2id[label[word_idx]])
            else:
                label_ids.append(-100)

            previous_word_idx = word_idx

        labels.append(label_ids)

    tokenized_inputs["labels"] = labels
    return tokenized_inputs


def compute_metrics(eval_preds):
    """
    Computes precision, recall, F1-score and accuracy during model validation via seqeval.
    """
    logits, labels = eval_preds
    predictions = np.argmax(logits, axis=2)

    true_predictions = [
        [ID2LABEL[p] for (p, l) in zip(prediction, label) if l != -100]
        for prediction, label in zip(predictions, labels)
    ]

    true_labels = [
        [ID2LABEL[l] for (p, l) in zip(prediction, label) if l != -100]
        for prediction, label in zip(predictions, labels)
    ]

    results = seqeval_metric.compute(
        predictions=true_predictions,
        references=true_labels,
        zero_division=0
    )

    return {
        "precision": results["overall_precision"],
        "recall": results["overall_recall"],
        "f1": results["overall_f1"],
        "accuracy": results["overall_accuracy"],
    }


def run_training():
    """
    Orchestrates the full pipeline: data loading, tokenization, training and saving.
    """
    print("1. Tokenizer initialization...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_CHECKPOINT)

    print("2. Dataset preparation...")
    dataset = load_and_split_data(DATA_PATH)

    tokenized_datasets = dataset.map(
        lambda examples: tokenize_and_align_labels(examples, tokenizer, LABEL2ID),
        batched=True,
        remove_columns=dataset["train"].column_names
    )

    print("3. Data Collator initialization...")
    data_collator = DataCollatorForTokenClassification(tokenizer=tokenizer)

    print("4. Model loading...")
    model = AutoModelForTokenClassification.from_pretrained(
        MODEL_CHECKPOINT,
        num_labels=len(LABEL_LIST),
        id2label=ID2LABEL,
        label2id=LABEL2ID
    )

    print("5. Training hyperparameters configuration...")
    training_args = TrainingArguments(
        output_dir=MODEL_OUTPUT_DIR,
        learning_rate=LEARNING_RATE,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        fp16=True,
        num_train_epochs=NUM_EPOCHS,
        weight_decay=WEIGHT_DECAY,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="epoch",
        disable_tqdm=True,
        load_best_model_at_end=True,
        save_total_limit=2,
        push_to_hub=False,
        report_to="none"
    )

    print("6. Trainer initialization...")
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets["train"],
        eval_dataset=tokenized_datasets["test"],
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        callbacks=[ConsoleLogCallback()]
    )
    trainer.remove_callback(PrinterCallback)

    print("7. Starting model training...")
    trainer.train()

    print(f"8. Saving final model as '{FINAL_MODEL_PATH}'...")
    trainer.save_model(FINAL_MODEL_PATH)
    tokenizer.save_pretrained(FINAL_MODEL_PATH)
    print("Complete!")


if __name__ == "__main__":
    run_training()
