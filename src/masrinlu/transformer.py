import gc
import math
import platform
import time

import torch
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    set_seed,
)

from masrinlu.cli import OUTPUTS, partitions
from masrinlu.data import load_json, save_json
from masrinlu.evaluation import evaluate, export
from masrinlu.text import align_tokens, decode_bio


class EncodedDataset(Dataset):
    def __init__(self, rows, tokenizer, max_length, label_ids, task):
        self.items, self.offsets = [], []
        for row in rows:
            encoded = dict(
                tokenizer(
                    row["text"],
                    truncation=True,
                    max_length=max_length,
                    return_offsets_mapping=True,
                )
            )
            offsets = encoded.pop("offset_mapping")
            self.offsets.append(offsets)
            if task == "intent":
                encoded["labels"] = label_ids[row["intent"]]
            else:
                tags = align_tokens(offsets, row["slots"])
                encoded["labels"] = [
                    -100 if tag is None else label_ids.get(tag, -100) for tag in tags
                ]
            self.items.append(encoded)

    def __getitem__(self, index):
        return self.items[index]

    def __len__(self):
        return len(self.items)


def train_head(source, revision, task, tokenizer, labels, parts, config, output):
    set_seed(config["seed"])
    label_ids = {label: index for index, label in enumerate(labels)}
    encoded = [
        EncodedDataset(rows, tokenizer, config["max_length"], label_ids, task)
        for rows in parts
    ]
    is_intent = task == "intent"
    model_type = (
        AutoModelForSequenceClassification
        if is_intent
        else AutoModelForTokenClassification
    )
    model = model_type.from_pretrained(
        source,
        revision=revision,
        id2label=dict(enumerate(labels)),
        label2id=label_ids,
        use_safetensors=config["use_safetensors"],
    )
    collator = (
        DataCollatorWithPadding(tokenizer)
        if is_intent
        else DataCollatorForTokenClassification(tokenizer)
    )
    smoke = config["freeze_encoder"]
    if smoke:
        model.base_model.requires_grad_(False)
    batch = config["batch_size"]
    if not torch.cuda.is_available():
        batch = config.get("cpu_batch_size", min(batch, 2))
    args = TrainingArguments(
        output_dir=str(output / "training"),
        learning_rate=config["learning_rate"],
        num_train_epochs=config["epochs"],
        max_steps=config["max_steps"],
        per_device_train_batch_size=batch,
        per_device_eval_batch_size=batch,
        eval_strategy="epoch",
        group_by_length=not smoke,
        save_strategy="no" if smoke else "epoch",
        load_best_model_at_end=not smoke,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        save_total_limit=1,
        save_only_model=True,
        logging_steps=1 if smoke else 50,
        seed=config["seed"],
        report_to="none",
        dataloader_pin_memory=torch.cuda.is_available(),
        disable_tqdm=True,
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=encoded[0],
        eval_dataset=encoded[1],
        processing_class=tokenizer,
        data_collator=collator,
        callbacks=[] if smoke else [EarlyStoppingCallback(early_stopping_patience=2)],
    )
    trainer.train()
    if not all(
        math.isfinite(item.get("loss", item.get("eval_loss", 0)))
        for item in trainer.state.log_history
    ):
        raise RuntimeError("Non-finite training or validation loss")
    trainer.save_model(str(output / "model"))
    save_json(output / "log.json", trainer.state.log_history)
    plot_losses(trainer.state.log_history, output / "loss.png")
    del trainer, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    saved = model_type.from_pretrained(output / "model", local_files_only=True).to(
        device
    )
    saved.eval()
    predicted = []
    with torch.inference_mode():
        for index in range(0, len(encoded[2]), batch):
            items = encoded[2].items[index : index + batch]
            inputs = collator(
                [
                    {key: value for key, value in item.items() if key != "labels"}
                    for item in items
                ]
            )
            logits = saved(
                **{key: value.to(device) for key, value in inputs.items()}
            ).logits
            classes = logits.argmax(dim=-1).tolist()
            if is_intent:
                confidence = logits.softmax(dim=-1).amax(dim=-1).tolist()
                predicted.extend(
                    (labels[label], score)
                    for label, score in zip(classes, confidence, strict=True)
                )
            else:
                for relative, sequence in enumerate(classes):
                    offset_index = index + relative
                    offsets = encoded[2].offsets[offset_index]
                    tags = [labels[label] for label in sequence[: len(offsets)]]
                    predicted.append(
                        decode_bio(parts[2][offset_index]["text"], offsets, tags)
                    )
    return predicted


def plot_losses(history, output):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    figure, axis = plt.subplots(figsize=(6, 4), layout="constrained")
    for key, label in (("loss", "Training"), ("eval_loss", "Development")):
        pairs = [(point["step"], point[key]) for point in history if key in point]
        if pairs:
            steps, values = zip(*pairs)
            axis.plot(steps, values, marker="o", label=label)
    axis.set(xlabel="Optimizer step", ylabel="Cross-entropy loss")
    axis.legend()
    figure.savefig(output, dpi=135)
    plt.close(figure)


def smoke_part(rows, limit):
    if limit is None:
        return rows
    selected, seen = [], set()
    for row in rows:
        if row["intent"] not in seen:
            selected.append(row)
            seen.add(row["intent"])
        if len(selected) == limit:
            break
    included = {row["example_id"] for row in selected}
    selected.extend(row for row in rows if row["example_id"] not in included)
    return selected[:limit]


def run_transformer(model_name, benchmark, mode, path):
    start = time.perf_counter()
    config = load_json(path)
    model_config = config["models"][model_name]
    source = model_config["id"]
    revision = model_config["revision"]
    settings = config[mode] | {"use_safetensors": model_config["use_safetensors"]}
    if not torch.cuda.is_available():
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    parts = partitions(benchmark, mode)
    intents = sorted({row["intent"] for row in parts[0]})
    entities = sorted({slot["slot_label"] for row in parts[0] for slot in row["slots"]})
    tags = ["O"] + [f"{prefix}-{label}" for label in entities for prefix in ("B", "I")]
    if mode == "quick":
        # Build label mappings from the fit partition, with a tiny training and evaluation cohort.
        limit = settings["evaluation_limit"]
        parts = [smoke_part(part, limit) for part in parts]
    tokenizer = AutoTokenizer.from_pretrained(source, revision=revision, use_fast=True)
    if not tokenizer.is_fast:
        raise RuntimeError("Exact span extraction requires a fast tokenizer")
    output = OUTPUTS / mode / benchmark / model_name
    intent = train_head(
        source,
        revision,
        "intent",
        tokenizer,
        intents,
        parts,
        settings,
        output / "intent",
    )
    slots = train_head(
        source, revision, "slots", tokenizer, tags, parts, settings, output / "slots"
    )
    report = evaluate(
        parts[2],
        [
            (label, score, spans)
            for (label, score), spans in zip(intent, slots, strict=True)
        ],
    )
    report["configuration"] = settings | {
        "source": source,
        "revision": revision,
        "mode": mode,
        "benchmark": benchmark,
        "partition_sizes": list(map(len, parts)),
        "torch": torch.__version__,
        "python": platform.python_version(),
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "elapsed_seconds": time.perf_counter() - start,
    }
    export(output, report)
    print(f"{model_name} {benchmark} {mode}: saved and reloaded both fine-tuned heads.")
