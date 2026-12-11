# MasriNLU

**Robust Intent Recognition and Slot Extraction Across Egyptian Arabic, Arabizi, and Code-Switched Text**

DSAI 353 — Natural Language Processing · Hossam Elsabbagh and Mohamed Ahmed

MasriNLU predicts a request intent and extracts labeled spans such as dates, times, tasks, events, recipients, and locations. The project asks how often an interpretation survives a change in script or a switch between Arabic and English.

| Study | Supervision | Role |
| --- | --- | --- |
| MASSIVE Arabic (`ar-SA`) | Official intent and slot labels | Fit and score on the original ontology |
| Egyptian cross-script pilot | Project-authored templates, automated offsets, zero human-reviewed examples | Compare Arabic, Arabic–English, and Arabizi on paired requests |
| ArE-CSTD and Nile-Chat | Supplementary corpora | Inspect provenance and access restrictions |

[Measured results](docs/results.md) · [Academic report](docs/academic_report.md) · [Submission PDF](docs/MasriNLU-report.pdf) · [Dataset card](docs/dataset_card.md) · [Annotation guidelines](docs/annotation_guidelines.md)

```mermaid
flowchart LR
  A[Original utterance] --> B[Script detection]
  A --> C[Raw or normalized features]
  C --> D[Word and character TF-IDF + Linear SVM]
  A --> E[Temporal rules or BIO tagger]
  D --> F[Intent and SVM margin]
  E --> G[Exact original-text spans]
  F --> H[Structured interpretation]
  G --> H
```

The transformer path replaces the intent and slot predictors with two independently fine-tuned heads and decodes BIO tags using fast-tokenizer character offsets.

## Run locally

Use Python 3.11, with commands run from the repository root. Windows PowerShell setup:

```powershell
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -e . -r requirements-dev.txt
& $py -m masrinlu.cli prepare --benchmark all
& $py -m masrinlu.cli sources
& $py scripts/run_pipeline.py --mode quick
& $py scripts/run_pipeline.py --mode full
& $py -m ruff check .
& $py -m ruff format --check .
& $py -m pytest -q
```

On macOS or Linux, use `.venv/bin/python` in place of `& $py`. Preparation writes dataset audits under `outputs/` and the reviewer CSV under `data/processed/`. Baseline runs also evaluate both slot methods, export metrics JSON and summary CSV, and generate a confusion matrix. Quick mode uses a small stratified MASSIVE subset. The Egyptian pilot is small enough to use its entire predefined partitions in both modes.

### Independent experiments

```powershell
& $py -m masrinlu.cli baseline --benchmark massive --mode full --strategy normalized
& $py -m masrinlu.cli baseline --benchmark egyptian --mode full --strategy transliterated
& $py -m masrinlu.cli egyptian-improved
& $py -m masrinlu.cli baseline --benchmark egyptian --mode full --strategy raw --train-script arabic
& $py -m pip install -r requirements-transformers.txt
& $py -m masrinlu.cli transformer --model camelbert --benchmark massive --mode quick
& $py -m masrinlu.cli transformer --model xlmr --benchmark massive --mode quick
```

Add `--transformers` to the complete pipeline to request both backbones on both benchmarks. Quick transformer mode freezes the pretrained encoder and runs two training steps per head. Full transformer mode updates the entire encoder and selects the checkpoint by validation loss. The manual full-training workflow runs both backbones on both benchmarks and exports aggregate metrics and loss plots. See the [full-training run](https://github.com/Hossam-elsabbagh/masri-nlu-cross-script/actions/runs/48822768979) and [verified metrics](docs/transformer_full_results.json). The full experiments use standard CPU runners. Local training can use CUDA when available and requires disk space for model checkpoints. See [reproducibility](docs/reproducibility.md).

The CPU smoke checks trained and reloaded both task heads for both backbones on both datasets. The workflow publishes aggregate metrics and loss logs. See the [transformer evidence](docs/transformer_smoke_results.json) and the [recorded GitHub Actions run](https://github.com/Hossam-elsabbagh/masri-nlu-cross-script/actions/runs/48821271153).

### Local demo

```powershell
& $py -m pip install -r requirements-demo.txt
& $py demo/app.py
```

Open [the local Gradio demo](http://127.0.0.1:7860). The demo prefers the Egyptian profile selected on development and falls back to the original hybrid baseline when that artifact is unavailable. It includes request examples in all three writing styles. Each model is loaded from a real local checkpoint. The prediction includes original-text slots, warnings, and a decision margin when the SVM supplies the intent. For example, the intended interpretation of “fakarni bel meeting bokra el sa3a 6 masa2an” is `CREATE_REMINDER`, with task `meeting`, date `tomorrow`, and time `18:00`. Use the demo to inspect its actual prediction. The slot normalizer leaves an ambiguous “6” unresolved.

```powershell
& $py -m masrinlu.cli predict --model outputs/full/egyptian/improved/baseline.joblib --slot-method egyptian "fakarni bel meeting bokra el sa3a 6 masa2an"
```

## Project files

| Path | Purpose |
| --- | --- |
| `src/masrinlu/` | Corpus preparation, preprocessing, modeling, evaluation, and CLI |
| `configs/transformers.json` | Pretrained backbones and training profiles |
| `demo/` | Local Gradio app and example inputs |
| `tests/` | Lightweight tests of spans, split isolation, metrics, training, and inference |
| `docs/` | Methodology, source manifest, results, and academic report |
| `outputs/` | Local models, metrics, logs, and figures |
| `.github/workflows/tests.yml` | CPU test workflow without dataset downloads |

MASSIVE uses CC BY 4.0. The ArE-CSTD card gives conflicting usage terms, so this project records metadata and excludes corpus text. Nile-Chat Arabizi-Egypt is gated and lists CC BY-NC 4.0. External datasets and model weights retain their own terms. See the [dataset card](docs/dataset_card.md) and [citation metadata](CITATION.cff).

## Export the report

```powershell
& $py scripts/report_results.py
& $py -m pip install -r requirements-report.txt
& $py scripts/export_pdf.py
& $py scripts/verify_demo.py
```

Report generation reads local metric artifacts, writes the Markdown results, and regenerates class distribution figures. The PDF is saved to `outputs/pdf/MasriNLU-report.pdf`. The demo check requires the optional Gradio dependencies and the full Egyptian baseline.
