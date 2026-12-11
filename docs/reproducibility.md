# Reproducibility

- Python 3.11 is used for local runs and CI. Requirements files pin the primary baseline, test, demo, and transformer dependencies.
- The MASSIVE manifest records the Hub revision, official archive URL, and SHA-256 of the extracted locale file. The official test partition remains the held-out cohort.
- Each baseline chooses the SVM C value from 0.3, 1, and 3 by development macro F1. The test data are evaluated after fitting and model reload.
- The baseline learns word unigrams and bigrams plus character 2–5-grams. The slot tagger uses a fixed context window and the original text. Changing the input strategy affects the intent experiment.
- The controlled Arabic-only Egyptian experiment trains and tunes on Arabic variants and evaluates all three representations of the same held-out groups.
- Transformer profiles set seed, learning rate, batch size, maximum token length, epochs, and quick-step budget. GPU is selected when CUDA is available. The quick CPU profile uses batches of two. Full CPU training uses length-grouped batches of 16 on standard GitHub runners, with development-loss checkpoint selection and early stopping. Transformer results from two training steps are implementation checks.
- Baseline checkpoints are serialized with Joblib. Load artifacts that you created locally or have verified as trusted. Transformer checkpoint evaluation reloads each saved head.
- Raw corpus data, review work, checkpoints, and the virtual environment are ignored by Git. The public source manifest includes metadata and aggregates.
- The [README](../README.md) provides commands for preparing data, fitting models, evaluating runs, opening the demo, and running tests.

The report generator reads saved local metrics and can reuse the tracked aggregate evidence for transformer runs completed on GitHub. Corpus text and full checkpoints stay outside the repository.
