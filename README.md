# How much do two typos cost?

**Egor Lukavenko · ODS NLP course · Autumn 2026**

[Read the paper](report/main.pdf) · [Open the notebook in Colab](https://colab.research.google.com/github/CO0LGIRL/banking77-typos/blob/main/notebooks/Banking77.ipynb) · [All scores](results/metrics.csv) · [Paired comparisons](results/paired.csv)

The task is to route an English banking request to one of 77 intents. Two simulated typing errors cost the word SVM 17.60 percentage points of accuracy. Our best system on this stress test combines a linear classifier with a frozen MiniLM encoder. Both read text repaired using the training vocabulary. Its accuracy drops by 0.83 points.

![Accuracy by number of edits](report/accuracy.png)

| Model | Original | One edit | Two edits | Macro F1, two edits |
|---|---:|---:|---:|---:|
| Word SVM | 88.83 | 81.88 | 71.23 | 71.37 |
| Character SVM | 90.16 | 87.76 | 85.00 | 84.96 |
| Augmented word + character SVM | 90.71 | 88.44 | 86.18 | 86.17 |
| Same SVM after repair | 90.78 | 90.65 | 90.45 | 90.44 |
| MiniLM | 92.89 | 84.51 | 71.55 | 71.71 |
| MiniLM after repair | 92.86 | 92.37 | 91.53 | 91.53 |
| Fusion without repair | 94.22 | 89.48 | 81.29 | 81.33 |
| **Fusion after repair** | **94.12** | **93.67** | **93.29** | **93.28** |

Numbers are percentages. The first three columns show accuracy. Two-edit scores average three draws on the same 3,080 test rows. The [full table](results/metrics.csv) includes DistilBERT, the majority baseline, ablations and each edit family.

## What makes the difference?

The lexicon reverses likely errors before classification. It uses no test labels and never sees which edits were applied. We tune the fusion weight on a separate validation split. At the selected weight, standardized MiniLM logits contribute 80% and standardized sparse margins contribute 20%.

Under the five modeled errors, repair adds 12.00 points to fusion accuracy at two edits (paired 95% bootstrap interval 11.11 to 12.94). It costs 0.10 points on the original test. We explored the repair step after seeing early baseline results. The comparisons are exploratory.

The dictionary is specialized. When two random extra letters differ from their neighbors, the augmented sparse model scores 86.49% before repair and 86.43% after it. This [shift test](results/shift.csv) covers the sparse models only. The results do not establish robustness to natural misspellings or a new benchmark record.

## Verify the published scores

Use Python 3.9–3.12 and curl. The reference run used Python 3.9.6 on Apple Silicon, CPU for MiniLM and Metal for DistilBERT. Set up an isolated environment from the repository root.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/verify.py
```

This checks per-row predictions against the aggregate scores without downloading models. In [predictions.csv](results/predictions.csv), index is the zero-based row in the official test CSV and class IDs follow categories.json. Each case uses the same ordering. The two-edit cases are two0, two1 and two2. The case called insert duplicates an existing letter.

## Reproduce the experiments

The following commands replace the generated tables and figures in the working copy. Run them in a fresh checkout to keep the published files intact.

```bash
python src/download.py
python -m pytest -q
python src/sparse.py
python src/repair.py
python src/shift.py
```

For a CPU-only sparse study, run `python src/evaluate.py --stage sparse` and `python src/figures.py` now. To reproduce the complete table, continue with the same checkout.

```bash
python -m pip install -r requirements-neural.txt
python src/download.py --models
python src/neural.py mini
python src/neural.py mini_fixed
python src/neural.py distil
python src/evaluate.py
python src/verify.py
python src/figures.py
tectonic report/main.tex
```

The neural runs automatically choose CUDA, Metal or CPU. Scores can vary across hardware and numerical libraries. Tectonic is optional for generating the PDF. For Overleaf, upload the contents of report/ and select XeLaTeX with main.tex as the main document. The results table and figure are generated from the CSV. Check the narrative against any new run before distributing a rebuilt paper.

## Data and audit

[PolyAI BANKING77](https://github.com/PolyAI-LDN/task-specific-datasets/tree/master/banking_data) comes from [Casanueva et al. (2020)](https://aclanthology.org/2020.nlp4convai-1.5/). We remove normalized training duplicates and training matches to test requests, then hold out 1,000 training rows for validation. This leaves 8,992 training examples. The official test set remains intact. No raw dataset or model weights are bundled. The downloader checks SHA-256 digests and pins both model revisions.

Each corruption changes a word by swapping letters, deleting one, doubling one, pressing a horizontal QWERTY neighbor or inserting a space. The second edit uses another word. Separate streams control the splits and draws. [Audit notes](results/audit.csv) capture a model-assisted check of 40 rows sampled from two1 with Python random seed 77. Two damaged phrases looked ambiguous. These flags are diagnostic and do not change labels.

See [the bibliography](report/lit.bib) for the papers and model cards behind this project. OpenAI Codex assisted with implementation, analysis and writing.
