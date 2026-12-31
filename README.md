# How much do two typos cost?

**Egor Lukavenko · ODS NLP course · Autumn 2026**

[Read the paper](report/main.pdf) · [Open the notebook in Colab](https://colab.research.google.com/github/CO0LGIRL/banking77-typos/blob/main/notebooks/Banking77.ipynb) · [Full-data scores](results/v2/scores.csv) · [First study](results/metrics.csv)

## Banking Typos 385

We wrote a new test set with **385 pairs across 77 intents**. Each pair includes a clean request, a version with a typo, an intent label and the exact changed span. Codex wrote the fictional requests and their annotations. We [froze the data and evaluation plan](https://github.com/CO0LGIRL/banking77-typos/commit/fb2e9b17a04a6f6023ff5a4231915c1415bb699c) before inference. No new examples entered training or model selection.

The hybrid with dictionary repair had the highest accuracy of the 16 configurations on the typed requests. The same 385 requests went to every system.

| Model | Typed accuracy | With repair | Correct with repair | Macro F1 with repair |
|---|---:|---:|---:|---:|
| Hybrid | 70.65% | **81.82%** | **315** | **81.30%** |
| Four encoders | 67.79% | 79.48% | 306 | 78.61% |
| SPACE-3 | 67.01% | 78.44% | 302 | 77.79% |
| MPNet | 63.64% | 74.81% | 288 | 73.39% |
| BGE | 58.44% | 72.21% | 278 | 71.51% |
| E5 | 55.32% | 71.69% | 276 | 70.79% |
| MiniLM | 51.43% | 67.79% | 261 | 67.22% |
| Word + character SVM | 51.17% | 64.68% | 249 | 62.84% |

With repair enabled, the hybrid beat SPACE-3 by 3.38 percentage points (95% interval 1.04 to 5.97, Holm-adjusted p = 0.021). The gap to the four-encoder ensemble was 2.34 points (−0.78 to 5.45, adjusted p = 0.188). Five examples per intent leave the top two systems hard to separate. The ranking applies to these tests alone. Real customers may use different wording and make different errors.

[Dataset and protocol](dataset/) · [All scores](results/v3/scores.csv) · [Paired comparisons](results/v3/paired.csv) · [Predictions](results/v3/predictions.csv) · [Paper, section 7](report/main.pdf#page=7)

### Blind review

Run `python src/review_385.py` from the repository root and open the HTML file it prints. The offline form shows the typed text and the full intent list. It hides the original annotation and all model predictions. Export decisions as CSV before closing the form. Review results stay separate from the published evaluation.

## Full-data benchmark

The hybrid correctly classified **2,935 of 3,080 original requests (95.29%)**. With the training dictionary enabled it got 2,936 right (95.32%). We reproduced [SPACE-3, Table 3](https://arxiv.org/pdf/2209.06664#page=9) at 2,924 correct (94.94%) using the [public checkpoint](https://www.modelscope.cn/models/damo/nlp_space_dialog-intent-prediction).

![Original and corrupted accuracy with and without repair](report/comparison.png)

The standalone ensemble combines MiniLM, BGE, E5 and MPNet. A 30-configuration search over three stratified validation splits selected 80% logistic scores and 20% nearest-neighbor votes. On the original test it scored **94.77%**. The hybrid combines this ensemble and SPACE-3 in a fixed 2:1 score ratio. SPACE-3 has seen the full training set, so it never participates in the validation search.

- **Original requests.** Without repair, the hybrid corrected 28 SPACE-3 errors and made 17 new ones. The improvement is 0.36 percentage points (paired 95% bootstrap interval −0.06 to +0.78, exact two-sided McNemar p = 0.135). This is a higher observed score. It does not establish a reliable lead over the literature.
- **Two edits.** Without repair the hybrid averaged 84.38% accuracy. With repair it averaged 94.48% accuracy and 94.47% macro F1 across three draws. SPACE-3 averaged 81.50% without repair and 94.04% with it. The paired hybrid gain over repaired SPACE-3 was 0.44 points (95% interval +0.03 to +0.85).
- **Training overlap.** The full protocol uses all 10,003 original rows. Removing train/test text matches and duplicate training texts leaves 9,992 rows. The standalone model scored 2,919 correct on the original test in both runs. With SPACE-3 fixed, retraining the other components on three smaller training subsets gave 95.23%, 95.36% and 95.23% on the same original test set. This control does not retrain SPACE-3.

[Scores](results/v2/scores.csv) · [Paired comparisons](results/v2/paired.csv) · [Predictions](results/v2/predictions.csv) · [Validation grid](results/v2/search.csv) · [Training sensitivity](results/v2/stability.csv)

### Reproduce the full-data study

Use Python 3.9–3.12 with curl, run from the project root and allow several GB for model files and intermediate arrays. The reference run used PyTorch 2.6.0 on Apple Silicon. The notebook has a verification path that requires no weights. CPU inference is supported but slower.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/check_benchmark.py  # saved predictions only
python src/check_385.py        # verifies the new data and both results tables

# Optional full recomputation
python -m pip install -r requirements-neural.txt
python src/download.py
python -m pytest -q
python src/weights.py
python src/fetch_space.py
python src/embed.py
python src/score_385.py
python src/check_385.py --write  # recompute after local inference
python src/selection.py
python src/space.py
python src/unrepaired.py
python src/stability.py
python src/benchmark.py
python src/check_benchmark.py
python src/plot_comparison.py
tectonic report/main.tex
```

The independent PyTorch inference code follows the single-turn format in [ModelScope 1.25.0](https://pypi.org/project/modelscope/1.25.0/). It loads the checkpoint with `weights_only=True` after verifying its published digest. The repository excludes weights and the original BANKING77 text. Class IDs use the PolyAI categories file. In the predictions, `clean` is the original test. The next four cases are the original input and three corrupted draws with repair enabled, except for systems ending in `_raw`, which always skip repair. The filtered variant changes the training rows for the classifiers only. The spelling dictionary in the second study is fixed across all systems. Paper prose reflects the reference run. Hardware differences can affect reruns.

## First study with a smaller training split

The remaining sections describe the original study using 8,992 training rows and a 1,000-row holdout. Its results are preserved separately. The first experiment informed the follow-up, so the benchmark is no longer an unseen test of the research process.

The task is to route an English banking request to one of 77 intents. Two simulated typing errors cost the word SVM 17.60 percentage points of accuracy. The best system in the first study combines a linear classifier with a frozen MiniLM encoder. Both read text repaired using the training vocabulary. Its accuracy drops by 0.83 points.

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

### What makes the difference?

The lexicon reverses likely errors before classification. It uses no test labels and never sees which edits were applied. We tune the fusion weight on a separate validation split. At the selected weight, standardized MiniLM logits contribute 80% and standardized sparse margins contribute 20%.

Under the five modeled errors, repair adds 12.00 points to fusion accuracy at two edits (paired 95% bootstrap interval 11.11 to 12.94). It costs 0.10 points on the original test. We explored the repair step after seeing early baseline results. The comparisons are exploratory.

The dictionary is specialized. When two random extra letters differ from their neighbors, the augmented sparse model scores 86.49% before repair and 86.43% after it. This [shift test](results/shift.csv) covers the sparse models only. The results do not establish robustness to natural misspellings or a new benchmark record.

### Verify the first study

Use Python 3.9–3.12 and curl. The reference run used Python 3.9.6 on Apple Silicon, CPU for MiniLM and Metal for DistilBERT. Set up an isolated environment from the repository root.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/verify.py
```

This checks per-row predictions against the aggregate scores without downloading models. In [predictions.csv](results/predictions.csv), index is the zero-based row in the official test CSV and class IDs follow categories.json. Each case uses the same ordering. The two-edit cases are two0, two1 and two2. The case called insert duplicates an existing letter.

### Reproduce the first study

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

[PolyAI BANKING77](https://github.com/PolyAI-LDN/task-specific-datasets/tree/master/banking_data) comes from [Casanueva et al. (2020)](https://aclanthology.org/2020.nlp4convai-1.5/). We remove normalized training duplicates and training matches to test requests, then hold out 1,000 training rows for validation. This leaves 8,992 training examples. The official test set remains intact. The new synthetic data are bundled separately. The downloader checks SHA-256 digests and pins both model revisions.

Each corruption changes a word by swapping letters, deleting one, doubling one, pressing a horizontal QWERTY neighbor or inserting a space. The second edit uses another word. Separate streams control the splits and draws. [Audit notes](results/audit.csv) capture a model-assisted check of 40 rows sampled from two1 with Python random seed 77. Two damaged phrases looked ambiguous. These flags are diagnostic and do not change labels.

See [the bibliography](report/lit.bib) for the papers and model cards behind this project. OpenAI Codex assisted with implementation, analysis and writing.

