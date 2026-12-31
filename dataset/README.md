# Banking Typos 385

This is a new, English-language diagnostic set for intent classification. Each row describes a fictional banking request in two forms. The writer assigned the intent, wrote the clean request and marked one span with its intended misspelling. The 77 intent names follow [BANKING77](https://github.com/PolyAI-LDN/task-specific-datasets/tree/master/banking_data). There are five pairs per intent. The unit of evaluation is one request.

## How we made the annotations

An AI assistant wrote the requests and supplied their labels and character spans for this project. The assistant consulted training examples to interpret categories. For instance, questions about obtaining the card PIN belong to `get_physical_card`, while requests to order a card belong to `order_physical_card`. The labels describe the intended scenario. Some short questions may also fit another class. No independent human annotator has checked these labels. All examples are fictional. There are no customer logs or private user messages.

We screened for overlap with both original splits before scoring, including a character n-gram similarity check that prompted eight rewrites. Neither version of any request exactly matches an original example after removing punctuation and whitespace and ignoring case. Similar vocabulary and meaning are expected. The requests were written with knowledge of the earlier BANKING77 experiments. Errors often affect informative words. This design cannot estimate how frequently people make mistakes or how well a model will handle real traffic.

## Files and fields

Run `shasum -a 256 -c dataset/sha256.txt` from the repository root. The CSV is UTF-8. Rows are shuffled with seed 31122026 and carry stable ids. Text is lowercase. `intent` retains the spelling of the source taxonomy. The offsets are zero-based Python character indices with exclusive ends.

- `clean[start:end_clean]` equals `source_span`.
- `typed[start:end_typed]` equals `typed_span`. The prefix and suffix are unchanged.
- `edit_family` describes the change. There are 106 adjacent swaps, 85 deletions, 73 substitutions, 59 repeated letters, 57 internal spaces, four other insertions and one compound shortening. A marked span can contain several changed characters.

## Evaluation plan frozen before inference

Use the methods and hyperparameters in [15a8e24](https://github.com/CO0LGIRL/banking77-typos/tree/15a8e24ecf68cf6f50247bf92598ff645f8c915c). Fit the local classifiers and repair lexicon only on the original training split. Keep all 385 pairs for evaluation. No threshold, prompt, weight or example selection on these data.

The primary system is the hybrid with training-lexicon repair. The primary metric is top-1 accuracy on all 385 typed requests. Secondary measures are macro F1 and accuracy on the clean counterparts. Score each input alone, without its counterpart, intent or marked spans. Compare the word and character SVM, MiniLM, BGE, E5, MPNet, the four-encoder system, SPACE-3 and the hybrid, each with and without the same repair step. Publish predictions for all 16 configurations.

For the primary system against each other configuration, count paired wins and losses on typed requests. Report two-sided exact McNemar tests and percentile 95% intervals for the accuracy gap from 10,000 paired bootstrap draws of 77 intents with replacement, keeping the five requests together. Report Holm-adjusted p-values across the 15 comparisons. Rankings refer only to this set and these configurations. A highest observed score alone cannot establish a significant advantage or a record on the official benchmark.
