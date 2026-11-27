# Model Card — Fake News Detector

A short, honest description of what this model is, what it does well, and where
it fails. Read this before using it for anything that matters.

## Overview

- **Task:** binary text classification, FAKE vs REAL, over news articles.
- **Model:** TF-IDF features (word 1–2 grams + character 3–5 grams) into a
  probability-calibrated linear SVM (`LinearSVC` wrapped in
  `CalibratedClassifierCV`). No neural network in the default path.
- **Version:** 0.2.0
- **License / code:** see repository. Architecture inspired by the GeeksforGeeks
  TensorFlow walkthrough; all code written fresh.

## Intended use

- **Intended:** a teaching / portfolio demonstration of a text-classification
  pipeline, calibration, explainability, and honest evaluation. Screening a
  stream of English news articles for *stylistic* similarity to known-fake
  articles, with a human in the loop.
- **Not intended:** deciding whether any individual statement is true. This is
  not a fact-checker, a moderation system, or an arbiter of truth. Do not use it
  to label people, outlets, or posts as liars, or to take automated action
  against content.

## Training data

- **Corpus:** `news.csv` — 6,335 articles (title + body), balanced FAKE/REAL,
  drawn from a 2016 US-election-era collection of outlets.
- **Split:** 80/20 stratified, seed 42. All metrics below are on the held-out
  20% unless stated otherwise.
- After cleaning (dedup, label whitelist, min length) ≈6,305 rows remain.

## Metrics

### In-domain (news.csv held-out test, 1,261 articles)

| Metric | Value |
|---|---|
| Accuracy | 0.9492 |
| F1 (FAKE) | 0.9493 |
| ROC-AUC | 0.9895 |
| 5-fold CV macro-F1 (train) | 0.9572 ± 0.0062 |

### Cross-domain (LIAR, 1,279 short political claims)

| Metric | Value |
|---|---|
| Accuracy | **0.4738** |
| Macro-F1 | 0.4592 |
| Drop vs in-domain | **−0.4754** |

Run it yourself: `uv run python scripts/crossdomain_eval.py`.

## The headline limitation

**In-domain accuracy is 95%. On a different distribution it is 47% — below
chance.** The model did not learn what makes a claim false. It learned the
*style* of the articles labelled FAKE in one 2016 corpus: their vocabulary,
punctuation, outlet tics. Move to shorter text, other years, other publishers,
or other languages and that signal evaporates.

This is the single most important fact about the model. The 95% number is real
but domain-bound; do not carry it anywhere else.

## Other limitations & risks

- **English, news-shaped text only.** Short claims, social posts, and non-news
  prose are out of distribution.
- **Publisher leakage.** Some of the in-domain accuracy is the model
  recognizing *which outlet* wrote a piece, not whether it is true.
- **Temporal drift.** Trained on 2016 topics; named entities and events from
  other periods weaken it.
- **Adversarial fragility.** A motivated author can rewrite fake content in a
  "real" style and defeat it. Character n-grams blunt trivial obfuscation
  (`F R E E`, `vacciiine`) but do not make it robust.
- **Calibration is in-domain.** `p_fake` is meaningful on news.csv-like text;
  off-distribution the probabilities are not trustworthy either.

## Ethical considerations

Automated "fake news" labels can silence legitimate speech and entrench the
biases of their training data. Because this model keys on style, it will
systematically misjudge unfamiliar writing. Any real deployment needs human
review, an appeals path, and per-domain re-validation. As shipped, it is a demo.

## Explainability

`fnd.model.explain` (and `POST /explain`) returns the word features that pushed
a given article toward FAKE or REAL, from the averaged linear weights. Useful
for spotting when the model is keying on a topic word or outlet tell rather than
anything substantive.

## Maintenance

Retrain and re-measure before any new use; never reuse the 0.9492 figure on new
data. Corpus checksum is available via `fnd.data.checksum` for reproducibility.
