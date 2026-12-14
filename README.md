# Arabic Sentiment — No LLM Needed

A sentiment classifier for Arabic hotel reviews, built with TF-IDF and scikit-learn. The question I set out to answer: how much does Arabic-specific text processing actually help a simple linear classifier, and what does it still get wrong?

On 8,000 held-out hotel reviews, the best pipeline (normalisation + word/character n-gram TF-IDF + logistic regression) reaches **0.9449 macro-F1**, against **0.9319** for a raw-text word-unigram baseline. The gain is real but modest — about 1.3 points — and most of it comes from the feature choice (combining word and character n-grams), not from the Arabic normalisation steps themselves.

## Results

Test set, touched once (8,000 reviews, 4,000 per class):

| Setup | macro-F1 | Accuracy |
|---|---|---|
| Raw text, word unigrams (baseline, E1) | 0.9319 | 0.9319 |
| Normalised text, word 1-2gram + char 2-5gram TF-IDF, logistic regression (final) | **0.9449** | **0.9449** |

Darija probe (40 hand-written sentences, see below): **65.0%** accuracy (26/40) — a clear drop from the in-domain test score.

## Does Arabic normalisation help?

5-fold cross-validation on the training set only (32,000 reviews), same folds for every experiment:

| Experiment | Processing | Features | macro-F1 (mean ± std) |
|---|---|---|---|
| E1 | none (raw) | word unigrams | 0.9251 ± 0.0023 |
| E2 | normalised | word unigrams | 0.9273 ± 0.0022 |
| E3 | normalised + stopwords removed | word unigrams | 0.9267 ± 0.0022 |

Normalisation helps, but only a little: +0.0022 macro-F1 for E2 over E1, about one standard deviation — a real but modest gain. Removing stopwords on top of normalisation (E3) is slightly *worse* than keeping them (E2): some common words apparently carry useful signal here.

**Ablation** (removing one normalisation step at a time from the best setup, full = 0.9391):

| Step removed | macro-F1 |
|---|---|
| `remove_noise` (strips URLs/digits/Latin punctuation **and emoji**) | **0.9415** (+0.0024) |
| `normalize_alef` (أ إ آ → ا) | 0.9378 (-0.0013) |
| `normalize_ta_marbuta` (ة → ه) | 0.9378 (-0.0013) |
| `reduce_repeats` (letter×3+ → ×2) | 0.9391 (±0.0000) |
| `normalize_ya` (ى → ي) | 0.9390 (-0.0001) |
| `remove_tatweel` (ـ) | 0.9391 (±0.0000) |
| `remove_diacritics` (tashkeel) | 0.9391 (±0.0000) |

The honest surprise: removing `remove_noise` *improves* the score. That step strips emoji along with URLs/digits/punctuation, and the EDA (notebook 01) found emoji in 0.66% of reviews — rare, but apparently carrying real sentiment signal that TF-IDF can use when it isn't stripped out. Diacritics, tatweel, and repeated-letter reduction barely move the score either way: they're either rare in this dataset or don't carry classification signal even when present. `normalize_alef` and `normalize_ta_marbuta` are the two clearest (if small) real contributors among the normalisation steps.

## Words vs character n-grams, and why morphology matters

| Features | macro-F1 (mean ± std) |
|---|---|
| word unigrams (E2) | 0.9273 ± 0.0022 |
| word 1-2gram (E4) | 0.9339 ± 0.0022 |
| char 2-5gram, `char_wb` (E5) | 0.9340 ± 0.0027 |
| word 1-2gram + char 2-5gram, union (E6) | **0.9391 ± 0.0026** |

Character n-grams alone roughly match word bigrams alone — not a big win by themselves. But combining them (E6) clearly beats either alone by about 0.005, which suggests they capture complementary signal: Arabic words inflect heavily (root + pattern + affixes), so two surface forms of the same root can look unrelated to a word tokenizer but share overlapping character n-grams. Word n-grams still contribute whole-word and short-phrase cues that character slices blur together.

**Model comparison** (on the best features from E1-E6):

| Model | macro-F1 (mean ± std) |
|---|---|
| MultinomialNB | 0.9119 ± 0.0017 |
| **LogisticRegression** | **0.9391 ± 0.0026** |
| LinearSVC | 0.9320 ± 0.0029 |

Logistic regression wins clearly (+0.007 over LinearSVC, well above the ~0.003 fold noise). Naive Bayes trails both by a real margin — its independence assumption costs it more when word and character n-gram features overlap this much. Tuning `C` ({0.1, 0.3, 1, 3, 10}) over logistic regression found the scikit-learn default `C=1` already near-optimal (0.9391, vs 0.9385 for `C=3`); tuning didn't move the result.

## What the model learned

![top features](results/figures/top_features.png)

Reading the top coefficients (reshaped for correct Arabic display — matplotlib doesn't do bidi on its own): the strongest positive features are words like جيد / رائع (good / excellent), and the strongest negative features include ضعيف (weak/poor) and مخيب للامال (disappointing) — exactly what you'd expect from a sentiment classifier, which is itself a useful sanity check.

## What it gets wrong

I read all 60 of the model's highest-confidence test-set mistakes (30 false positives, 30 false negatives) by hand and categorised each one (`results/error_analysis.csv`, `notebooks/03_errors.ipynb`):

| Category | Count |
|---|---|
| Label noise (rating contradicts the text) | 30 |
| Mixed review (real praise + real complaint) | 24 |
| Other (garbled/truncated text) | 2 |
| Very short | 2 |
| Sarcasm | 1 |
| Dialect | 1 |
| Negation | 0 |

**Label noise is the single biggest category**, by a wide margin. Example: a review rated 2 stars reading *"المكان ممتاز وهادئ"* ("the place is excellent and quiet") — the model (correctly, from the text) predicts positive; the label says otherwise. No text classifier can fix this in principle: the rating and the text just disagree, which is a property of the label, not of the model.

**Mixed reviews** are the second-biggest group — real praise and a real complaint in the same text, sometimes joined by "لكن" (but) in the very same sentence: *"موقع ممتاز لكن الراحه ضعيف جداً"* ("excellent location **but** comfort very weak"). Bag-of-words sums signal across the whole document, so a long positive section can outvote one serious complaint regardless of which one the star rating was actually based on — a model that read sentence structure could do better here; one that just counts words cannot.

The one dialect case used Gulf slang (يهبل, roughly "amazing" in casual Gulf speech) the model — trained on formal/mixed-register text — didn't recognise. The one sarcasm case paired a complaint about hidden fees with a cheerful emoji.

## The Darija probe: a hint, not a benchmark

`data/darija_probe.csv` is 40 short review-style sentences I wrote myself in Algerian Darija (Arabic script, with French loanwords written the way Algerians actually write them — "sejour", "service", "parking"). **This is not a benchmark** — it's small, written for this project, and the sentences may not perfectly represent how Algerians actually write. The v1 model above (no dialect training) scores 65% (26/40) accuracy on it — a hint that dialect is a real weak spot, not a measured capability.

## Dialect augmentation: does real dialect training data actually help?

The limitation above ("no dialect training data") is addressed, not just restated, in two rounds. Round 1 used [MAC](https://github.com/LeMGarouani/MAC), a public Moroccan Darija tweet corpus — the closest thing available on GitHub without an account at the time. Round 2 added [DarjaSense](https://github.com/akakzaishak/algerian-darja-sentiment-analysis)'s dataset, which actually is Algerian: ~11,760 Facebook/YouTube/Twitter comments from the 2019 Hirak protest period (`data/README.md` has citations and license notes for both). `src/dialect_augment.py` compares three models — all via cross-validation on HARD training folds plus held-out splits of each dialect source, **the real HARD test set is not touched again**:

| Check | v1 (HARD only) | v2 (+ MAC) | v3 (+ MAC + DarjaSense) |
|---|---|---|---|
| CV on HARD training folds (pure-HARD validation folds) | 0.9391 ± 0.0026 | 0.9383 (-0.0008) | 0.9390 (-0.0001) |
| macro-F1 on 200 held-out MAC tweets (never trained on) | 0.6199 | 0.7694 | **0.8050** |
| macro-F1 on 200 held-out DarjaSense comments (never trained on) | 0.4987 | 0.6829 | **0.8300** |
| Accuracy on the 40-sentence Algerian darija probe | 65.0% | 77.5% | 77.5% |

All three stay within normal fold-to-fold noise on HARD itself. DarjaSense's own held-out comments are where v3 earns its keep — macro-F1 jumps from 0.50 (v1, no dialect data at all) to 0.68 (v2, Moroccan tweets alone carry some Maghrebi vocabulary over) to 0.83 (v3, trained on the real thing). It also lifts the *Moroccan* held-out score further (0.77 → 0.81) — some of what DarjaSense teaches generalizes across Maghrebi dialects, not just within Algerian.

The probe accuracy is the one number that **didn't** move between v2 and v3 — same 31/40, though not the same 9 sentences wrong both times (`results/darija_probe_predictions_dialect.csv` vs `..._v2.csv`). DarjaSense is political protest commentary, not reviews, so its vocabulary (سراق، فساد، نظام) barely overlaps with the probe's hotel-review register (سيرفيس، بيسين، ريسبسيون). The lesson: dialect data helps with dialect *morphology and grammar* even across topic (both held-out tweet/comment evals improve), but doesn't substitute for in-domain review vocabulary — that gap needs an actual Algerian review dataset, which still doesn't exist publicly.

`src/dialect_augment.py` adopts v3 only if it doesn't regress on CV or on the MAC eval, and actually beats v2 on the DarjaSense eval — all three held here, so `app/streamlit_app.py` loads `models/final_model_dialect_v2.joblib`. The decision and every number above are saved to `results/dialect_augment_results.json`. The "Results" section and `results/test_metrics.json` describe v1 and are untouched — a separate, already-finished, test-set-touched-once evaluation.

## App

`app/streamlit_app.py` — type a review (or click one of 3 example buttons), get the predicted label (Bad / Neutral / Good), confidence, the processed text, and a bar chart of the words pushing toward each class (coefficient × TF-IDF value). "Neutral" isn't a trained class — the model is binary — it's a confidence-band heuristic (`src/neutral_band.py`, derived from out-of-fold CV on train only) shown when the model's own confidence sits near a coin flip; see `results/neutral_band.json`. Bilingual UI (Arabic/English, RTL-aware, `app/i18n.py`), light Apple-inspired theme (`.streamlit/config.toml`).

A second section lets you upload a `.txt` file (one Arabic comment per line) and download a CSV with every comment's predicted label and confidence, plus a quick summary (counts, % positive/negative, a bar chart).

Both sections have a human-in-the-loop correction widget: if you disagree with a prediction, report the correct label. Corrections go to a local SQLite file (`data/feedback.db`, gitignored, no server) and show up on the password-gated Admin page (`app/admin.py`) to approve or reject; approved, non-"Neutral" corrections can be exported as a CSV in `train.csv`'s schema for a future retraining round (nothing here retrains automatically — this just collects and exports). Set the admin password via `.streamlit/secrets.toml` (copy `.streamlit/secrets.toml.example`) or the `ARABIC_APP_ADMIN_PASSWORD` env var; it defaults to `changeme123` if neither is set.

Local only (`streamlit run app/streamlit_app.py`). No browser automation tool was available while building this, so there's no `results/figures/app.png` screenshot here — tested headlessly instead with Streamlit's `AppTest` API (see `DECISIONS.md`); run it yourself to see it live.

## Limitations

- Trained on one domain (hotel reviews from Booking.com); unverified on other domains (e.g. product or restaurant reviews).
- Bag-of-words ignores word order, so it can't resolve mixed reviews or sentence-level negation/contrast ("but") the way a sequence model could.
- Star ratings are a noisy sentiment label — about half of the model's errors trace back to rating/text disagreement, not model weakness.
- Dialect training data (see "Dialect augmentation") is real Algerian Darija now (DarjaSense), but political social-media comments, not reviews — a real but imperfect fix, and it didn't move the review-style probe's accuracy. The darija probe is still small and author-written, not a validated benchmark.
- The word+char TF-IDF vocabulary is capped at 30,000 features per sub-vectorizer for CPU-only training speed; an uncapped vocabulary wasn't tested.

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

git clone --depth 1 https://github.com/elnagara/HARD-Arabic-Dataset data/raw/hard
python src/data.py                 # builds data/processed/{train,test}.csv

python -m pytest tests/ -q         # unit tests for src/arabic.py

python -m src.run_all --quick      # smoke test, ~5,000 reviews, under a minute
python -m src.run_all              # full run, all of section 4.4, a few minutes
python -m src.finalize             # fits the final model once, evaluates on test, darija probe

git clone --depth 1 https://github.com/LeMGarouani/MAC data/raw/mac   # optional: dialect augmentation
git clone --depth 1 https://github.com/akakzaishak/algerian-darja-sentiment-analysis data/raw/darjasense
python -m src.dialect_augment      # adds MAC + DarjaSense dialect data, compares v1/v2/v3, may switch the app's model

streamlit run app/streamlit_app.py
```

Notebooks (`notebooks/01_eda.ipynb`, `02_results.ipynb`, `03_errors.ipynb`) run top to bottom against whatever's in `data/processed/` and `results/`. They need `jupyter`/`nbconvert` to execute, which isn't in `requirements.txt` since nothing else needs it (`pip install jupyter nbconvert` to run them).

## What I'd do next

- An Algerian **review-domain** dialect dataset — DarjaSense closed the Algerian-vs-Moroccan gap but is political social media, not reviews, which is likely why the probe accuracy didn't move with it.
- Compare against a pretrained Arabic model (AraBERT, or DziriBERT for dialect) to see how much of the remaining gap a pretrained model closes — and at what compute cost, since the whole point here was a CPU-only baseline.
- Test on a second domain (e.g. product reviews) to see how much of this result is hotel-review-specific.

## References

- Elnagar A., Khalifa Y.S., Einea A. (2018) Hotel Arabic-Reviews Dataset Construction for Sentiment Analysis Applications. In: Shaalan K., Hassanien A., Tolba F. (eds) Intelligent Natural Language Processing: Trends and Applications. Studies in Computational Intelligence, vol 740, pp: 35-52. Springer International Publishing. doi: 10.1007/978-3-319-67056-0_3
- Garouani M., Kharroubi J. (2022) MAC: An Open and Free Moroccan Arabic Corpus for Sentiment Analysis. In: Innovations in Smart Cities Applications Volume 5. SCA 2021. Lecture Notes in Networks and Systems, vol 393. Springer, Cham. doi: 10.1007/978-3-030-94191-8_68
- Pedregosa et al. (2011). Scikit-learn: Machine Learning in Python. JMLR 12, pp. 2825-2830.
