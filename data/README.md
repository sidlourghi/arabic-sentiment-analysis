# Data

## Dataset

[HARD: Hotel Arabic-Reviews Dataset](https://github.com/elnagara/HARD-Arabic-Dataset), hotel reviews in Arabic collected from Booking.com.

- Repo: `https://github.com/elnagara/HARD-Arabic-Dataset`
- Commit used: `503eb3fd657a33cac361caf49625c1338d2660ee`
- File used: `data/balanced-reviews.zip` → `balanced-reviews.txt` (UTF-16, tab-separated, columns: `no, Hotel name, rating, user type, room type, nights, review`)
- The top-level repo README describes a `.tsv`/`.csv` pair and a `sentiment` column that don't match the actual file; see `DECISIONS.md` for what I found instead.
- Rows in the raw file: 105,698. Ratings are already restricted to {1, 2, 4, 5} (no neutral rows to drop).

## License

No `LICENSE` file is present in the dataset repository. Used here for the stated research purpose, with citation.

## Citation

Elnagar A., Khalifa Y.S., Einea A. (2018) Hotel Arabic-Reviews Dataset Construction for Sentiment Analysis Applications. In: Shaalan K., Hassanien A., Tolba F. (eds) Intelligent Natural Language Processing: Trends and Applications. Studies in Computational Intelligence, vol 740, pp: 35-52. Springer International Publishing. doi: 10.1007/978-3-319-67056-0_3

## Processing (see `src/data.py`)

1. Labels: positive = rating 4-5, negative = rating 1-2, rating 3 dropped (none present here).
2. Dropped empty reviews (0) and exact-duplicate review texts (1,670) after stripping whitespace.
3. Balance before sampling: 52,178 negative / 51,850 positive.
4. Balanced subsample: 20,000 per class (seed 42) → 40,000 reviews.
5. Stratified 80/20 train/test split (seed 42) → 32,000 train / 8,000 test. No review text appears in both splits (checked).

`data/raw/` and `data/processed/` are git-ignored; regenerate with `python src/data.py` after cloning the dataset (see main README).

## Dialect dataset (`src/dialect_data.py`, `src/dialect_augment.py`)

[MAC: Moroccan Arabic Corpus](https://github.com/LeMGarouani/MAC), manually labelled tweets, used here for its dialectal (Darija) subset to test whether real dialect training data actually helps — not just a probe (section "What I'd do next" in the main README).

- Repo: `https://github.com/LeMGarouani/MAC`
- Commit used: `9fa9d89dcb0d485f12c81cd09a6681b8dae2b828`
- File used: `MAC corpus.csv`, columns `tweets, type, class`. `class` has `standard` (12,611), `dialectal` (5,464) and a 12-row `diatectal` typo variant, both treated as dialectal here.
- No `LICENSE` file in the repo. Used here for the stated research purpose, with citation (same situation as HARD above).
- This is **Moroccan** Darija, not Algerian — no Algerian review-domain sentiment dataset was publicly available on GitHub without an account. Moroccan and Algerian Darija share a lot of Maghrebi vocabulary (بزاف، مليح، واعر) but not all of it, and MAC is tweets, not reviews — a domain shift on top of the dialect shift. See the README's "Dialect augmentation" section for how much that mismatch mattered in practice.

Processing (`src/dialect_data.py`):
1. Keep `class` in {dialectal, diatectal}, `type` in {positive, negative} (drop neutral/mixed — not this project's label scheme).
2. Drop empty and duplicate tweet texts: 2,630 rows left (1,950 positive / 680 negative).
3. Hold out 100 rows per class (seed 42), never used for training — a real dialect eval set, not a 40-sentence probe: 200 rows.
4. Balance the remaining pool to the smaller class (680 - 100 = 580 negative) → 1,160 rows used as extra training data.

## Dialect dataset 2 (`src/dialect_data.py`, `src/dialect_augment.py`)

[DarjaSense](https://github.com/akakzaishak/algerian-darja-sentiment-analysis), a corpus of real Algerian Darija comments from Facebook/YouTube/Twitter during the 2019 Hirak protest period — added because MAC above is Moroccan, not Algerian, and the Darija probe specifically targets Algerian.

- Repo: `https://github.com/akakzaishak/algerian-darja-sentiment-analysis`
- Commit used: `a547e323743aac71d9aee55bc1bd6bf9a32c5d13`
- File used: `data/raw/Sentiment_dataset_of_Algerian_dialect (11760).xlsx`, a single column literally named `label,text` (the original CSV was pasted into Excel without setting the delimiter) — `label` is `0`/`1` (negative/positive), `text` is everything after the first comma. Read with a small stdlib XML parser (`_read_xlsx_single_column` in `src/dialect_data.py`) instead of adding `openpyxl` to `requirements.txt`, since this is a one-time load, not a different format at every pipeline run.
- No `LICENSE` file in the repo. Used here for the stated research purpose, with citation (same situation as HARD and MAC above). No citable paper found for this dataset beyond its own README.
- **This is political commentary, not reviews.** The Hirak-era comments are full of protest and corruption vocabulary (سراق، فساد، النظام، يسقط), which doesn't overlap much with hotel-review vocabulary — see the README's "Dialect augmentation" section for how that shows up in practice (big gains on held-out dialect text, no gain on the review-style probe).
- Processing: 11,760 raw rows → drop rows whose label isn't `0`/`1`, drop empty/duplicate text → drop rows that are mostly French/Arabizi in Latin script rather than Arabic script (the raw export mixes both; a word-TF-IDF model trained on Arabic script gets nothing from "degage tebboun degage") → 3,838 rows left (2,423 negative / 1,415 positive). Hold out 100 rows/class (seed 42, never trained on) → 200 rows. Balance the rest to the smaller class → 2,630 rows used as extra training data.
