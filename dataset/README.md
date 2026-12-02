# Indic Climate Stance Dataset

A balanced Hindi-Bengali dataset for stance detection on climate change, built for the **Climate Stance Detection for Indic Languages** project (team Code Minions).

**Target claim:** *"Climate change and global warming is a serious concern."*

Each text is labelled by its stance towards this claim: **Favour**, **Against**, or **None** (neutral / unrelated / no clear stance).

## Dataset at a glance

| Property | Value |
|---|---|
| Total samples | 3,000 (1,500 Hindi-Bengali translation pairs) |
| Languages | Hindi (1,500), Bengali (1,500) |
| Classes | Against 1,000 / Favour 1,000 / None 1,000 (perfectly balanced) |
| Human-labelled | 1,000 (33.3%) |
| AI-generated synthetic | 2,000 (66.7%) |
| Scripts | Devanagari, Bengali, plus code-mixed and romanized text (Hinglish, Banglish, Romanized Hindi) |

## Repository structure

```
data/
├── full_dataset.csv   # all 3,000 samples
├── train.csv          # 2,700 samples (90%)
├── validation.csv     # 150 samples (5%)
└── test.csv           # 150 samples (5%)
README.md
```

## Train / validation / test split (90 / 5 / 5)

| Split | File | Rows | Share | Against | Favour | None | Hindi | Bengali | Source |
|---|---|---|---|---|---|---|---|---|---|
| Train | `train.csv` | 2,700 | 90% | 912 | 908 | 880 | 1,350 | 1,350 | 700 human + 2,000 synthetic |
| Validation | `validation.csv` | 150 | 5% | 42 | 50 | 58 | 75 | 75 | 100% human-labelled |
| Test | `test.csv` | 150 | 5% | 46 | 42 | 62 | 75 | 75 | 100% human-labelled |

How the split was made:

- The split is done **pair-wise**: a Hindi sentence and its Bengali translation always go to the same split, so there is no cross-lingual leakage.
- **Validation and test contain only human-labelled samples**, so reported scores reflect performance on real, human-annotated text rather than synthetic data.
- All synthetic samples are in the training set only.
- The full dataset is balanced 1,000/1,000/1,000, but the small validation and test sets are not exactly balanced, so report **macro-F1** alongside accuracy.

## Columns

| Column | Description |
|---|---|
| `text` | The comment / sentence (Hindi or Bengali) |
| `label` | Stance: `Favour`, `Against` or `None` |
| `label_id` | Numeric label: `0` = Against, `1` = Favour, `2` = None |
| `language` | `Hindi` or `Bengali` |
| `script_type` | Script of the text (Devanagari, Bengali, or code-mixed / romanized variants) |
| `original_id` | Unique sample ID (human annotator prefix such as `Moksh_001`, or `SYN_xxxx` for synthetic). Hindi and Bengali versions of the same sentence share the same ID |
| `source` | `Human-labelled` or `AI-generated synthetic` |
| `semantic_group_id` | Group ID (`SEM_GRP_xxxx`) linking semantically related samples; groups never cross splits |
| `review_status` | `Verified`, or `Flagged_Borderline_Review` (20 rows in the full dataset flagged as borderline) |

## Quality checks

- Stance corrections: 102 rows (51 pairs) relabelled to `None` after review.
- Duplicate synthetic pairs replaced with distinct examples; class balance restored to exactly 500/500/500 per language.
- Leakage checks across train / validation / test, all with **zero overlap**: `original_id`, `semantic_group_id`, exact and normalized text.
- Cross-language label mismatches: 0. Missing or empty values: 0.
- Limitation: dense multilingual embeddings (LaBSE / multilingual-e5) were not available when checking for near-duplicates, so similarity screening used character n-gram (3-5) TF-IDF cosine similarity plus manual inspection.

## Loading the data

**Important:** `None` is a real class label. Pandas converts the string `"None"` to NaN by default, so disable that:

```python
import pandas as pd

train = pd.read_csv("data/train.csv", encoding="utf-8-sig", keep_default_na=False)
val   = pd.read_csv("data/validation.csv", encoding="utf-8-sig", keep_default_na=False)
test  = pd.read_csv("data/test.csv", encoding="utf-8-sig", keep_default_na=False)

print(train["label"].value_counts())
```

Files are UTF-8 with BOM (`utf-8-sig`), so Hindi and Bengali text displays correctly in Excel.

## Notes

- Labels and translations were manually reviewed, but some noise may remain. Borderline cases are marked in `review_status`.
- Intended for research and educational use.
