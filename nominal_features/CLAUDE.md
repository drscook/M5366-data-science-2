# Leveling Up: nominal variables with hundreds of levels (Data Science 2)

A hands-on Colab workbook for Dr. Scott Cook's master's course *Data Science 2*. It follows the feature-selection lecture, *The Fewer the Merrier* (sibling folder `../feature_selection/`), and goes deep on one topic that lecture only previews: **nominal variables with hundreds of levels**.

## Goals for this lecture

1. Measure how much a nominal variable's levels truly differ (signal τ) versus how noisy they are (σ), and use **κ = σ²/τ²** to predict whether rare levels need help. This ties back to the Bayesian lectures (baseball partial pooling, w = n/(n+κ)) and to Act 4 of the feature-selection workbook.
2. Show that naive grouping ("lump rare levels into *other*") costs accuracy, and demonstrate a **smart grouping that actually helps**. Scott explicitly wanted smart ways to group levels, but only with evidence that grouping makes sense. That evidence is now in the notebook (Act 3.2).
3. Show that **the downstream model decides the encoding**: one-hot + Ridge for linear models, target encoding or native categoricals for trees.

## How we got here (history across sessions)

1. **Nov 9, 2026 (claude.ai chat, Sonnet then Opus):** the feature-selection workbook was first built on a 500K-row used-car dataset, with high-cardinality `Model` (525 levels) as Act 3. Act 3 had no clear conclusion, so Scott asked whether grouping would ever help. Experiments showed it doesn't, even at 1,000 training rows (3 rows per level). The reason is signal-to-noise, not sample size: car `Model` had τ ≈ 0.38 and σ ≈ 0.19, so κ ≈ 0.27 and a one-row level earns 79% trust. Grouping only helps when levels are noisy (large κ), for example a `Model×State` interaction. Backing off rare models to their make beat "other", but it never beat keeping all levels.
2. **Nov 30 (local Claude Code in VS Code):** the feature-selection workbook was rebuilt on **Ames housing** (OpenML 43926). High-cardinality material shrank to a short Act 4 side note: κ table, target-encoding leakage on a random `Agent_ID` decoy, and the observation that one-hot + Ridge works because κ is small. A dataset search found that a *clearly important* high-cardinality nominal always has small κ (cars 0.27, salary job title ≈ 0.1, Ames `Neighborhood` ≈ 2). High cardinality hurts mainly with **trees**, **ID-like columns**, and **interactions**. **Employee Salaries** was named the candidate dataset for a separate lecture.
3. **Dec 7 (claude.ai chat, Opus):** Scott decided to give nominal variables their own lecture, developed as its own Claude Code project. In that session:
   - The feature-selection workbook gained three forward pointers to "Leveling Up": header objective 4, the Act 4 intro, and the decision-guide row. Its `CLAUDE.md` records the split. Don't expand nominal material there.
   - This starter notebook was built and tested. The title-family hierarchy result is new from this session.

## Source of truth

- **`nominal_features_workbook.ipynb` is the master copy.** Scott edits it by hand in VS Code and Colab, and Claude edits the same file. Make targeted cell edits and **preserve his hand edits**. Never regenerate it from a script: the one-time builder that made the starting point was deliberately not kept.
- Before changing a cell, re-read it, because Scott may have edited it since.
- Use git for history (`git init` in this folder, then `nbstripout --install`). No `_v2` copies.

## Current state (Dec 7 starting point, 26 cells, about 55 s to run)

Sections 0–4 run end to end on Colab's pinned versions (scikit-learn 1.6.1) and their numbers are real. Section 5 is a 🚧 list of planned material. Key results (5-fold CV RMSE on log salary, training split of 7,382 rows):

| Result | Numbers |
|---|---|
| Job title halves the error (Act 1) | no title 0.263 → one-hot title 0.128 → + division 0.125 |
| κ (Act 2) | title 0.11 (trust in a 1-row level 0.90), division 0.68, department 1.69 |
| Naive grouping loses (Act 3.1) | top-20 titles 0.221, top-100 0.166, top-200 0.143, all 412 0.128 |
| Hierarchy wins (Act 3.2) | title 0.1281, family only 0.1389, rare → family 0.1279, **title + family 0.1240**. At 1,000 rows: 0.1574 vs **0.1490** |
| Trees need different encodings (Act 4) | HGB one-hot 0.174 (41 s), ordinal codes 0.143, native grouped to 250 0.141, **target encoding 0.117** (1 s), Ridge one-hot reference 0.125 |

"Title family" means the title with its grade suffix stripped (`I`–`VI`, digits, `Senior`, `Trainee`, `Sr`, `Jr`, applied twice). That gives 412 titles → 316 families. Smart grouping here means **adding a parent level next to the child level** (hierarchical partial pooling), not replacing the child.

## Next steps (Scott to prioritize)

1. Review the starter notebook. Do the title, framing, and arc work?
2. Write the planned sections listed in Section 5 of the notebook:
   - title × department interaction (large κ, where pooling and grouping should help)
   - unseen levels at prediction time (about 2% of test titles)
   - similarity encoders from skrub (needs `pip install skrub` in Colab; maybe a pointer only)
   - `TargetEncoder`'s `smooth` as κ
   - exercises, 🔒 solutions, and a decision guide
3. Wrap the "rare → family" step in a transformer if it stays. It currently picks rare titles from the same rows it cross-validates on. It uses no target, so the leak is tiny, but it isn't clean.
4. The salary target is right-skewed (0.89) and log over-corrects (−0.58). The notebook says so and uses log anyway, for percentage-style errors. Decide whether to show `TransformedTargetRegressor` or Box-Cox here, or leave it to the previous lecture.
5. `gender` is deliberately left out of the features, with a one-line note. Decide whether to make fairness a teaching point or keep it out.
6. Verify in Colab (Run all) and confirm the time estimate (~75 min is a guess).

## Audience and teaching style

- Master's students with mixed math backgrounds (calc 2 level; most aren't math grad students). Keep it intuition-first and low on formulas, but don't over-shorten explanations.
- **Use analogies throughout**: every new idea gets one.
- Structure: start with the core idea and its most basic implementation, then a progression of more advanced implementations of the same idea.
- Keep a hard separation between supervised (uses the target) and unsupervised (no target) methods. Anything fitted on the target, such as `TargetEncoder`, goes inside the Pipeline.
- Conventions: 🔮 predict before running; ✋ exercise, with solutions in a 🔒 Instructor solutions section at the bottom that's deleted before students get the file; 🧠 pause and think.

## Conventions that must stay consistent (shared with the feature-selection workbook)

- **Dollar signs in markdown cells must be escaped as `\$`**, because Colab and Jupyter read bare `$...$` as LaTeX. A `$` inside a matplotlib label string is fine.
- Header format (cell 1): title, subtitle, then `*Written by Claude <model> & edited by Dr. Scott Cook on <date>*`, then the time and runtime note, learning objectives, pacing guide, and conventions.
- Main model is Ridge, described as "good old fashioned (regularized) linear regression". Gradient-boosted trees (HGB) come in Act 4.
- If a target transform is shown, the two models are named exactly **"RAW"** and **"TTR"**: TTR is Ridge wrapped in `TransformedTargetRegressor(func=np.log, inverse_func=np.exp)`. The starter works directly on `y_log` with Ridge, which is TTR's inner model.
- Plot colors are `BLUE="#0072B2"`, `ORANGE="#D55E00"`, `GRAY="#6b6b6b"`, with a quiet grid and no top or right spines.
- `TargetEncoder` always gets `target_type="continuous"` with a float target. Don't pass `random_state` or `shuffle` (they're deprecated in sklearn 1.9).
- Avoid APIs newer than the pinned scikit-learn 1.6.1.

## Data

- Employee Salaries, Montgomery County, MD, calendar year 2016: 9,228 permanent employees. This is skrub's copy of OpenML 42125 with leaking pay columns removed. It's loaded at runtime from `https://raw.githubusercontent.com/skrub-data/skrub-data-files/main/employee_salaries.zip` (a zip containing `employee_salaries/employee_salaries.csv` and `metadata.json`).
- **Don't use `fetch_openml` here.** OpenML is unreachable from Scott's computer (certificate hostname mismatch) and from the cloud sandbox, while GitHub raw works everywhere, including Colab.
- Columns used: `years_service` (2016 − `year_first_hired`), `department` (37 levels), `assignment_category` (2), `division` (694), `employee_position_title` (443; 412 in the training split). Dropped: `department_name` (duplicates department), `date_first_hired` (duplicates the year), and `gender` (see next step 5).
- Split: 80/20 with `random_state=0`. CV is `KFold(5, shuffle=True, random_state=0)`.
- License: not yet checked. The underlying data is Montgomery County open data, and skrub redistributes it. Confirm before distributing to students.

## Testing

- `run_notebook.py` executes a **copy** of the notebook top to bottom and reports errors and runtime. It never overwrites the master.
- `requirements.txt` pins the analysis libraries to Colab's runtime, the same pins as `../feature_selection/requirements.txt`. The local venv `$HOME\.venvs\feature-selection` already has them, so reuse it: `& "$HOME\.venvs\feature-selection\Scripts\python.exe" run_notebook.py`.
- After an edit, run the test and spot-check that the narrative still matches the printed numbers. Several markdown cells describe specific results.
- `experiments/` holds the two probe scripts behind the Act 3 and Act 4 numbers. Run them as `python experiments/es_probe.py path/to/employee_salaries.csv`.

## Location

`My Drive/_M5366_202608/nominal_features/` in Scott's personal Google Drive (scook4242@gmail.com), synced with Drive for Desktop. Colab under that account opens the same file. To use it from the Tarleton account (scook@tarleton.edu), share the folder as **editor** or copy the finished version over.
