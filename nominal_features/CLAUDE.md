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
- Use git for history (this repo). No `_v2` copies.

## Current state (Dec 7, second session: 45 cells, about 40 s to run headlessly)

All sections run end to end on Colab's pinned versions and their numbers are real. Key results (5-fold CV RMSE on log salary, training split of 7,382 rows). TargetEncoder rows wobble in the third decimal between runs (its internal shuffle is unseeded).

| Result | Numbers |
|---|---|
| Job title halves the error (Act 1) | no title 0.263 → one-hot title 0.128 → + division 0.125 |
| κ (Act 2) | title 0.11 (trust in a 1-row level 0.90), family 0.11, division 0.68, department 1.69 |
| Naive grouping loses (3.1) | top-20 titles 0.221, top-100 0.166, top-200 0.143, all 412 0.128 |
| Hierarchy wins (3.2) | title 0.1281, family only 0.1389, rare → family 0.1280, **title + family 0.1240**. At 1,000 rows: 0.1574 vs **0.1490** |
| Words win bigger (3.3) | 310 words; words only 0.1231, **title + words 0.1088**, + family 0.1089 |
| Trees need different encodings (4.1) | HGB one-hot 0.174 (20 s), ordinal 0.143, native grouped to 250 0.141, **target encoding ≈0.117**, Ridge one-hot 0.125 |
| `smooth` is κ (4.2) | auto ≈0.116, 0.1 → 0.118, 3 → 0.128, 10 → 0.140, 100 → 0.159 |
| Unseen titles (Act 5, test set) | 37 test rows (2%), 22% with a seen family. Unseen-title RMSE: title 0.486, + family 0.470, **+ words 0.229**, HGB TE 0.486; seen ≈0.09–0.10 |
| Interactions (Act 6), base title + division 0.1252 | title × division (2,444 combos, κ ≈ 2.8, 74% of combos below κ): one-hot 0.1258 (hurts), rare combos lumped 0.1248. Title × years band (κ ≈ 0.6, none below κ): 0.1179 / 0.1174 |
| Exercise answers | Ex 3 word pairs 0.1085; Ex 4 Ridge + TE 0.146 (worse); Ex 6 dept × years band κ ≈ 2.9, 21% below κ, 0.1181 |

Structure: 0 setup and data · Act 1 baseline · Act 2 κ (✋ Ex 2) · Act 3 grouping: 3.1 naive, 3.2 hierarchy (`RareToFamily` transformer inside the pipeline), 3.3 bag of words (`CountVectorizer(binary=True)`) (✋ Ex 3) · Act 4 trees: 4.1 five encodings, 4.2 `smooth` = κ (✋ Ex 4) · Act 5 unseen levels, first use of the test set (✋ Ex 5) · Act 6 interactions (✋ Ex 6) · decision guide · 🔒 solutions (Ex 2–6).

"Title family" means the title with its grade suffix stripped (`I`–`VI`, digits, `Senior`, `Trainee`, `Sr`, `Jr`, applied twice): 412 titles → 316 families. Smart grouping means **adding coarser levels next to the child level** (family, words), not replacing it. Naive grouping wins only for a noisy interaction whose levels are mostly smaller than κ.

Teaching notes from the results: the word coefficient for *judge* is negative because the only title with it is `Secretary to Appellate Judge`, and *of* is positive (Director Office of ...): used in 3.3 as a 🧠 point. skrub encoders are a pointer only (no install).

## Next steps (Scott to prioritize)

1. Review the full draft: title, arc, the new sections (3.3 words, 4.2 smooth, Act 5 unseen, Act 6 interactions), exercises, and the decision guide.
2. The salary target is right-skewed (0.89) and log over-corrects (−0.58). The notebook says so and uses log anyway. Decide whether to show `TransformedTargetRegressor` or Box-Cox here, or leave it to the previous lecture.
3. `gender` is deliberately left out of the features, with a one-line note. Decide whether to make fairness a teaching point or keep it out.
4. Verify in Colab (Run all) and confirm the time estimate (~80 min is a guess).
5. Data license: confirm before distributing to students (see Data).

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

- CI runs this notebook on every push (`.github/workflows/run-notebooks.yml`).
- `run_notebook.py` executes a **copy** of the notebook top to bottom and reports errors and runtime. It never overwrites the master.
- `requirements.txt` pins the analysis libraries to Colab's runtime, the same pins as `../feature_selection/requirements.txt`. The local venv `$HOME\.venvs\feature-selection` already has them, so reuse it: `& "$HOME\.venvs\feature-selection\Scripts\python.exe" run_notebook.py`.
- After an edit, run the test and spot-check that the narrative still matches the printed numbers. Several markdown cells describe specific results.
- `experiments/` holds the two probe scripts behind the Act 3 and Act 4 numbers. Run them as `python experiments/es_probe.py path/to/employee_salaries.csv`.

## Location

GitHub repo `drscook/M5366-data-science-2`, folder `nominal_features/` (moved from the personal Google Drive on 2026-12-07). See the repo-level `CLAUDE.md` and `README.md` for the delivery workflow.
