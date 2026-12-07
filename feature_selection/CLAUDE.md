# Feature Selection Workbook: Data Science 2

A hands-on Colab workbook for Dr. Scott Cook's master's course *Data Science 2*: "The Fewer the Merrier", feature selection in action on realistic data, built around one running example (predicting Ames, Iowa house sale prices from 80 candidate variables).

## Source of truth

- **`feature_selection_workbook.ipynb` is the master copy.** Scott edits it by hand in VS Code; Claude edits the same file. Make targeted cell edits and **preserve his hand edits**. Never regenerate the notebook from a script.
- On 2026-11-30 the workbook was rebuilt once, on purpose and with Scott's approval, from the used-car dataset to Ames (one-time build script, not kept). The car version is in git at commit `832464d` ("Car-data workbook: ... final car version").
- `archive/build_nb.py` is the retired generator that produced the car v1–v4. Use it for reference only.
- Before changing a cell, re-read it: Scott may have edited it since the last session.

## Audience and teaching style

- Master's students, mixed math backgrounds (calc 2 level; most are not math grad students). Keep the treatment intuition-first and low on formulas, but don't over-shorten explanations.
- **Analogies throughout.** Every new idea gets one.
- Structure: core idea and its most basic implementation first, then a progression of more advanced implementations of the same idea. Trial-and-error forward selection (taught in DS1) is the foundation to build on, not a bad habit to replace.
- Keep a hard separation between supervised (uses the target) and unsupervised (no target) methods. Anything fitted on the target (encoders, selectors) goes inside the Pipeline.
- Conventions: 🔮 predict before running, ✋ exercise (solutions in the 🔒 Instructor solutions section at the bottom, deleted before students get the file), 🧠 pause and think.

## Prior lectures students have seen (files in this folder)

- `dimensionality_reduction_2.html` §8 taught the feature-selection toolkit on breast cancer (30 numeric columns): filter (résumé analogy), wrapper (tryouts), embedded (L1 salary cap, `SelectFromModel`), and the selection-leakage demo on pure noise. This workbook is the "in action, on messy data" follow-up, so it reuses those analogies and does not repeat the noise demo.
- `Bayesian_1.ipynb` (billiards, plug-in vs averaging) and `Bayesian_2.ipynb` (baseball partial pooling, w = n/(n+κ)). Referenced in setup (Ridge = Gaussian prior), Act 2 (smearing = billiards), and Act 4 (κ = σ²/τ²).
- Clustering 1–3 and DR 1, 3 (HTML) are not referenced.

## Conventions that must stay consistent

- **Model names: exactly "RAW" and "TTR".** RAW = Ridge fit to price in dollars. TTR = the same Ridge wrapped in `TransformedTargetRegressor(func=np.log, inverse_func=np.exp)`. Don't write "log model", "TTR(log)", etc. Exercise variants are "TTR, sqrt instead of log" and so on. Code names: `pred_raw`, `pred_ttr`, `m_raw`, `m_ttr`, helper `as_ttr(est)` (defined in Act 5; Acts 3–4 work directly on `y_log` with Ridge, which is TTR's inner model). Act 5 tables say "Ridge + TTR" for the reference row.
- **Dollar signs in markdown cells must be escaped as `\$`** (Colab and Jupyter read bare `$...$` as LaTeX). The only intentional LaTeX is the Act 1 formula `$p(p+1)/2$`. A single `$` inside a matplotlib label string is fine.
- Header format (cell 1): title, subtitle, then `*Written by Claude <model> & edited by Dr. Scott Cook on <date>*`, then time and runtime note, learning objectives, pacing guide, and conventions.
- Main model in Acts 1–4 is Ridge, described as "good old fashioned (regularized) linear regression". HGB and a random forest appear only in Act 5 ("under the hood").
- Plot colors: `BLUE="#0072B2"`, `ORANGE="#D55E00"`, `GRAY="#6b6b6b"`. Quiet grid, no top or right spines.
- `TargetEncoder` always gets `target_type="continuous"`, and the target is cast to float. Don't pass `random_state` or `shuffle` to it (deprecated in sklearn 1.9).
- Selection is done on **variables** (a nominal variable = its whole one-hot block), not columns. That's why Act 3 uses a hand-written forward loop instead of `SequentialFeatureSelector`, and why Lasso's column-level answer is a teaching point.

## Data

- Ames housing (De Cock, J. Statistics Education 2011), OpenML **data_id 43926** (`ames_housing`, 2,930 sales, 80 variables + `Sale_Price`, no missing values, licence "public"). This is the R `AmesHousing::make_ames()` version: quality ratings are text (`Above_Average`), `Latitude`/`Longitude` included, `No_Garage`-style levels instead of NaN.
- The notebook drops the 5 houses with `Gr_Liv_Area > 4000` (De Cock's recommendation; 3 are partial sales). With them in, TTR's R² collapses (Exercise 2b). Split 80/20 `random_state=0`: 2,340 train, 585 test.
- Two decoys added in Act 3: `Noise` (normal) and `Agent_ID` (random, 600 possible levels, 588 present in train).
- Loading: `fetch_openml(data_id=43926)`, with a fallback that downloads the ARFF from `www.openml.org` and parses it with `scipy.io.arff`. On Scott's computer `api.openml.org` fails with a certificate hostname mismatch, so local runs always use the fallback. **Colab's `fetch_openml` path is untested.**
- Prototype scripts and the earlier dataset search (Employee Salaries, house sales, etc.) were scratch-only. Findings worth keeping: a *clearly important* high-cardinality nominal always has small κ, so with Ridge one-hot wins and grouping or target encoding lose (cars `Model` κ 0.27, salaries job title κ 0.10, Ames `Neighborhood` κ ≈ 2). High-cardinality nominals hurt mainly with tree models (salaries, 385 titles: HGB one-hot 0.160 log RMSE in 36 s vs target encoding 0.117 in 2 s; Ridge one-hot 0.132), with ID-like columns, and with interactions. Employee Salaries is the dataset for the separate nominal-variables lecture, **Leveling Up**, now being developed in the sibling folder `../nominal_features/` (its own Claude Code project and `CLAUDE.md`).

## Structure (63 cells)

0. Setup → load (with fallback) and drop the 5 big houses → Meet the data (variable-group table, 4-panel EDA incl. Garage_Cars vs Garage_Area) → Evaluation toolkit (`cross_val_predict`, R², RMSE, MAPE, mean bias)
1. Act 1: trial-and-error forward selection on 6 numeric columns, plus its cost (`Garage_Cars` arrives last and adds nothing)
2. Act 2: skewed target. RAW vs TTR (TTR wins on every metric here), forgotten-inverse demo, percent residuals, smearing (billiards callback), Box-Cox, Exercise 2 (transforms; mansions back)
3. Act 3: selection at scale, 82 variables → 939 columns. 3.1 filter (one-variable model + MI), 3.2 wrapper (`forward_select`, variable-level, 3-fold, ~50 s), 3.3 embedded (LassoCV: columns vs variables), 3.4 comparison (✓ table + test scores), 3.5 the winner's CV score is flattering (CV gap vs test gap), Exercise 3
4. Act 4: nominal side note. κ table (Neighborhood, MS_SubClass, Exterior_1st), target-encoding leakage on `Agent_ID`, Exercise 4 (TE vs one-hot, with and without the decoy)
5. Act 5: HGB five encodings + Ridge + TTR reference (Ridge wins), impurity vs permutation importance (RF), final Ridge + TTR with permutation importance, Exercise 5, decision guide
6. 🔒 Instructor solutions (Exercises 2–5)

## Testing

- Local venv: `$HOME\.venvs\feature-selection` (outside Drive, built with `uv`, Python 3.13). Run tests with `& "$HOME\.venvs\feature-selection\Scripts\python.exe" run_notebook.py`. nbstripout's git filter points at this venv's Python.
- `run_notebook.py` executes a **copy** of the notebook top to bottom and reports errors and runtime. It never overwrites the master. The last clean run (2026-11-30, Ames, 63 cells) took about 165 seconds, including both forward-selection runs (main + Exercise 3a).
- `requirements.txt` pins the analysis libraries to **Colab's runtime** (scikit-learn 1.6.1, pandas 2.2.3, numpy 2.4.6, matplotlib 3.10.0, scipy 1.16.3, from `googlecolab/backend-info` pip-freeze.txt). Re-check `sklearn.__version__` in Colab each term and re-pin if it moved. Avoid APIs newer than the pinned version.
- After an edit, run the test and spot-check that the narrative still matches the printed numbers. Several markdown cells describe specific results qualitatively (which method wins, decoy ranks, overlap of selections).

## Decisions since the rebuild (2026-12-07)

- **High-cardinality nominal variables get their own lecture, "Leveling Up"** (`../nominal_features/`). This workbook keeps Act 4 as a short preview. Three cells now point forward to it: header objective 4, the Act 4 intro, and the decision-guide row for hundreds of levels. Don't expand Act 4 here; new nominal material goes in the other lecture.
- Scott's hand edits so far: `display(ames.head())` added to the load cell (cell 3). He ran it in Colab on 2026-12-02 through cell 34 (forward selection) with no errors.

## Open items

1. **Scott's review of the Ames rebuild** (2026-11-30), in progress. The header byline date is still the build date.
2. **Verify in Colab (Run all)**: the 2026-12-02 run got through cell 34 with no errors, so the data load works in Colab (which of the two load paths ran isn't recorded). The rest (Acts 3.3–5) and the total runtime are still unverified there.
3. The "~80 min" estimate is untested.
4. The κ estimate is noisy with few rows per level and heavy-tailed residuals (Ames residual kurtosis ≈ 10): a random 600-level decoy can come out at κ ≈ 6 instead of ∞, which is why `Agent_ID` is not in the Act 4 κ table.

## Location and delivery

- The project folder is `My Drive/_M5366_202608/feature_selection/` in Scott's **personal** Google Drive (scook4242@gmail.com), synced to his personal computer with Drive for Desktop. Colab under that account opens the same file.
- Scott normally keeps work files in his Tarleton account (scook@tarleton.edu) and doesn't sign in to the personal account on his work computer. To use the notebook from the work computer, share the folder with scook@tarleton.edu as **editor**, or copy the finished version over.
- No `_v2` copies: use git for history. Keep notebook outputs out of git (`nbstripout --install`, or clear outputs before committing). A `.git` folder inside a Drive-synced folder is fine from one machine. If more than one computer edits it, sync through GitHub instead.
- `archive/` holds earlier car-data versions: v1–v3 Colab files, the v4 as uploaded, and the retired generator. `experiments/` and `get_data.py` belong to the car-data version (Act 3 grouping experiments).
