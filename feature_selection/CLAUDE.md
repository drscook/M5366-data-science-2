# Feature Selection Workbook: Data Science 2

A hands-on Colab workbook for Dr. Scott Cook's master's course *Data Science 2*: "The Fewer the Merrier", a deep dive into feature selection, built around one running example (predicting used-car asking prices).

## Source of truth

- **`feature_selection_workbook.ipynb` is the master copy** (originally `feature_selection_workbook_v4.ipynb`, renamed during setup). Scott edits it by hand in VS Code; Claude edits the same file. Make targeted cell edits and **preserve his hand edits**. Never regenerate the notebook from a script.
- `archive/build_nb.py` is the retired generator that produced v1–v4. Use it for reference only. Running it overwrites hand edits.
- Before changing a cell, re-read it: Scott may have edited it since the last session.

## Audience and teaching style

- Master's students, mixed math backgrounds (calc 2 level; most are not math grad students). Keep the treatment intuition-first and low on formulas, but don't over-shorten explanations.
- **Analogies throughout.** Every new idea gets one.
- Structure: core idea and its most basic implementation first, then a progression of more advanced implementations of the same idea. Trial-and-error forward selection (taught in DS1) is the foundation to build on, not a bad habit to replace.
- Keep a hard separation between supervised (uses the target) and unsupervised (no target) methods. Anything fitted on the target (encoders, selectors) goes inside the Pipeline.
- Conventions: 🔮 predict before running, ✋ exercise (solutions in the 🔒 Instructor solutions section at the bottom, deleted before students get the file), 🧠 pause and think.

## Conventions that must stay consistent

- **Model names: exactly "RAW" and "TTR".** RAW = Ridge fit to price in dollars. TTR = the same Ridge wrapped in `TransformedTargetRegressor(func=np.log, inverse_func=np.exp)`. Don't write "log model", "TTR(log)", "Ridge + TTR", etc. Exercise variants are "TTR, sqrt instead of log" and so on. Code names: `pred_raw`, `pred_ttr`, `m_raw`, `m_ttr`, helper `as_ttr(est)`.
- **Dollar signs in markdown cells must be escaped as `\$`** (Colab and Jupyter read bare `$...$` as LaTeX). The only intentional LaTeX is the Act 1 formula `$p(p+1)/2$`. A single `$` inside a matplotlib label string is fine.
- Header format (cell 1): title, subtitle, then `*Written by Claude <model> & edited by Dr. Scott Cook on <date>*`, then time and runtime note, learning objectives, pacing guide, and conventions.
- Main model in Acts 1–4 is Ridge, described as "good old fashioned (regularized) linear regression". HGB and a random forest appear only in Act 5 ("under the hood").
- Plot colors: `BLUE="#0072B2"`, `ORANGE="#D55E00"`, `GRAY="#6b6b6b"`. Quiet grid, no top or right spines.
- `TargetEncoder` always gets `target_type="continuous"`, and the target is cast to float. An integer target with `"auto"` is treated as multiclass and exhausts memory.
- Don't pass `random_state` or `shuffle` to `TargetEncoder` (deprecated in sklearn 1.9).

## Data

- Used-car listings, 500K rows, columns Price, Year, Mileage, State, Make, Model. Loaded at runtime from `https://raw.githubusercontent.com/albahnsen/PracticalMachineLearningClass/master/datasets/dataTrain_carListings.zip` (A. Bahnsen's course repo).
- The notebook samples 60,000 rows (`random_state=42`) and splits 80/20, so it trains on **48,000 rows**, not 500K.
- Price is truncated to \$5,001–\$79,999 at the source. Year is 1997–2018. `Model` has 525 levels in the training split, with trim, body, or drivetrain glued on (`CamrySE`, `F-1504WD`). State codes have a leading space; strip it.
- **License is not stated** in the source repo. Check before distributing to students.
- `python get_data.py` downloads a local copy to `data/` for the experiment scripts.

## Prior lectures students have seen

`Bayesian_1.ipynb` (priors and posteriors, Bayes' billiards, MCMC) and `Bayesian_2.ipynb` (mixtures, PyMC, hierarchical models: baseball partial pooling with w = n/(n+κ), the "Clemente fix") come before this workbook. Act 2 (smearing ↔ billiards plug-in), the setup cell (Ridge = Gaussian prior), and Act 3.4 (κ = σ²/τ², backoff = Clemente fix) refer back to them.

## Structure (91 cells)

0. Setup → Meet the data (EDA) → Evaluation toolkit (`cross_val_predict`, plus R², RMSE, MAPE, mean bias refresher)
1. Act 1: trial-and-error forward selection, made explicit, plus its cost
2. Act 2: skewed target. RAW vs TTR, the forgotten-inverse demo (three residual panels), percent-residual comparison, Duan smearing, Box-Cox
3. Act 3: high-cardinality `Model`. One-hot baseline, target encoding with the leakage demo on decoy `DealerID`, rare-level grouping sweep plus pooled-rows diagnostic, count encoding, 3.4 "how much to trust a level" (κ table and trust curve for State / Model / Model×State, Model×State one-hot vs grouped, backoff to Make, Exercise 3b Ridge alpha as pseudo-rows), 3.5 method summary table
4. Act 4: selection on 9 variables (2 decoys). Manual forward, SFS forward and backward (backward uses a negative `tol`), RFECV plus the one-SE rule, mutual-information filter, comparison table, selection-outside-CV leak demo
5. Act 5: HGB native categoricals (255-level cap, so group to 250), impurity vs permutation importance, final model, decision guide
6. 🔒 Instructor solutions

## Testing

- Local venv: `$HOME\.venvs\feature-selection` (outside Drive, built with `uv`, Python 3.13). Run tests with `& "$HOME\.venvs\feature-selection\Scripts\python.exe" run_notebook.py`. nbstripout's git filter points at this venv's Python.
- `python run_notebook.py` executes a **copy** of the notebook top to bottom and reports errors and runtime. It never overwrites the master. The last clean run (2026-11-30, Colab pins, 91 cells) took about 65 seconds.
- `requirements.txt` pins the analysis libraries to **Colab's runtime** (scikit-learn 1.6.1, pandas 2.2.3, numpy 2.4.6, matplotlib 3.10.0, scipy 1.16.3, from `googlecolab/backend-info` pip-freeze.txt). Every printed number matched Scott's 2026-11-09 Colab run. Re-check `sklearn.__version__` in Colab each term and re-pin if it moved. The notebook was originally written against scikit-learn 1.9.1, so avoid APIs newer than the pinned version.
- After an edit, run the test and spot-check that the narrative still matches the printed numbers. Several markdown cells quote specific results.

## Open items

0. ~~Verify the master~~ Done 2026-11-30. Sources match `archive/v4_as_uploaded_2026-11-09.ipynb` except one empty code cell inserted at index 3 (so the master has 81 cells). The extra size is saved Colab outputs from a partial run (through cell 49, plus cell 77), no saved errors. That Colab run used scikit-learn 1.6.1; requirements are now pinned to Colab and the whole notebook runs clean locally on those versions.
1. **Act 3's message: direction (a) implemented 2026-11-30 as section 3.4, pending Scott's review** (he is still rethinking it). Background below. Experiments in `experiments/` showed that grouping `Model` levels never beats all-levels one-hot, even at 1,000 training rows (3.3 rows per level), near-OLS, or without `Make`. The cause is per-level signal-to-noise, not sample size. After adjusting for age and mileage, the between-model SD of log price is τ ≈ 0.38 and the within-model SD is σ ≈ 0.19. The trust weight nτ²/(nτ²+σ²) gives a one-listing level 79% trust. For `State`, τ ≈ 0.07 and σ ≈ 0.40, so group below about σ²/τ² ≈ 30 rows. `Model×State` (11K levels, median 2 rows) hurts when one-hot encoded in full, and grouping only rescues it back to baseline. Backoff of rare models to Make beats "other" when Make is not already a feature. Two candidate directions:
   - (a) Reframe Act 3 as "grouping is hard, all-or-nothing shrinkage; Ridge and smoothed target encoding are continuous shrinkage; use σ²/τ² to decide when to group" (honest with this data), or
   - (b) find a dataset or variable where grouping wins outright.
2. The time estimate (now "~95 min", Act 3 = 30) is probably still light now that the EDA, residual demos, and 3.4 have been added.
3. Confirm the dataset license.
4. Verify the notebook in Colab itself (Run all).

## Location and delivery

- The project folder is `My Drive/_M5366_202608/feature_selection/` in Scott's **personal** Google Drive (scook4242@gmail.com), synced to his personal computer with Drive for Desktop. Colab under that account opens the same file.
- Scott normally keeps work files in his Tarleton account (scook@tarleton.edu) and doesn't sign in to the personal account on his work computer. To use the notebook from the work computer, share the folder with scook@tarleton.edu as **editor**, or copy the finished version over.
- No `_v2` copies: use git for history. Keep notebook outputs out of git (`nbstripout --install`, or clear outputs before committing). A `.git` folder inside a Drive-synced folder is fine from one machine. If more than one computer edits it, sync through GitHub instead.
- `archive/` holds earlier versions: v1–v3 Colab files, the v4 as uploaded, and the retired generator.
