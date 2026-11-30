import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []
import re
def md(s):
    s = re.sub(r"(?<!\\)\$(?=\d)", r"\\$", s.strip("\n"))   # $5,000 -> \$5,000 so it is not read as LaTeX
    cells.append(nbf.v4.new_markdown_cell(s))
def code(s): cells.append(nbf.v4.new_code_cell(s.strip("\n")))

# =====================================================================  HEADER
md(r"""
# The Fewer the Merrier
### Feature selection that isn't guesswork: target transforms, high-cardinality nominals, and smarter ways to choose columns

*Written by Claude Sonnet 5.5 & edited by Dr. Scott Cook on November 9, 2026*

**Data Science 2 · ~90 min · runs in Colab (Runtime → Run all once before class; the whole notebook takes a minute or two)**

Today, we'll deep dive into a few particularly tricky data wrangling & engineering nuances. To keep things simple, we'll leave our fancy random forests and neural networks on the shelf and revert to good old fashioned (regularized) linear regression for supervised learning. *(We'll take the fancy models back down off the shelf in the last act, to see which of these tricks they already perform under the hood.)*

**One running example:** predict the asking price of a used car from its age, mileage, state, make, and model. The target is right-skewed, and `Model` is a nominal variable with 525 levels. Every technique in this workbook is demonstrated on this one dataset.

**By the end you will be able to:**
1. Explain why a skewed target hurts a linear model and fix it with `TransformedTargetRegressor`, judging the fix with the right metrics.
2. Handle a nominal variable with hundreds of levels using target encoding, rare-level grouping, and frequency encoding, and say when each one fits.
3. Recognize and prevent leakage when the *target* is used to build features, and when *selection itself* is done outside cross-validation.
4. Go beyond trial and error with sequential selection, recursive feature elimination, and filter methods, and compare their answers.
5. Explain what modern tree ensembles (HGB, LightGBM, XGBoost) do "under the hood" for categoricals, and why impurity importance can mislead.

**Pacing guide (instructor):** Setup 5 · Act 1 trial and error 10 · Act 2 skewed target 15 · Act 3 nominal variables 25 · Act 4 selection methods 25 · Act 5 under the hood 10

**Conventions:** 🔮 = predict before you run (say your guess out loud). ✋ = your turn (short exercise; solutions are at the bottom). 🧠 = pause and think.

*Data: US used-car listings (500,000 rows) from the public course repository of A. Bahnsen, loaded straight from GitHub. We sample 60,000 rows to keep everything fast.*
""")

# =====================================================================  SETUP
md(r"""
## 0. Setup

We use **Ridge** regression as the main model through Acts 1–4. It is a linear model with a built-in penalty on coefficient size: the penalty keeps coefficients stable when columns are correlated or numerous (exactly our situation with one-hot columns). Think of OLS as a committee that follows every member's loudest opinion; Ridge caps how loudly any one member can speak. In Act 5 we switch to a gradient-boosted tree model (HGB) and see which of our tricks it already does for us.
""")

code(r"""
import time, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sklearn
from IPython.display import display

from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import (OneHotEncoder, OrdinalEncoder, StandardScaler,
                                   TargetEncoder, PowerTransformer)
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_val_predict, cross_val_score, train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_percentage_error

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
print("scikit-learn", sklearn.__version__)

# plotting defaults: quiet grid, no top/right spines; one color per idea, used consistently
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 110,
                     "axes.titleweight": "bold", "axes.titlesize": 11})
BLUE, ORANGE, GRAY = "#0072B2", "#D55E00", "#6b6b6b"
""")

code(r"""
URL = ("https://raw.githubusercontent.com/albahnsen/PracticalMachineLearningClass/"
       "master/datasets/dataTrain_carListings.zip")
raw = pd.read_csv(URL, compression="zip")
print(f"{len(raw):,} listings in the source file")

raw["State"] = raw["State"].str.strip()                  # the file has a leading space on state codes
raw = raw.sample(60_000, random_state=42).reset_index(drop=True)
raw["Age"] = 2018 - raw["Year"]                          # newest listing year in the data is 2018
raw["LogMileage"] = np.log1p(raw["Mileage"])
raw["MilesPerYear"] = raw["Mileage"] / (raw["Age"] + 1)

train, test = train_test_split(raw, test_size=0.2, random_state=0)
train, test = train.reset_index(drop=True), test.reset_index(drop=True)
y_train, y_test = train["Price"].astype(float), test["Price"].astype(float)
# NOTE: .astype(float) matters. TargetEncoder(target_type="auto") treats an integer target as
# multiclass, which silently explodes memory. We will always say target_type="continuous" too.

cv = KFold(5, shuffle=True, random_state=0)
display(train.head())
""")

md(r"""
### Meet the data

Each row is one used-car **listing** from a US car-sales website. The newest model year is 2018, so the listings date from around then.

| Column | Type | Meaning |
|---|---|---|
| `Price` | numeric, **the target** | asking price in US dollars. The source kept only listings priced \$5,001–\$79,999, so the extremes are already trimmed off |
| `Year` | numeric | model year, 1997–2018 |
| `Mileage` | numeric | odometer reading, in miles |
| `State` | nominal, ~50 levels | state where the car is listed |
| `Make` | nominal, ~37 levels | manufacturer: Ford, Toyota, ... |
| `Model` | nominal, **525 levels** | model name, often with trim, body style, or drivetrain glued on (`CamrySE`, `Wrangler4WD`, `F-1504WD`) |

We also engineered three columns: `Age` = 2018 − `Year`, `LogMileage` = log(1 + `Mileage`), and `MilesPerYear` = `Mileage` / (`Age` + 1).

Everything below looks **only at the training set**. Peeking at the test set, even in a plot, quietly shapes our decisions.

**🔮 Predict:** which matters more for price, age or mileage? Which of the common makes has the highest median price?
""")

code(r"""
display(train[["Price", "Year", "Mileage"]].describe().T.round(0))
display(train[["State", "Make", "Model"]].nunique().rename("distinct levels").to_frame().T)

fig, ax = plt.subplots(2, 2, figsize=(11, 7.2))

# (1) price by age: median line + middle-50% band
q = train.groupby("Age")["Price"].quantile([0.25, 0.5, 0.75]).unstack()
ax[0, 0].fill_between(q.index, q[0.25], q[0.75], color=BLUE, alpha=0.2, lw=0, label="middle 50% of listings")
ax[0, 0].plot(q.index, q[0.5], color=BLUE, marker="o", ms=3, label="median")
ax[0, 0].set_xlabel("age (years)"); ax[0, 0].set_ylabel("price ($)")
ax[0, 0].set_title("Older cars list for less"); ax[0, 0].legend(frameon=False)

# (2) price vs mileage (a random 4,000 listings, so the plot stays readable)
s = train.sample(4000, random_state=0)
ax[0, 1].scatter(s["Mileage"] / 1000, s["Price"], s=5, alpha=0.3, color=BLUE)
ax[0, 1].set_xlabel("mileage (thousands of miles)"); ax[0, 1].set_ylabel("price ($)")
ax[0, 1].set_title("Price falls with mileage, with a wide spread")

# (3) median price for the 15 most-listed makes
top = train["Make"].value_counts().head(15).index
mp = train[train["Make"].isin(top)].groupby("Make")["Price"].median().sort_values()
ax[1, 0].barh(mp.index, mp.values, color=BLUE)
ax[1, 0].set_xlabel("median price ($)"); ax[1, 0].set_title("Median price, 15 most-listed makes")

# (4) where the listings are
st = train["State"].value_counts().head(12)
ax[1, 1].bar(st.index, st.values, color=BLUE)
ax[1, 1].set_ylabel("listings"); ax[1, 1].set_title("Listings by state (top 12)")
plt.tight_layout(); plt.show()
""")

md(r"""
**What to notice:**
1. **Age** has a strong, steady effect, and the spread at each age is wide. Age alone will not get us far.
2. **Mileage** pushes price down too, but the cloud is broad. Age and mileage are also correlated (old cars have more miles), so part of their information overlaps.
3. **Make** spans a wide price range. A nominal variable can carry a lot of signal, and `Model`, with 525 levels, carries even more. That is the subject of Act 3.
4. Listings are concentrated in a few large states, so some `State` levels are thin.

### Our evaluation toolkit: `cross_val_predict` and four metrics

You have used `cross_val_score`, which returns **one score per fold**. Its sibling `cross_val_predict` returns **one prediction per row**. Each row's prediction comes from the fold model that did *not* see that row during training (an *out-of-fold* prediction). With a full vector of honest predictions, we can compute any metric we like and draw residual plots, not just get a single number.

*Analogy:* a rotating panel of judges in which nobody ever scores a contestant they coached.

One caveat from the sklearn docs: a metric computed on the pooled out-of-fold predictions is close to, but not exactly, the average of the per-fold scores. Use `cross_val_predict` for diagnostics and comparisons, and `cross_val_score` when you want the textbook CV estimate.

**Metrics refresher** (we report all of these together, because each one answers a different question):

| Metric | What it measures | How to read it |
|---|---|---|
| **R²** | Share of the variation in price that the model explains, compared with predicting the average price for every car | 1 = perfect; 0 = no better than always guessing the mean; negative = *worse* than that |
| **RMSE** | Square root of the average squared error, in **dollars** | A "typical miss" in dollars. Squaring makes big misses count heavily, so expensive cars dominate it |
| **MAPE** | Mean absolute percentage error: the average of \|actual − predicted\| / actual | Scale-free: 0.20 means a typical listing is off by about 20%, whether it costs \$8,000 or \$60,000 |
| **mean bias** | (average prediction / average actual price) − 1 | Systematic over- or under-prediction. 0 is ideal; −0.05 means the model runs 5% low on average |

We also count **predictions ≤ 0**: a negative price is impossible, so any such prediction means the model is misspecified.
""")

code(r"""
# cross_val_score vs. cross_val_predict on the same model and the same folds
demo = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
fold_scores = cross_val_score(demo, train[["Age"]], y_train, cv=cv, scoring="r2")
oof_pred = cross_val_predict(demo, train[["Age"]], y_train, cv=cv)
print("cross_val_score   -> one R2 per fold:", fold_scores.round(3), f"(mean {fold_scores.mean():.3f})")
print(f"cross_val_predict -> one prediction per row: shape {oof_pred.shape}; R2 on all of them = {r2_score(y_train, oof_pred):.3f}")
""")

code(r"""
# Helper used throughout: out-of-fold predictions -> one row of honest metrics
def oof_eval(model, X, y, name):
    t = time.time()
    pred = cross_val_predict(model, X, y, cv=cv)
    secs = time.time() - t
    return pred, {"model": name,
                  "R2": r2_score(y, pred),
                  "RMSE ($)": np.sqrt(mean_squared_error(y, pred)),
                  "MAPE": mean_absolute_percentage_error(y, pred),
                  "mean bias": pred.mean() / y.mean() - 1,
                  "preds <= 0": int((pred <= 0).sum()),
                  "CV seconds": secs}

def make_model(num_cols, cat_cols=(), cat_enc=None):
    parts = []
    if len(num_cols): parts.append(("num", StandardScaler(), list(num_cols)))
    if len(cat_cols): parts.append(("cat", cat_enc if cat_enc is not None else
                                    OneHotEncoder(handle_unknown="ignore"), list(cat_cols)))
    return Pipeline([("prep", ColumnTransformer(parts)), ("ridge", Ridge(alpha=1.0))])
""")

# =====================================================================  ACT 1
md(r"""
## Act 1 · The trial-and-error baseline

You already know this workflow: start with the columns you are confident about, add one at a time, and watch the validation score. It is a legitimate method (it is called **forward selection**), and everything later in this workbook is a refinement of it. So let's write it out explicitly and look at what it costs.

*Analogy:* packing a suitcase by adding one item at a time and checking whether the bag still feels right. It works for a weekend trip. It does not scale to packing a warehouse.

For now the candidate pool is deliberately tiny: four numeric columns. (Nominal variables arrive in Act 3.)

We'll add features 1 by 1. At each step, we'll try adding each remaining variable and keep the 1 that improves the model the most.
""")

code(r"""
def cv_rmse(cols):
    s = cross_val_score(make_model(cols), train[cols], y_train, cv=cv,
                        scoring="neg_root_mean_squared_error")
    return -s.mean()

pool = ["Age", "Mileage", "LogMileage", "MilesPerYear"]
chosen, fits = ["Age"], 1                       # the one we are "confident" about
history = [("Age (start)", cv_rmse(chosen), 1)]
remaining = [c for c in pool if c not in chosen]
while remaining:
    trial = {c: cv_rmse(chosen + [c]) for c in remaining}
    fits += len(trial)
    best = min(trial, key=trial.get)
    chosen.append(best); remaining.remove(best)
    history.append((f"+ {best}", trial[best], len(trial)))

hist = pd.DataFrame(history, columns=["step", "CV RMSE ($)", "candidates tried"])
display(hist.round(0))
print(f"Model evaluations (each is 5 fits): {fits}")
""")

md(r"""
**🔮 Predict:** if the pool had $p$ candidate columns instead of 4, roughly how many model evaluations would a *complete* forward pass cost? (Hint: look at the "candidates tried" column.)

The answer is $p + (p-1) + \dots + 1 = p(p+1)/2$ evaluations, each one a full cross-validation.
""")

code(r"""
for p in [4, 9, 50, 150, 700]:
    print(f"p = {p:4d} candidate columns -> {p*(p+1)//2:>8,} evaluations -> {5*p*(p+1)//2:>9,} model fits")
""")

md(r"""
**🧠 Three honest limits of the by-hand loop:**
1. **Cost** grows quadratically. One-hot encoding a single nominal variable can add hundreds of columns.
2. **Greedy and order-dependent:** once a column is in, it never leaves, even if a later column makes it redundant. (Notice that `MilesPerYear` and `LogMileage` are partly the same information.)
3. **Selection is also a fit.** Every time we peek at the validation score to decide what to keep, we use up some of its honesty. We will measure that effect in Act 4.

The rest of the workbook keeps the *idea* and upgrades the *implementation*. First, though, two complications that we will isolate one at a time: a skewed target (Act 2), then a nominal variable with many levels (Act 3).
""")

# =====================================================================  ACT 2
md(r"""
## Act 2 · A skewed target, and `TransformedTargetRegressor`

Prices are positive and right-skewed: many ordinary cars, a long tail of expensive ones. A linear model fits *averages*, so a handful of high-priced cars pull the fit around, and the model implicitly assumes a $1,000 miss means the same thing on a $6,000 car and on a $60,000 car. It doesn't.
""")

code(r"""
fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
ax[0].hist(y_train, bins=60, color=ORANGE); ax[0].set_title(f"Price: skewness = {y_train.skew():.2f}")
ax[0].set_xlabel("price ($)")
ax[1].hist(np.log(y_train), bins=60, color=BLUE); ax[1].set_title(f"log(Price): skewness = {np.log(y_train).skew():.2f}")
ax[1].set_xlabel("log price")
plt.tight_layout(); plt.show()
""")

md(r"""
The log transform makes the target nearly symmetric. But there is a trap in doing it by hand: if you fit on `np.log(y)`, *every* downstream step (cross-validation scores, residual plots, predictions you show a stakeholder) is quietly in log units unless you remember to convert back, every time. `TransformedTargetRegressor` (TTR) bundles the transform and its inverse *with the model*, so you call `fit` and `predict` in dollars and the log happens inside.

**Two names we'll use from here on:**
- **RAW**: Ridge fit directly to price in dollars.
- **TTR**: the *same* Ridge wrapped in `TransformedTargetRegressor` with `func=np.log`. It is fit to log(price), and its predictions come back in dollars automatically.

*Analogy:* a currency converter built into the cash register. The customer pays in dollars, the books balance in euros, and nobody has to do arithmetic at the counter.
""")

code(r"""
cols = ["Age", "LogMileage"]
raw_model = make_model(cols)
ttr_model = TransformedTargetRegressor(regressor=make_model(cols), func=np.log, inverse_func=np.exp)

pred_raw, m_raw = oof_eval(raw_model, train[cols], y_train, "RAW")
pred_ttr, m_ttr = oof_eval(ttr_model, train[cols], y_train, "TTR")
display(pd.DataFrame([m_raw, m_ttr]).set_index("model").round(3))
""")

md(r"""
**🔮 Predict before reading further:** the log transform fixes the skew. Did R² and dollar RMSE improve? Look at every column before you answer.

They got slightly *worse*, while MAPE improved and the impossible predictions disappeared. That is not a contradiction: R² and RMSE in dollars are dominated by the expensive cars, where RAW does fine, and TTR deliberately trades a little dollar accuracy at the top for much better *relative* accuracy on ordinary and cheap cars. A negative predicted price is also a sign RAW's assumptions are broken. **The right metric depends on the question being asked:** if a $3,000 miss on a $60,000 car matters as much as a $3,000 miss on a $6,000 car, stay in dollars; if errors are felt as percentages (usually true for prices), judge by MAPE and by diagnostics, not by R² alone.
""")

md(r"""
### What TTR protects you from: forgetting the inverse

Let's do the log transform **by hand** instead: fit Ridge to `np.log(price)` ourselves. The model's predictions are then in *log* dollars (a price of \$20,000 becomes about 9.9). If we forget to convert back with `np.exp` and compare those predictions to real prices, nothing raises an error. Sklearn will happily compute a score.

**🔮 Predict:** what will the residual plot look like if the inverse is forgotten?
""")

code(r"""
by_hand = make_model(cols)
pred_logunits = cross_val_predict(by_hand, train[cols], np.log(y_train), cv=cv)   # predictions in LOG units
pred_forgot = pred_logunits                 # (b) the bug: compared to dollars as-is
pred_fixed = np.exp(pred_logunits)          # what TTR does for you, every time
print("exp() of the by-hand predictions matches TTR exactly:", np.allclose(pred_fixed, pred_ttr))
print(f"(b) inverse forgotten: R2 = {r2_score(y_train, pred_forgot):.2f}, "
      f"MAPE = {mean_absolute_percentage_error(y_train, pred_forgot):.4f}, "
      f"average 'predicted price' = {pred_forgot.mean():.2f}")

def spread_band(ax, fitted, resid, color, bins=15):
    # +/- 1 standard deviation of the residuals within bins of fitted value
    b = pd.qcut(fitted, bins, labels=False, duplicates="drop")
    g = pd.DataFrame({"f": fitted, "r": resid}).groupby(b).agg(f=("f", "median"), sd=("r", "std"))
    ax.plot(g.f, g.sd, color=color, lw=2); ax.plot(g.f, -g.sd, color=color, lw=2, label="±1 SD of residuals")

yv = y_train.to_numpy()
idx = np.random.default_rng(0).choice(len(yv), 3000, replace=False)
panels = [("(a) RAW", pred_raw, "fitted price ($)"),
          ("(b) Log fit by hand, inverse FORGOTTEN", pred_forgot, "fitted value (really log price)"),
          ("(c) TTR", pred_ttr, "fitted price ($)")]
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
for a, (title, pred, xl) in zip(ax, panels):
    resid = yv - pred
    a.scatter(pred[idx], resid[idx], s=5, alpha=0.3, color=ORANGE if "FORGOTTEN" in title else BLUE)
    a.axhline(0, color=GRAY, lw=1)
    if "FORGOTTEN" not in title:
        spread_band(a, pred, resid, GRAY)
    a.set_title(title); a.set_xlabel(xl)
ax[0].set_ylabel("residual = actual − predicted ($)"); ax[2].legend(frameon=False, loc="upper left")
plt.tight_layout(); plt.show()
""")

md(r"""
**Panel (b)** is the bug. Every "prediction" is about 10, because it is still in log units, so each residual is essentially the car's whole price. That is why every point sits above zero, the R² is hugely negative, and MAPE is about 1.0 (off by roughly 100%). In a real project the symptom is usually subtler. For example, you report a log-scale RMSE of 0.4 next to RAW's dollar RMSE of 9,000 and conclude the by-hand log fit is 20,000 times better. TTR rules this out, because predictions always come back in the units of the target.

**Now compare (a) and (c).** The dollar residuals fan out in *both*, and by about the same amount (the gray ±1 SD bands). That is not a failure of TTR. It is how prices behave: a 20% miss on a \$40,000 truck is a bigger dollar miss than a 20% miss on a \$9,000 sedan. No transform removes that. What TTR changes is the *shape of its mistakes*, and that shows up in **percentage** terms. So here is the same residual plot again, in percent.
""")

code(r"""
fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.8), sharey=True)
for a, (title, pred) in zip(ax, [("(a) RAW", pred_raw), ("(c) TTR", pred_ttr)]):
    pct = (yv - pred) / pred                       # residual as a share of the predicted price
    a.scatter(pred[idx], pct[idx], s=5, alpha=0.3, color=BLUE)
    a.axhline(0, color=GRAY, lw=1)
    spread_band(a, pred, pct, GRAY, bins=40)
    off = int((np.abs(pct[idx]) > 3).sum())
    a.set_ylim(-1.5, 3)
    a.set_title(title + (f"  ({off} points off the chart)" if off else ""))
    a.set_xlabel("fitted price ($)")
ax[0].set_ylabel("residual as % of prediction"); ax[1].legend(frameon=False, loc="upper right")
ax[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
plt.tight_layout(); plt.show()

print("RAW fitted prices range from", f"{pred_raw.min():,.0f} to {pred_raw.max():,.0f}")
print("TTR fitted prices range from", f"{pred_ttr.min():,.0f} to {pred_ttr.max():,.0f}",
      f"(actual prices: {y_train.min():,.0f} to {y_train.max():,.0f})")
""")

md(r"""
**What to notice:** in percentage terms TTR's errors form an even band across the whole price range. RAW's band blows up at the cheap end, where its straight line runs down to prices near zero or below. Away from the cheap end the two bands look similar: TTR's advantage is concentrated where RAW's assumptions break. TTR *cannot* predict a negative price (exp of anything is positive), and because exp bends the fitted line, its predictions stay within the range of real prices. A model fit in log space, like TTR, makes errors that are roughly constant **in percent**, "off by about 20%", not constant in dollars.

**One honest cost.** Predicting `exp(mean of log price)` gives something closer to the *median* than the *mean* (Jensen's inequality). Look at the `mean bias` column: TTR under-predicts on average. A standard fix is **Duan's smearing factor**, the average of `exp(residual)` computed in log space.
""")

code(r"""
resid_log = np.log(y_train) - np.log(pred_ttr)          # out-of-fold residuals in log space
smear = np.mean(np.exp(resid_log))
print(f"mean bias before smearing: {pred_ttr.mean()/y_train.mean()-1:+.3%}")
print(f"smearing factor = {smear:.4f}  ->  mean bias after: {(pred_ttr*smear).mean()/y_train.mean()-1:+.3%}")

# TTR can also *learn* the transform. Box-Cox finds the power lambda (lambda near 0 means log).
pt = PowerTransformer(method="box-cox").fit(y_train.to_frame())
print(f"Box-Cox lambda learned from the data: {pt.lambdas_[0]:.3f}")
""")

md(r"""
✋ **Exercise 2 (5 min).** Replace `func=np.log, inverse_func=np.exp` with a *square-root* transform (`np.sqrt` / `np.square`), or with `transformer=PowerTransformer(method="box-cox")`. Which gives the lowest MAPE? Does it match the Box-Cox lambda above?
""")

code(r"""
# ✋ Exercise 2: try another target transform
ttr_alt = ...            # <- your TransformedTargetRegressor here
# pred_alt, m_alt = oof_eval(ttr_alt, train[cols], y_train, "your transform")
# display(pd.DataFrame([m_raw, m_ttr, m_alt]).set_index("model").round(3))
""")

md(r"""
**Decision made for the rest of the notebook:** the target gets the log treatment via `TransformedTargetRegressor`. Every model from here on is wrapped this way, so Act 3 can focus entirely on the nominal-variable problem.
""")

# =====================================================================  ACT 3
md(r"""
## Act 3 · A nominal variable with many levels

`Model` has 525 distinct values. You already know the baseline, **one-hot encoding**: one binary column per level. Let's first look at what we are dealing with.
""")

code(r"""
card = pd.DataFrame({c: {"levels": train[c].nunique(),
                         "share of rows in the 10 biggest levels": train[c].value_counts(normalize=True).head(10).sum(),
                         "levels with < 50 rows": int((train[c].value_counts() < 50).sum())}
                     for c in ["State", "Make", "Model"]}).T
display(card.round(2))

vc = train["Model"].value_counts()
fig, ax = plt.subplots(figsize=(7, 3))
ax.plot(range(1, len(vc) + 1), vc.values, color=BLUE)
ax.set_yscale("log"); ax.set_xlabel("Model, ranked by frequency"); ax.set_ylabel("rows (log scale)")
ax.set_title("A long tail: a few models are common, many are rare")
plt.tight_layout(); plt.show()
print("Biggest levels:", ", ".join(vc.index[:6]))
print("Smallest levels:", ", ".join(vc.index[-4:]))
""")

md(r"""
A note on the data: the `Model` strings come from a scraped listing site, so some include trim or drivetrain text (`F-1504WD`, `Camry4dr`) and some are truncated (`Grand`). That is how real categorical data looks. We treat each string as it is: a nominal level.

Two **decoy** columns now join the data. They contain *no* information about price by construction, so any technique that rewards them is fooling us:
- `Noise`: a random number;
- `DealerID`: a random id with 3,000 levels (about 16 rows per level), like a messy identifier column that someone left in the table.
""")

code(r"""
rng = np.random.default_rng(0)
for d in (train, test):
    d["Noise"] = rng.normal(size=len(d))
    d["DealerID"] = rng.integers(0, 3000, size=len(d)).astype(str)

num = ["Age", "LogMileage"]
def as_ttr(est): return TransformedTargetRegressor(regressor=est, func=np.log, inverse_func=np.exp)

results = []
def run(name, cat_cols, cat_enc):
    model = as_ttr(make_model(num, cat_cols, cat_enc))
    cols = num + list(cat_cols)
    pred, m = oof_eval(model, train[cols], y_train, name)
    fitted = clone(model).fit(train[cols], y_train)
    m["columns after encoding"] = fitted.regressor_.named_steps["prep"].get_feature_names_out().shape[0]
    results.append(m); return m
""")

md(r"""
### 3.1 Baseline: one-hot (everything)
""")

code(r"""
run("numeric only (no Model)", [], None)
run("one-hot, all 525 levels", ["Model"], OneHotEncoder(handle_unknown="ignore"))
pd.DataFrame(results).set_index("model")[["R2", "MAPE", "columns after encoding", "CV seconds"]].round(3)
""")

md(r"""
One-hot gives every level its own seat on the bus, which works when you have lots of passengers per seat. With 525 seats and a long tail of rare models, many seats are nearly empty: the coefficient for a level seen 12 times is mostly noise. Wider design matrices also mean slower fits and, for tree models, harder splits. The three techniques below all attack this problem, from different directions.

### 3.2 Technique 1: target encoding (use the target to describe each level)

Replace each level with a *number*: the average (log) price of cars in that level. A 525-column problem becomes a 1-column problem.

*Analogy:* instead of memorizing every restaurant, you record each one's average star rating. But a 5.0 from 2 reviews should not outrank a 4.6 from 2,000 reviews, so we **shrink** each rating toward the overall average, more strongly when a level has few rows. Sklearn's `TargetEncoder` does exactly this: a blend of the level's own mean and the global mean, weighted by how many rows the level has.

There is a serious trap, though. This is a **supervised** transform: it *uses the target to build a feature*. If the same rows both build the encoding and then get scored with it, the model gets to peek at the answer key.

**🔮 Predict:** `DealerID` is pure noise. Build a "naive" target encoding for it (each level's mean log price, computed on all training rows), then cross-validate. Will the score be (a) below the no-DealerID baseline, (b) about the same, or (c) *better*?
""")

code(r"""
y_log = np.log(y_train)
base = make_pipeline(StandardScaler(), Ridge(alpha=1.0))

# baseline: Age + LogMileage only
r2_base = cross_val_score(base, train[num], y_log, cv=cv, scoring="r2").mean()

# THE WRONG WAY: compute level means on ALL training rows, then cross-validate
leaky_map = y_log.groupby(train["DealerID"]).mean()
X_leaky = train[num].assign(DealerID_te=train["DealerID"].map(leaky_map))
r2_leaky = cross_val_score(base, X_leaky, y_log, cv=cv, scoring="r2").mean()

# THE RIGHT WAY: encoder lives inside the pipeline, fit on each training fold only
right = make_model(num, ["DealerID"], TargetEncoder(target_type="continuous"))
r2_right = cross_val_score(right, train[num + ["DealerID"]], y_log, cv=cv, scoring="r2").mean()

print(f"no DealerID at all      R2 = {r2_base:.3f}")
print(f"naive encoding (leaky)  R2 = {r2_leaky:.3f}   <- a column with NO information 'improves' the model")
print(f"encoder inside Pipeline R2 = {r2_right:.3f}   <- honest: no better (or slightly worse) than baseline")
""")

md(r"""
The naive version "finds" signal in a column that is random by construction, because each row's own price helped build the number that is then used to predict it. This is **target leakage**, and it is the standard way people fool themselves with target encoding.

**The fix is structural, not a matter of discipline:** put the encoder *inside* the `Pipeline`, so cross-validation refits it on each training fold and applies it to the held-out fold. Sklearn's `TargetEncoder` goes one step further: its `fit_transform` on training data uses internal **cross-fitting** (each row is encoded using statistics from the *other* folds), so even the training rows don't see their own labels. (This is why `fit_transform(X, y)` and `fit(X, y).transform(X)` deliberately give different results.)

Now the real use: `Model`, with smoothing. Let's see the shrinkage at work.
""")

code(r"""
te_fit = TargetEncoder(target_type="continuous", smooth="auto").fit(train[["Model"]], y_log)
cats, enc = te_fit.categories_[0], te_fit.encodings_[0]
cnt = train["Model"].value_counts().reindex(cats).to_numpy()
raw_mean = y_log.groupby(train["Model"]).mean().reindex(cats).to_numpy()
small = cnt < 30

fig, ax = plt.subplots(figsize=(5.5, 4.2))
ax.scatter(raw_mean[~small], enc[~small], s=10, color=BLUE, label="levels with 30+ rows")
ax.scatter(raw_mean[small], enc[small], s=14, color=ORANGE, label="levels with < 30 rows")
lo, hi = raw_mean.min(), raw_mean.max()
ax.plot([lo, hi], [lo, hi], color=GRAY, lw=1, ls="--")
ax.axhline(te_fit.target_mean_, color=GRAY, lw=0.8, ls=":")
ax.set_xlabel("level's own mean log price"); ax.set_ylabel("encoded value used by the model")
ax.set_title("Smoothing pulls rare levels toward the global mean"); ax.legend(frameon=False)
plt.tight_layout(); plt.show()
""")

code(r"""
run("target encoding (smoothed, cross-fitted)", ["Model"], TargetEncoder(target_type="continuous", smooth="auto"))
pd.DataFrame(results).set_index("model")[["R2", "MAPE", "columns after encoding", "CV seconds"]].round(3)
""")

md(r"""
**🧠 Did target encoding beat one-hot here? (Check the table.)** With a *linear* model it usually does not, and the reason is worth understanding. Target encoding gives the model one number per level, the level's **marginal** average price. But a level's average price is entangled with its other attributes: a model whose listings are mostly older cars has a low average price partly because of *age*, not because of the model itself. One-hot columns are fit **jointly** with `Age` and `LogMileage`, so each level's coefficient measures the level's effect *after* adjusting for them. A single encoded number cannot be adjusted that way.
""")

code(r"""
g = train.groupby("Model").agg(n=("Price", "size"), mean_age=("Age", "mean"), mean_logprice=("Price", lambda s: np.log(s).mean()))
g = g[g.n >= 50]
fig, ax = plt.subplots(figsize=(5.5, 3.8))
ax.scatter(g.mean_age, g.mean_logprice, s=14, color=BLUE)
ax.set_xlabel("average age of listings in the level (years)"); ax.set_ylabel("average log price")
ax.set_title(f"Level average price is entangled with age (r = {g.mean_age.corr(g.mean_logprice):.2f})")
plt.tight_layout(); plt.show()
""")

md(r"""
That is the conceptual cost of target encoding with a linear model. Its practical benefits are elsewhere: **width** (1 column, not 525), **speed**, and **stability for rare levels** (shrinkage). Tree models can use the encoded column more flexibly, which is why target encoding is more popular in boosted-tree pipelines. We revisit this in Act 5.

✋ **Exercise 3 (5 min).** `TargetEncoder(smooth=...)` controls shrinkage: small values trust each level's own mean, large values pull everything toward the global mean. Sweep `smooth` over `[1, 10, 100, 1000]`, record the CV R², and decide whether this dataset is sensitive to it.
""")

code(r"""
# ✋ Exercise 3: sweep the smoothing strength
for s in [1, 10, 100, 1000]:
    ...      # <- build a pipeline with TargetEncoder(target_type="continuous", smooth=s) and cross-validate
""")

md(r"""
### 3.3 Technique 2: structural compression (no target needed): rare-level grouping and frequency encoding

Two ideas that never look at the target, so they cannot leak.

**(a) Rare-level grouping.** Keep the common levels as their own columns and pool everything else into one "other" bucket (`max_categories` or `min_frequency` in sklearn's encoders). *Analogy:* a restaurant menu with an "Other" line for rarely-ordered dishes. We sweep the cutoff to see the trade-off between width and accuracy.
""")

code(r"""
sweep = []
for k in [10, 30, 60, 120, 525]:
    enc_k = OneHotEncoder(handle_unknown="ignore", max_categories=k)
    model = as_ttr(make_model(num, ["Model"], enc_k))
    t = time.time()
    s = cross_val_score(model, train[num + ["Model"]], y_train, cv=cv, scoring="r2").mean()
    sweep.append({"max_categories": k, "R2 (dollars)": s, "seconds": time.time() - t})
sweep = pd.DataFrame(sweep)
display(sweep.round(3))

fig, ax = plt.subplots(figsize=(6, 3.2))
ax.plot(sweep.max_categories, sweep["R2 (dollars)"], marker="o", color=BLUE)
ax.set_xscale("log"); ax.set_xlabel("columns kept for Model (log scale)"); ax.set_ylabel("CV R²")
ax.set_title("Keeping more levels keeps improving the fit")
plt.tight_layout(); plt.show()
""")

md(r"""
**🧠 What to notice:** there are *no* diminishing returns here: every time we keep more levels, accuracy climbs.

**🔮 Predict:** is that mainly because of the *rarest* models, or something else? Think about how many rows each pooled level holds, then run the next cell.
""")

code(r"""
# Where does the accuracy go? Split out-of-fold error into rows kept vs. rows pooled into "other"
vc = train["Model"].value_counts()
print(f"Share of rows in models with fewer than 50 listings (the truly rare levels): {vc[vc < 50].sum() / len(train):.1%}")

diag = []
for k in [10, 60, 225]:
    enc_k = OneHotEncoder(handle_unknown="ignore", max_categories=k).fit(train[["Model"]])
    pooled = train["Model"].isin(enc_k.infrequent_categories_[0]).to_numpy()
    model = as_ttr(make_model(num, ["Model"], OneHotEncoder(handle_unknown="ignore", max_categories=k)))
    pred = cross_val_predict(model, train[num + ["Model"]], y_train, cv=cv)
    diag.append({"levels kept": k, "share of rows pooled": pooled.mean(),
                 "MAPE, kept rows": mean_absolute_percentage_error(y_train[~pooled], pred[~pooled]),
                 "MAPE, pooled rows": mean_absolute_percentage_error(y_train[pooled], pred[pooled]),
                 "log-price SD inside 'other'": np.log(y_train[pooled]).std()})
display(pd.DataFrame(diag).set_index("levels kept").round(3))
print(f"For reference: numeric-only model MAPE = {m_ttr['MAPE']:.3f}; overall log-price SD = {np.log(y_train).std():.3f}")
""")

md(r"""
The pooled levels are mostly **not** rare. The first line shows that only a small share of rows belong to models with fewer than 50 listings; most of what gets pooled at k = 10 or 60 is mid-frequency models with hundreds of rows each.

Now look at the two MAPE columns. Every row pooled into "other" shares a single coefficient, so for those rows the model effectively has **no model information**: their error falls back to roughly the numeric-only baseline, while kept rows are predicted well. Overall error is a weighted average of "no information" and "good", which is why accuracy climbs steadily as k grows. The "other" bucket is also as heterogeneous as the whole dataset (its log-price SD is about the overall SD), because it mixes cheap and expensive cars.

**What do the one-hot columns carry that nothing else does?** The `Model` strings include trim, drivetrain (`4WD`), body style (`2dr`, `4dr`), and engine variant, none of which appear in our other columns, so grouping removes information with no substitute. (Part of this is an artifact of the scraping: `Silverado` is a single level while `Wrangler` splits into several. With separate trim and drivetrain columns, the tail would matter much less.) **Grouping is never free; check what the pooled levels are worth in your data.**

Compare with target encoding above: it uses a *single* column for `Model`, far narrower than even the 10-level grouping, yet it scores far higher than that grouping, because shrinkage *keeps* every level's signal (cautiously) instead of discarding it.

**(b) Frequency (count) encoding.** Replace each level with how often it appears (log count). One column, no target. The assumption is that *popularity carries information* (common models might be cheaper, or pricier). Sklearn has no count encoder, so here is a minimal one, which also shows how to write a transformer that fits in a pipeline.
""")

code(r"""
class CountEncoder(BaseEstimator, TransformerMixin):
    # log(1 + count of the level in the training data); unseen levels get 0
    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.cols_ = list(X.columns)
        self.maps_ = [X[c].value_counts() for c in self.cols_]
        return self
    def transform(self, X):
        X = pd.DataFrame(X, columns=self.cols_)
        return np.column_stack([np.log1p(X[c].map(m).fillna(0).to_numpy(float))
                                for c, m in zip(self.cols_, self.maps_)])
    def get_feature_names_out(self, input_features=None):
        return np.array([f"{c}_logcount" for c in self.cols_])

run("one-hot, top 60 + 'other'", ["Model"], OneHotEncoder(handle_unknown="ignore", max_categories=60))
run("frequency (count) encoding", ["Model"], CountEncoder())
res = pd.DataFrame(results).set_index("model")[["R2", "MAPE", "columns after encoding", "CV seconds"]].round(3)
display(res)
""")

md(r"""
Count encoding is cheap but weak here. Popularity is a poor proxy for price: Honda Accords and Ford F-150s are both common, at very different prices. **The encoder has to match the information the problem actually contains.** Frequency encoding shines when frequency *is* the signal (fraud, rare-event, or "is this a mainstream item?" problems) and as a **companion** feature next to another encoding.

### 3.4 Summary: which technique, when?

| Method | How it works | Works best when | Watch out for | Uses target? |
|---|---|---|---|---|
| **One-hot** (baseline) | One binary column per level | Low cardinality; linear models; you need interpretable per-level effects | Width explodes; rare levels get noisy coefficients | No |
| **Target encoding** (smoothed, cross-fitted) | Level → shrunken mean of the target, computed out-of-fold | High cardinality with real target signal; tree models downstream | **Leakage** unless inside the Pipeline with cross-fitting; marginal (not adjusted) effect | **Yes** |
| **Rare-level grouping** + one-hot | Keep top-k levels, pool the rest into "other" | The tail really is noise or interchangeable; or as a pre-step to other methods | Can bury signal inside "other" (it did here); k is a tuning choice | No |
| **Frequency / count** | Level → log of how often it appears | Frequency itself is predictive; as a companion column | Blind to level identity; two levels with equal counts collide | No |
| **Native categorical** (HGB, LightGBM, CatBoost) | The tree splits on *subsets* of levels directly | Tree-based final model; moderate cardinality | Algorithm-specific; HGB caps at 255 levels *(Act 5)* | No (the splitter sees it, no pre-encoding) |
| **Hashing** *(not coded here)* | Hash each level into a fixed number of buckets | Enormous or streaming cardinality; no memory for a vocabulary | Collisions; uninterpretable | No |
| **Learned embeddings** *(not coded here)* | A neural net learns a dense vector per level | Very high cardinality, neural models, lots of data | Needs a neural network and more data | Yes (end-to-end) |

**Rule of thumb:** low cardinality → one-hot. Linear model + long tail → one-hot if the width is affordable; otherwise compare grouping against smoothed target encoding (the sweep above shows grouping can cost a lot). Tree model + high cardinality → native categorical or smoothed target encoding. Always: *anything that uses the target belongs inside the cross-validation loop.*
""")

# =====================================================================  ACT 4
md(r"""
## Act 4 · Selection methods beyond trial and error

Now that every nominal variable can be represented compactly, we can ask the selection question at scale. Our candidate pool is nine **variables**:

- numeric: `Age`, `Mileage`, `LogMileage`, `MilesPerYear`, and the decoy `Noise`
- nominal, each target-encoded into **one column**: `State`, `Make`, `Model`, and the decoy `DealerID`

Working at the level of *variables* (one column each) is deliberate: it avoids the confusing situation where a selector keeps `Make_Ford` but drops `Make_Honda` and you are left wondering whether `Make` was selected. A good selection method should **drop both decoys**.

*A pragmatic shortcut, flagged:* the nominal columns are encoded once up front using cross-fitted target encoding (`fit_transform` on the training set), then selection runs on those columns. Sklearn's selectors need a numeric matrix, so this is the practical route. The leak-proof alternative (encoder inside the Pipeline, selection by the manual loop) is what Act 1 and 3 showed. We work in **log price** for this act; log-scale RMSE is roughly "typical percentage error".
""")

code(r"""
te_cols = ["State", "Make", "Model", "DealerID"]
num_cols = ["Age", "Mileage", "LogMileage", "MilesPerYear", "Noise"]
y_log_train, y_log_test = np.log(y_train), np.log(y_test)

te4 = TargetEncoder(target_type="continuous")
Z_tr = te4.fit_transform(train[te_cols], y_log_train)      # cross-fitted for training rows
Z_te = te4.transform(test[te_cols])                        # plain encoding for test rows
names = [f"{c}_te" for c in te_cols]

X9_tr = pd.concat([train[num_cols], pd.DataFrame(Z_tr, columns=names, index=train.index)], axis=1)
X9_te = pd.concat([test[num_cols],  pd.DataFrame(Z_te, columns=names, index=test.index)], axis=1)

est4 = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
cv3 = KFold(3, shuffle=True, random_state=0)
SCORING = "neg_root_mean_squared_error"
print(X9_tr.shape, "->", list(X9_tr.columns))
""")

md(r"""
### 4.1 Forward selection by hand, with a stopping rule

This is the Act 1 loop on the full pool, with an explicit rule: stop when the best addition improves CV RMSE by less than 0.002 (about 0.2% typical error).
""")

code(r"""
def cv_score4(cols):
    return -cross_val_score(est4, X9_tr[cols], y_log_train, cv=cv3, scoring=SCORING).mean()

t0 = time.time()
chosen, best, hist, n_eval = ["Age"], cv_score4(["Age"]), [("Age (start)", cv_score4(["Age"]))], 1
while True:
    rem = [c for c in X9_tr.columns if c not in chosen]
    if not rem: break
    trial = {c: cv_score4(chosen + [c]) for c in rem}; n_eval += len(trial)
    c_best = min(trial, key=trial.get)
    if best - trial[c_best] < 0.002: break
    chosen.append(c_best); best = trial[c_best]; hist.append((f"+ {c_best}", best))
manual_secs = time.time() - t0
display(pd.DataFrame(hist, columns=["step", "CV RMSE (log)"]).round(4))
print(f"manual forward selection kept: {chosen}   ({n_eval} evaluations, {manual_secs:.1f}s)")
""")

md(r"""
### 4.2 `SequentialFeatureSelector`: the same idea, automated, in either direction

Forward starts empty and adds; **backward** starts with everything and *removes* the least useful. They can disagree, because they explore the space differently. (Analogy: building a team by hiring one person at a time vs. starting with everyone and letting go of the least useful.)

A detail that trips people up: `tol` is the *required score improvement per step*. Going forward, we want each addition to improve the score by at least `tol` (0.002). Going backward, removing a feature will almost never *improve* the score, so we instead allow a small *loss* per removal, with a **negative** `tol` (-0.002): "keep trimming as long as each cut costs less than 0.2%". Leaving the sign wrong stops backward elimination immediately.

**🔮 Predict:** will forward and backward agree here?
""")

code(r"""
from sklearn.feature_selection import SequentialFeatureSelector

sfs_f = SequentialFeatureSelector(est4, n_features_to_select="auto", tol=0.002, direction="forward",
                                  scoring=SCORING, cv=cv3).fit(X9_tr, y_log_train)
sfs_b = SequentialFeatureSelector(est4, n_features_to_select="auto", tol=-0.002, direction="backward",
                                  scoring=SCORING, cv=cv3).fit(X9_tr, y_log_train)
print("forward :", list(X9_tr.columns[sfs_f.get_support()]))
print("backward:", list(X9_tr.columns[sfs_b.get_support()]))
""")

md(r"""
### 4.3 Recursive feature elimination with cross-validation (`RFECV`)

RFE is a wrapper method with a twist: fit the model on *all* features, throw away the one with the smallest coefficient magnitude, refit, repeat, so it does not need to try every candidate each round, only to **rank by the model's own coefficients** (the model must expose `coef_` or `feature_importances_`). `RFECV` adds cross-validation to pick *how many* features to keep. Because coefficients are only comparable when features are on one scale, our pipeline standardizes first. One caution: RFECV picks the size with the *lowest* CV error even when the curve is flat to the fourth decimal, which tends to keep harmless-but-useless columns. A common remedy is the **one-standard-error rule**: take the smallest model whose error is within one standard deviation of the best.
""")

code(r"""
from sklearn.feature_selection import RFE, RFECV

GETTER = "named_steps.ridge.coef_"
rfecv = RFECV(est4, step=1, cv=cv3, scoring=SCORING, min_features_to_select=1,
              importance_getter=GETTER).fit(X9_tr, y_log_train)
mean_rmse = -np.array(rfecv.cv_results_["mean_test_score"])
sd_rmse = np.array(rfecv.cv_results_["std_test_score"])
print(f"RFECV's own pick (lowest CV error): {rfecv.n_features_} features")

# One-standard-error rule: take the SMALLEST model whose error is within one SD of the best.
n_1se = int(np.argmax(mean_rmse <= mean_rmse.min() + sd_rmse[mean_rmse.argmin()])) + 1
rfe_1se = RFE(est4, n_features_to_select=n_1se, importance_getter=GETTER).fit(X9_tr, y_log_train)
print(f"One-SE rule: {n_1se} features ->", list(X9_tr.columns[rfe_1se.support_]))

fig, ax = plt.subplots(figsize=(6, 3.2))
ax.errorbar(range(1, len(mean_rmse) + 1), mean_rmse, yerr=sd_rmse, marker="o", color=BLUE, ecolor=GRAY, capsize=2)
ax.axvline(n_1se, color=ORANGE, lw=1, ls="--"); ax.text(n_1se + 0.1, mean_rmse.max() * 0.97, "one-SE pick", color=ORANGE)
ax.set_xlabel("number of features kept"); ax.set_ylabel("CV RMSE (log)")
ax.set_title("RFECV: error flattens once the real signals are in")
plt.tight_layout(); plt.show()
""")

md(r"""
### 4.4 Filter methods: score each feature on its own, before any model

Filters are the cheapest family: rank every column by a statistic against the target, no model fitting at all. The classic is correlation. Its weakness is that it only sees *linear* relationships. **Mutual information** (MI) measures any statistical dependence, so it catches curved relationships too, at the cost of being noisier on small samples. Filters are best used as a **pre-screen**: cheap triage before a more expensive wrapper.
""")

code(r"""
from sklearn.feature_selection import mutual_info_regression

sub = slice(0, 20000)
mi = pd.Series(mutual_info_regression(X9_tr.iloc[sub], y_log_train.iloc[sub], random_state=0), index=X9_tr.columns)
pear = X9_tr.iloc[sub].corrwith(y_log_train.iloc[sub]).abs()
order = mi.sort_values().index

fig, ax = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
ax[0].barh(order, pear[order], color=BLUE); ax[0].set_title("|Pearson correlation| with log price")
ax[1].barh(order, mi[order], color=ORANGE); ax[1].set_title("Mutual information with log price")
plt.tight_layout(); plt.show()
""")

md(r"""
**🧠 What to notice:** the two decoys (`Noise`, `DealerID_te`) sit at the bottom in both. A filter *can* see that a column is irrelevant on its own. What a filter **cannot** see is *redundancy* (it happily ranks `Mileage`, `LogMileage`, and `MilesPerYear` all high, though they overlap) or *interactions* (a column useless alone but valuable alongside another). Those are the jobs wrappers do.

### 4.5 Compare the answers
""")

code(r"""
mi_top5 = list(mi.sort_values(ascending=False).index[:5])
subsets = {"manual fwd": chosen,
           "SFS fwd": list(X9_tr.columns[sfs_f.get_support()]),
           "SFS bwd": list(X9_tr.columns[sfs_b.get_support()]),
           "RFECV (own pick)": list(X9_tr.columns[rfecv.support_]),
           "RFE (one-SE)": list(X9_tr.columns[rfe_1se.support_]),
           "MI top-5": mi_top5,
           "all 9": list(X9_tr.columns)}

table = pd.DataFrame({k: [("✓" if c in v else "") for c in X9_tr.columns] for k, v in subsets.items()},
                     index=X9_tr.columns)
display(table)

rows = []
for k, v in subsets.items():
    m = clone(est4).fit(X9_tr[v], y_log_train)
    rows.append({"method": k, "features": len(v),
                 "held-out RMSE (log)": np.sqrt(mean_squared_error(y_log_test, m.predict(X9_te[v])))})
display(pd.DataFrame(rows).set_index("method").round(4))
""")

md(r"""
Forward and backward SFS land on the same few features here (they need not, in general). RFECV's own pick is more generous, because it keeps anything that doesn't hurt; the one-standard-error rule trims it back. Different methods can keep slightly different subsets, but they should agree on the headline: **the decoys go, and a few real signals do nearly all the work**. A tiny held-out RMSE gap between "all 9" and a 3–4 feature subset means the extra columns are buying nothing: a simpler, cheaper, easier-to-explain model.

*Analogy:* five different editors trimming the same article. They won't cut identical sentences, but they will all cut the same rambling paragraph.

### 4.6 The subtlest trap: selection is part of the model

Everything above chose features by looking at labels, which makes selection a *fitted* step. If you choose features using all the data and *then* cross-validate, the validation folds helped choose the features: a leak. A demonstration needs data where the right answer is "no model can do anything": 300 rows and 500 columns of pure noise.

*Analogy:* picking this year's best-performing stocks by looking at the whole year, then "backtesting" on that same year.
""")

code(r"""
from sklearn.feature_selection import SelectKBest, f_regression

wrong_scores, right_scores = [], []
for seed in range(10):
    rs = np.random.default_rng(seed)
    idx_s = rs.choice(len(train), 300, replace=False)
    ys = y_log_train.iloc[idx_s].to_numpy()
    junk = pd.DataFrame(rs.normal(size=(300, 500)))              # 500 columns of pure noise
    pick = SelectKBest(f_regression, k=15).fit(junk, ys)          # select using ALL rows...
    wrong_scores.append(cross_val_score(make_pipeline(StandardScaler(), Ridge(alpha=10)),
                                        junk.loc[:, pick.get_support()], ys, cv=cv, scoring="r2").mean())
    right = make_pipeline(SelectKBest(f_regression, k=15), StandardScaler(), Ridge(alpha=10))
    right_scores.append(cross_val_score(right, junk, ys, cv=cv, scoring="r2").mean())  # ...vs. inside the pipeline

print(f"selection OUTSIDE cross-validation: mean R2 = {np.mean(wrong_scores):+.3f}   <- 'skill' from pure noise")
print(f"selection INSIDE the Pipeline:      mean R2 = {np.mean(right_scores):+.3f}   <- the honest answer: about zero or worse")
""")

md(r"""
The same rule as target encoding, for the same reason: **anything fitted using the labels (encoders *and* selectors) goes inside the Pipeline**, so cross-validation refits it on each training fold. This is why Section 4's shortcut was flagged, and why the final test-set comparison above used rows that never touched selection.

✋ **Exercise 4 (8 min).** (a) Re-run backward `SequentialFeatureSelector` but force `n_features_to_select=4` and compare its subset to forward selection with 4 features. (b) Re-run the selection comparison with price in dollars (no log) as the target. Do the chosen features change? What does that say about the connection between Act 2 and Act 4?
""")

code(r"""
# ✋ Exercise 4a: backward vs. forward, both forced to 4 features
sfs_f4 = ...     # <- SequentialFeatureSelector(..., n_features_to_select=4, direction="forward")
sfs_b4 = ...     # <- same, direction="backward"
# print(list(X9_tr.columns[sfs_f4.get_support()]), list(X9_tr.columns[sfs_b4.get_support()]))
""")

# =====================================================================  ACT 5
md(r"""
## Act 5 · Under the hood: what modern tree ensembles do for us

Gradient-boosted trees (HGB in sklearn, LightGBM, XGBoost, CatBoost) were built for tabular data, and several tricks from this notebook are baked in. Two things to see:

1. **Native categorical handling:** the model itself decides how to split on levels, so there is no encoder to design.
2. **Why tree-based "importance" needs care**, and the model-agnostic alternative, **permutation importance**.
""")

code(r"""
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance

def hgb(**kw):
    return HistGradientBoostingRegressor(max_iter=300, early_stopping=True, n_iter_no_change=15,
                                         random_state=0, **kw)
base_num, cats = ["Age", "LogMileage"], ["State", "Make", "Model"]

# Native categorical handling needs integer codes plus a flag. First attempt, with no grouping:
naive = ColumnTransformer([("n", "passthrough", base_num),
                           ("c", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan), cats)])
try:
    as_ttr(Pipeline([("prep", naive), ("hgb", hgb(categorical_features=[False, False, True, True, True]))])
            ).fit(train[base_num + cats], y_train)
except ValueError as e:
    print("ValueError:", str(e)[:230])
""")

md(r"""
HGB caps a categorical feature at **255 levels**, and `Model` has 525. The fix is exactly Technique 2 from Act 3: **group the rare levels first** (`OrdinalEncoder(max_categories=250)` pools the tail into one bucket). So the "modern algorithm does it for me" story comes with a footnote: *it does the splitting, and you still choose the compression*.

Now compare ways of giving HGB the same information, scored on the untouched test set.
""")

code(r"""
def holdout(name, prep, cols, **hgb_kw):
    model = as_ttr(Pipeline([("prep", prep), ("hgb", hgb(**hgb_kw))]))
    t = time.time(); model.fit(train[cols], y_train); secs = time.time() - t
    p = model.predict(test[cols])
    return {"variant": name, "test R2": r2_score(y_test, p),
            "test MAPE": mean_absolute_percentage_error(y_test, p), "fit seconds": secs}

ord250 = lambda: OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan, max_categories=250)
cols_all = base_num + cats
rows = [
  holdout("A. numeric only", ColumnTransformer([("n", "passthrough", base_num)]), base_num),
  holdout("B. one-hot (levels with 100+ rows)",
          ColumnTransformer([("n", "passthrough", base_num),
                             ("c", OneHotEncoder(handle_unknown="ignore", min_frequency=100, sparse_output=False), cats)]), cols_all),
  holdout("C. target encoding",
          ColumnTransformer([("n", "passthrough", base_num), ("c", TargetEncoder(target_type="continuous"), cats)]), cols_all),
  holdout("D. native categorical (grouped to 250)",
          ColumnTransformer([("n", "passthrough", base_num), ("c", ord250(), cats)]), cols_all,
          categorical_features=[False, False, True, True, True]),
  holdout("E. ordinal codes treated as numbers",
          ColumnTransformer([("n", "passthrough", base_num), ("c", ord250(), cats)]), cols_all),
]
display(pd.DataFrame(rows).set_index("variant").round(3))
""")

md(r"""
**🧠 What to notice:**
1. Variant E is the lazy approach ("just label-encode it"). The integers are arbitrary, so the model sees a fake ordering; trees can partly compensate by splitting many times, but D (told the column is categorical) does at least as well with less work.
2. Target encoding (C) is now **competitive with the best**, the reverse of what we saw with Ridge in Act 3. A flexible model can use a single encoded column *conditionally* (differently at different ages and mileages), which removes the "marginal average" handicap.
3. One-hot (B) is the slowest by a wide margin, and note it is only given the levels with 100+ rows, because a fully dense 525-column matrix is slow for trees.

**The downstream model changes which preprocessing matters.**

### 5.2 The importance trap

Tree-based models offer a free feature-importance score ("impurity importance": how much each feature reduced error across the splits). It is convenient and **biased toward features with many possible split points**, such as continuous or high-cardinality columns, *even if they are random*. *Analogy:* a person buying 3,000 lottery tickets will win *something* by chance; that doesn't mean they're good at picking numbers.

Permutation importance asks a different question: *shuffle one column on held-out data; how much worse does the model get?* (Like scrambling one ingredient and tasting the dish.) A random column that the model memorized **on training data** scores near zero here, because shuffling it hurts nothing on new data.
""")

code(r"""
trap_cols = ["Age", "LogMileage", "Noise", "DealerID", "Make", "Model"]
prep_rf = ColumnTransformer([("n", "passthrough", ["Age", "LogMileage", "Noise"]),
                             ("c", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                              ["DealerID", "Make", "Model"])])
rf = Pipeline([("prep", prep_rf),
               ("rf", RandomForestRegressor(n_estimators=60, min_samples_leaf=1, max_features=0.7,
                                            n_jobs=-1, random_state=0))])
rf.fit(train[trap_cols].iloc[:10000], y_log_train.iloc[:10000])

impurity = pd.Series(rf.named_steps["rf"].feature_importances_, index=trap_cols)
perm = permutation_importance(rf, test[trap_cols].iloc[:6000], y_log_test.iloc[:6000],
                              n_repeats=3, random_state=0, scoring="r2")
perm_imp = pd.Series(perm.importances_mean, index=trap_cols)
print(f"Share of the model's impurity importance assigned to the two pure-noise decoys: "
      f"{impurity[['Noise', 'DealerID']].sum():.1%}")
print(f"Their permutation importance on held-out data: Noise {perm_imp['Noise']:+.3f}, DealerID {perm_imp['DealerID']:+.3f}")

order = impurity.sort_values().index
fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.4), sharey=True)
ax[0].barh(order, impurity[order], color=ORANGE); ax[0].set_title("Impurity importance (training data)")
ax[1].barh(order, perm_imp[order], color=BLUE); ax[1].set_title("Permutation importance (held-out data)")
plt.tight_layout(); plt.show()
""")

md(r"""
The two decoys (`Noise`, `DealerID`) collect a visible slice of the impurity importance (the share is printed above), even though they are random by construction; the forest has memorized noise in them, and the score counts that as 'useful splits'. Shuffling them on held-out data costs essentially nothing. If you pick features by impurity importance, you can keep junk, and the bias grows with the number of split points a column offers. Permutation importance on held-out data is the safer default, and because it shuffles *whole columns of the original data*, it reports importance at the level of **variables** (`Model`, not `Model_Camry`), which is the unit you actually decide on.

### 5.3 Putting it together: the final model, and its permutation importance
""")

code(r"""
final_num = ["Age", "LogMileage", "MilesPerYear", "Noise"]
final_cat = ["State", "Make", "Model", "DealerID"]
final_cols = final_num + final_cat
final = as_ttr(Pipeline([
    ("prep", ColumnTransformer([("n", "passthrough", final_num), ("c", ord250(), final_cat)])),
    ("hgb", hgb(categorical_features=[False] * 4 + [True] * 4))]))
final.fit(train[final_cols], y_train)
p = final.predict(test[final_cols])
print(f"HGB (wrapped in TTR) + native categoricals: test R2 = {r2_score(y_test, p):.3f}, "
      f"MAPE = {mean_absolute_percentage_error(y_test, p):.3f}")

pi = permutation_importance(final, test[final_cols], y_test, n_repeats=5, random_state=0, scoring="r2")
pi = pd.DataFrame({"mean": pi.importances_mean, "sd": pi.importances_std}, index=final_cols).sort_values("mean")
fig, ax = plt.subplots(figsize=(7, 3.6))
ax.barh(pi.index, pi["mean"], xerr=pi["sd"], color=BLUE, ecolor=GRAY)
ax.axvline(0, color=GRAY, lw=1)
ax.set_xlabel("drop in held-out R² when the column is shuffled")
ax.set_title("The decoys land at zero: permutation importance sees through them")
plt.tight_layout(); plt.show()
""")

md(r"""
✋ **Exercise 5 (5 min).** Raise `n_repeats` to 20. Which variables' importance is *statistically distinguishable from zero* (mean more than two standard deviations above 0)? Then drop everything that is not, refit, and compare test R² before and after. This is a model-agnostic selection recipe.

### Wrap-up: a decision guide

| Situation | Reach for |
|---|---|
| Target is skewed and positive | `TransformedTargetRegressor` (log, or Box-Cox learned from data); judge with MAPE and residual diagnostics, not R² alone |
| Nominal variable, few levels | One-hot |
| Nominal variable, many levels, linear model | One-hot if affordable; smoothed target encoding (inside the Pipeline) when width or speed matters; check what grouping the tail costs before using it |
| Nominal variable, many levels, tree model | Native categoricals (group to the algorithm's cap) or smoothed target encoding |
| Anything that uses the target (encoders, selectors) | Inside the `Pipeline`, always |
| Too many candidate columns | Filter pre-screen (mutual information) → wrapper (SFS / RFECV) |
| "Which features does my fitted model actually use?" | Permutation importance on held-out data |

**The through-line:** every method here is the same trial-and-error loop from Act 1, made faster, more honest, or both. Wrappers search smarter; filters triage cheaper; embedded tricks (native categoricals, regularization) fold the search into the fit; and pipelines keep every fitted step from peeking at data it shouldn't.

*Not covered, but worth knowing:* L1/Lasso paths and `SelectFromModel` (embedded selection through regularization), and stability selection (repeating selection on bootstrap samples and keeping what survives).
""")

# =====================================================================  SOLUTIONS
md(r"""
---
## 🔒 Instructor solutions (delete this section before distributing to students)
""")

code(r"""
# Exercise 2: other target transforms
ttr_sqrt = TransformedTargetRegressor(regressor=make_model(cols), func=np.sqrt, inverse_func=np.square)
ttr_bc = TransformedTargetRegressor(regressor=make_model(cols), transformer=PowerTransformer(method="box-cox"))
_, m_sqrt = oof_eval(ttr_sqrt, train[cols], y_train, "TTR, sqrt instead of log")
_, m_bc = oof_eval(ttr_bc, train[cols], y_train, "TTR, Box-Cox instead of log")
display(pd.DataFrame([m_raw, m_ttr, m_sqrt, m_bc]).set_index("model").round(3))
# Expect: Box-Cox lambda is near 0, so Box-Cox ~ log and both beat sqrt on MAPE; sqrt sits between raw and log.
""")

code(r"""
# Exercise 3: smoothing sweep
for s in [1, 10, 100, 1000]:
    m = as_ttr(make_model(num, ["Model"], TargetEncoder(target_type="continuous", smooth=s)))
    print(f"smooth = {s:5d}  CV R2 = {cross_val_score(m, train[num + ['Model']], y_train, cv=cv, scoring='r2').mean():.3f}")
# Expect: flat at small values, degrading once smoothing is so strong that levels are all pulled to the global mean.
""")

code(r"""
# Exercise 4a: forced to 4 features
sfs_f4 = SequentialFeatureSelector(est4, n_features_to_select=4, direction="forward", scoring=SCORING, cv=cv3).fit(X9_tr, y_log_train)
sfs_b4 = SequentialFeatureSelector(est4, n_features_to_select=4, direction="backward", scoring=SCORING, cv=cv3).fit(X9_tr, y_log_train)
print("forward :", list(X9_tr.columns[sfs_f4.get_support()]))
print("backward:", list(X9_tr.columns[sfs_b4.get_support()]))

# Exercise 4b: same comparison with price in dollars (no log) as the target
y_raw_tr = y_train.to_numpy()
raw_sfs = SequentialFeatureSelector(est4, n_features_to_select="auto", tol=50, direction="forward",
                                    scoring=SCORING, cv=cv3).fit(X9_tr, y_raw_tr)
print("forward, target = price in dollars (tol in dollars):", list(X9_tr.columns[raw_sfs.get_support()]))
# Discussion: with a skewed target the scores are dominated by the expensive tail, so rankings can shift;
# the target-transform decision (Act 2) and the selection decision (Act 4) interact, so settle the target first.
# (Caveat: X9's target-encoded columns were built on log price, so this is only a rough illustration.)
""")

code(r"""
# Exercise 5: permutation importance with 20 repeats, then prune
pi20 = permutation_importance(final, test[final_cols], y_test, n_repeats=20, random_state=0, scoring="r2")
keep = [c for c, m_, s_ in zip(final_cols, pi20.importances_mean, pi20.importances_std) if m_ > 2 * s_]
print("distinguishable from zero:", keep)
keep_num = [c for c in final_num if c in keep]; keep_cat = [c for c in final_cat if c in keep]
pruned = as_ttr(Pipeline([
    ("prep", ColumnTransformer([("n", "passthrough", keep_num), ("c", ord250(), keep_cat)])),
    ("hgb", hgb(categorical_features=[False] * len(keep_num) + [True] * len(keep_cat)))]))
pruned.fit(train[keep_num + keep_cat], y_train)
pp = pruned.predict(test[keep_num + keep_cat])
print(f"before: R2 = {r2_score(y_test, p):.3f}   after pruning: R2 = {r2_score(y_test, pp):.3f}")
""")

nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                  "language_info": {"name": "python"}, "colab": {"provenance": []}}
nbf.write(nb, "/tmp/claude-0/-home-claude/752ad2e3-4226-5e7a-8dcf-40e48fa6048f/scratchpad/feature_selection_workbook_v4.ipynb")
print("cells:", len(cells))
