# M5366 Data Science 2: lecture notebooks

Hands-on Colab workbooks for Dr. Scott Cook's master's course *Data Science 2*. This repository is the source of truth; students get copies in Google Drive.

| Lecture | Notebook | Status |
|---|---|---|
| The Fewer the Merrier (feature selection) | [`feature_selection/feature_selection_workbook.ipynb`](https://colab.research.google.com/github/drscook/M5366-data-science-2/blob/main/feature_selection/feature_selection_workbook.ipynb) | in review |
| Leveling Up (nominal variables with many levels) | [`nominal_features/nominal_features_workbook.ipynb`](https://colab.research.google.com/github/drscook/M5366-data-science-2/blob/main/nominal_features/nominal_features_workbook.ipynb) | draft |

`previous_lectures/` holds earlier lectures the workbooks refer back to. Each lecture folder has a `CLAUDE.md` with its goals, conventions, and open items.

## Workflow

1. **Edit** a notebook here (locally in VS Code, or with Claude). Notebooks are committed with executed outputs (see the root CLAUDE.md).
2. **Test**: every push runs each notebook top to bottom on Colab's pinned library versions (GitHub Actions, *run notebooks*). Locally: `pip install -r <lecture>/requirements.txt`, then `python run_notebook.py` inside the lecture folder.
3. **Open in Colab** with the links above (sign in to Colab with the Tarleton account; the first time, Colab asks to authorize GitHub for private repos). Run all once, then *File → Save a copy in Drive*.
4. **Share with students** from that Drive copy, after deleting the 🔒 Instructor solutions section.

Before each term, check `sklearn.__version__` in Colab and update the pins in the `requirements.txt` files if it moved.
