# M5366 Data Science 2 lecture notebooks

Repository of Colab lecture workbooks. Each lecture folder has its own `CLAUDE.md` with goals, conventions, and open items: read it before editing that lecture.

- **This repo is the source of truth** (moved here from Dr. Cook's personal Google Drive on 2026-12-07; the old Drive folder is retired once the work-account copies are checked). Delivery: open from GitHub in Colab under the Tarleton account, save a copy to the work Drive, delete the 🔒 Instructor solutions section, share with students.
- Deliverables must run end to end in Colab's default runtime. Library pins in each `requirements.txt` mirror Colab (`googlecolab/backend-info` pip-freeze.txt).
- Commit notebooks **without outputs or Colab run metadata**: `nbstripout --extra-keys "cell.metadata.executionInfo cell.metadata.colab cell.metadata.outputId metadata.colab" <file>` before committing.
- Testing: `python run_notebook.py <notebook>` in the lecture folder executes a copy and reports errors. CI (`.github/workflows/run-notebooks.yml`) runs every notebook on push. Since 2026-12-07 the project's cloud environment allows all domains, so Claude's sandbox can reach openml.org and run the feature-selection notebook directly.
- Make targeted cell edits by cell id and preserve Dr. Cook's hand edits; never regenerate a notebook from a script.
- `previous_lectures/` are delivered earlier lectures, kept as reference (outputs left in).
