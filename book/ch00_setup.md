---
title: "Chapter 0: Setting Up Your Python Environment"
numbering:
  enumerator: "0.%s"
  heading_1: false
---

<div class="chapter-badges">
  <span class="badge-beginner">Chapter 0 &middot; Setup &middot; v1.2.0</span>
  <span class="badge-beginner" style="background-color:#F1F5F9;color:#1B365D;border-color:#CBD5E1;">Study time: ~10 min</span>
  <span class="badge-beginner" style="background-color:#FEFCE8;color:#92400E;border-color:#EAB308;">Linux &middot; macOS &middot; Windows</span>
</div>

# Chapter 0: Setting Up Your Python Environment

This chapter gets you from a fresh laptop to your first working multiple-scattering check in about 10 minutes.
You need Python `3.10` or newer (Python `3.11` or `3.12` is ideal) and roughly `500 MB` of free disk space for CPU runs.

:::{note} What You Will Set Up
When you finish this page, you will have:

1. An isolated `.venv` virtual environment containing `pyms` and all notebook dependencies.
2. Optional NVIDIA CUDA acceleration via PyTorch (or smooth CPU execution on macOS and laptops).
3. A working notebook runner in **VS Code**, **JupyterLab**, or **Google Colab**.
4. A passing 5-line verification check confirming version, backend, unitarity, and Rydberg unit conversions.

**Package name note:** Inside this repository, the Python package is imported as `pyms`. Because `pyms` collides with an existing mass-spectrometry project (`py-ms`) on PyPI, install it locally from this repository with `pip install -e ".[dev]"`. A future public PyPI release will use a dedicated package name.
:::

---

## Standard Install (`python -m venv`)

Open a terminal inside the `multiple-scattering-from-scratch` repository root and select your operating system.

::::{tab-set}

:::{tab-item} Linux
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
```
:::

:::{tab-item} macOS
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
```
:::

:::{tab-item} Windows (PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"
```
:::

::::

If your terminal prompt now starts with `(.venv)`, the environment is active.
Always run notebooks and scripts from this environment so package versions match the book.

:::{tip} Fast Alternative with `uv`
If you have [`uv`](https://docs.astral.sh/uv/) installed, it creates the environment and installs dependencies in a few seconds:

```bash
uv venv
uv pip install -e ".[dev]"
```

On Linux and macOS, activate with `source .venv/bin/activate`. On Windows PowerShell, activate with `.\.venv\Scripts\Activate.ps1`.
:::

---

## CPU vs. Optional NVIDIA GPU (PyTorch)

You do **not** need a GPU to complete Chapters 1–3 or reproduce the physics checks.
All CPU calculations use NumPy and SciPy and run smoothly on Linux, macOS (Intel or Apple Silicon), and Windows.

- **CPU-only (default):** Pass `backend="cpu"` or `backend="auto"`. When CUDA is absent, `"auto"` picks `"cpu"` automatically.
- **NVIDIA CUDA GPU (optional):** Install a CUDA-enabled PyTorch wheel matching your driver inside the active `.venv`:

```bash
# Example: CUDA 12.x build from the official PyTorch index
pip install torch --index-url https://download.pytorch.org/whl/cu124
```

After installation, `backend="auto"` selects `"gpu"` automatically and unlocks the RTX/T4 benchmarks in Chapter 3.

:::{note} macOS and Laptop Users
macOS does not ship NVIDIA CUDA, so `torch.cuda.is_available()` returns `False`. That is normal. Every chapter notebook automatically falls back to `cpu` with identical physics and full precision.
:::

---

## Three Ways to Run the Chapters

| Environment | Best For | How to Launch |
|---|---|---|
| **VS Code** | Local reading, editing, and debugging | Open the repo folder, open `book/ch01_beginner.ipynb`, click **Select Kernel**, and choose `.venv` (`Python Environments`). |
| **JupyterLab** | Classic browser notebook interface | Activate `.venv`, run `pip install jupyterlab` (if not installed), then run `jupyter lab book/`. |
| **Google Colab** | Zero local install or free GPU practice | Upload a chapter notebook to Colab (optional: **Runtime → Change runtime type → T4 GPU**), clone the repo, and run `!pip install -e ".[dev]"` in a top cell. |

:::{tip} Running Without an Editable Install
All three chapter notebooks (`ch01_beginner.ipynb`, `ch02_intermediate.ipynb`, and `ch03_advanced.ipynb`) add `../src` to `sys.path` automatically when run from `book/`. Even so, `pip install -e ".[dev]"` is recommended so bundled experimental datasets and `import pyms` work from any directory.
:::

---

## "Is It Working?" — 5-Line Verification Check

Run this exact snippet inside your active environment to verify your installation:

```bash
python -c "
import pyms
from pyms.backends import backend_info
from pyms.conventions import assert_t_unitarity, ev_to_k, ev_to_ry
from pyms.potential.phases import tl_from_delta
print(f'pyms {pyms.__version__} | backend={backend_info()[\"default\"]} | 100 eV = {ev_to_ry(100):.3f} Ry, k = {ev_to_k(100):.3f} bohr^-1 | unitarity = {assert_t_unitarity([tl_from_delta(0.85)]):.1e}')
"
```

Expected output (your `backend` shows `gpu` only when CUDA is installed):

```text
pyms 1.2.0 | backend=cpu | 100 eV = 7.350 Ry, k = 2.711 bohr^-1 | unitarity = 0.0e+00
```

You can also run the automated test suite from the repository root:

```bash
pytest -v tests/test_v01_single_atom.py
```

---

## Top 5 Setup Errors and Fixes

| # | Symptom / Error | Cause | Fix |
|---|---|---|---|
| 1 | `ModuleNotFoundError: No module named 'pyms'` | Wrong Python kernel is selected in VS Code or Jupyter. | Choose the `.venv` interpreter in the kernel picker, or reactivate `.venv` and run `pip install -e ".[dev]"`. |
| 2 | PowerShell: `running scripts is disabled on this system` | Windows default execution policy blocks `Activate.ps1`. | Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, then re-run `.\.venv\Scripts\Activate.ps1`. |
| 3 | `torch.cuda.is_available()` prints `False` | No NVIDIA driver, CPU-only PyTorch wheel, or running on macOS. | Ignore for CPU runs (`backend="auto"` uses CPU), or reinstall a CUDA wheel from `pytorch.org` on Linux/Windows with an NVIDIA GPU. |
| 4 | `AttributeError: module 'numpy' has no attribute 'trapezoid'` | An older NumPy (`< 2.0`) is installed in the environment. | Upgrade inside `.venv` with `pip install "numpy>=2.0"`, then re-run the 5-line check. |
| 5 | `npx: command not found` or `mystmd` fails to build the HTML book | Node.js is missing (only needed to rebuild the HTML website, **not** to run notebooks). | Install Node.js LTS (`>= 18`), then run `cd book && npx --yes mystmd build --html`. |

You are ready to move on to **Chapter 1: From One Atom to Your First Diffraction Pattern**.
