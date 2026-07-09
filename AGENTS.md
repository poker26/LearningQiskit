# AGENTS.md

## Cursor Cloud specific instructions

This repository is a collection of standalone **Python + Qiskit** quantum-computing
learning/experiment scripts (Bell/GHZ states, Grover, teleportation, VQE for H₂).
There is **no server, database, build step, test suite, or linter** — each script is
an independent CLI entry point (`python <script>.py`, most support `--help`).

### Environment
- Python 3.12; dependencies come from `requirements.txt` and are installed
  system-wide with pip (`--break-system-packages`) by the startup update script.
  There is no `.venv` in this environment despite `.gitignore` mentioning one.
- Everything runs **offline** by default on the local `AerSimulator` (qiskit-aer).
  No network or credentials are needed for the default code paths.

### Running (default = local Aer, offline)
Run any experiment from the repo root, e.g.:
- `python week01_bell_state.py` — Bell state, saves plots to `output/`.
- `python grover_two_qubits.py` — Grover search.
- `python vqe_h2_sto3g.py` — VQE for H₂ (qiskit-nature + qiskit-algorithms).

All scripts write circuit diagrams / histograms / convergence plots as PNGs into
`output/` (created automatically). `output/*.png` is tracked by git; other output
is gitignored.

### Non-obvious caveats
- `vqe_h2_sto3g.py` prints `Успех COBYLA: False ... MAXFUN times` — this is expected
  (the optimizer hits its max-iteration budget); the run still succeeds and the
  energy result is valid.
- `pyscf` is intentionally commented out in `requirements.txt`. `vqe_h2_sto3g.py`
  falls back to built-in Hamiltonian coefficients, so `--use-pyscf` is optional.
- **IBM Quantum cloud paths** (flags like `--ibm` / `*ibm*.py` scripts) require a
  `QISKIT_IBM_TOKEN` in a `.env` file (run `python init_ibm_quantum.py`). Without it
  those specific paths exit early; the offline Aer paths are unaffected.
- The `opkv/` subproject is an optional prototype (ОПКВ cloud platform automation)
  and needs its own extras: `pip install -r opkv/requirements-automation.txt` plus
  `playwright install chromium`. Not required for the main experiments.
