# mcgg-ai

Offline-first Magic Chess Go Go research scaffold.

This project is **not** a memory reader or hidden-game-API bot. It provides:

- a reproducible planning environment,
- legal-action masks,
- baseline and MuZero-style training interfaces,
- a screenshot/OCR vision contract,
- an emulator controller interface for later shadow mode.

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Run baseline smoke test

```bash
python -m mcgg.tools.smoke
pytest -q
```
