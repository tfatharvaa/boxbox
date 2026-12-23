# F1 Intelligence

A local F1 race prediction and research application. The current Stage A work preserves the original Streamlit application and adds a tested FastAPI and Next.js entry point.

## Setup on macOS

Use Python 3.14 and Node.js 24. From the repository root:

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
cd frontend
npm ci
```

Race datasets and trained model files are supplied separately in the original project archive and are intentionally not stored in Git. Extract `data/` and the required `results/models/**/*.pkl` files into their original paths before using prediction features. Run `git status --short --ignored` before adding any local files.

## Run locally

From the repository root, start the API:

```bash
source .venv/bin/activate
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

In a second terminal, start the frontend:

```bash
cd frontend
npm run dev
```

Open `http://localhost:3000`. The legacy interface remains available with `python -m streamlit run app.py --server.address 127.0.0.1`.

## Verify changes

From the repository root:

```bash
python -m pytest
python -m compileall -q api scripts app.py
```

From `frontend/`:

```bash
npm run lint
npm run build
```

## Reproduce model training

With local data and the development Python environment installed, run a checkpoint training job:

```bash
python scripts/models/train_logistic_regression_multilap.py --lap 10
```

This writes evaluation outputs and the model under `results/models/logreg_lap10_multilap/`. Use a separate working copy to preserve existing artifacts.
