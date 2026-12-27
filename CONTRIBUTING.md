# Contributing

Track work in GitHub issues and the project board using the planning task ID, dependencies, and acceptance criteria. Branch from `main` with a short-lived `feat/`, `fix/`, `refactor/`, `test/`, or `research/` branch. Use Conventional Commits, including `research` for experiments. `fix(inference): attribute confidence to the selected driver` is an example.

Open a PR linked to the issue. Include scope, verification commands and outcomes, relevant data or model versions, and measured impact. Review the diff, satisfy required checks, then merge through the PR. Update progress, research records, and changelog as applicable. Keep datasets, caches, secrets, and binary artifacts out of the source repository.

PR checks cover Python formatting, lint and types, TypeScript and ESLint, unit and integration tests, frontend production build, fixture-based data validation, and small ML regression checks. Run dependency checks regularly. Full training and release evaluations use local workflows outside routine PR CI. Document setup and verification commands during Stage A.

Use application tags such as `v2.0.0` and independent bundles such as `models-v1.0.0` and `data-v1.0.0`. Use readable display names such as `F1 Intelligence 2.0.0`, `ML Models 1.0.0`, and `Race Dataset 1.0.0`. Model releases require passing gates and approval.

## Reproducing CI

Use Python 3.14 and Node 24. From the root in an activated virtual environment run

```sh
python -m pip install -r requirements-dev.txt
npm --prefix frontend ci
ruff check api scripts tests
ruff format --check api
python -m mypy
python -m pytest
python -m scripts.benchmark
python -c "from api.main import app; import json; print(json.dumps(app.openapi()))" > openapi.json
npm --prefix frontend run contracts
git diff --exit-code -- frontend/lib/generated.ts
npm --prefix frontend run typecheck
npm --prefix frontend run lint
npm --prefix frontend run format:check
npm --prefix frontend test
npm --prefix frontend run build
cd frontend
npx playwright install chromium --only-shell
npm run e2e
```

For parity with the CI Python installer, run `uv pip install -r requirements-dev.txt` inside a fresh Python 3.14 virtual environment with uv 0.11.23. Run `python -m pip check` to verify the dependency graph if your environment includes pip. The CI workflow uses the isolated runner's setup-python interpreter. Its cache contains uv packages and is keyed on both requirements files. The pip setup above remains supported locally.

CI runs the full platform matrix on main and shared changes. Frontend-only PRs retain the Linux API contract check. Python scripts or tests alone skip the frontend matrix. Browser fixtures use port 3127 and synthetic API responses. Keep real-data checks local.

## Ownership and review

- Define request models in api/schemas.py. Regenerate the TypeScript file after API edits. Keep response interfaces in frontend/lib until routes have explicit response models.
- Keep prediction state in usePrediction, visual components in components/prediction and request serialization in lib/api. Test visible outcomes using accessible roles.
- Version replay inputs, include file identity in cache keys, and test replacement and mutation isolation. Preserve common seeds and field order in scenario comparisons.
- Attach the JSON benchmark result when changing S1. The 1,000-draw median must stay below three seconds. The synthetic 10,000-draw guard allows 64 MiB of traced allocations to detect a return to the full noise tensor. This excludes native allocations outside Python tracing. Measure process RSS separately for release decisions.
- Check weekly dependency audit failures and review Dependabot PRs individually. Reproduce findings in a clean environment and retest the legacy app before upgrading runtime packages.

## Check a replay window locally

With a working local replay and Playwright Chromium installed, run these from frontend. Choose valid start positions with at least three seconds of playback remaining. The snapshot route uses laps.

```sh
node --test scripts/probe-replay.test.mjs
node scripts/probe-replay.mjs http://127.0.0.1:3000/replay 10 25
```

The probe opens one Chromium tab at 1280×780. It seeks with the page slider, plays at the default rate for three seconds per position, and requires the slider to advance. Use the slider's own units for other local replay routes. Each JSON line gives the observed range, interval count, p95, maximum and number over 25 ms. These are browser animation intervals. A moving timeline alone cannot establish correct rendering.

Use this for early feedback on a specific section. Keep complete runs for race continuity, cumulative memory, timing and release checks. The samples skip everything between windows, including any failures there.
