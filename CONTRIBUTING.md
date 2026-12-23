# Contributing

Track work in GitHub issues and the project board using the planning task ID, dependencies, and acceptance criteria. Branch from `main` with a short-lived `feat/`, `fix/`, `refactor/`, `test/`, or `research/` branch. Use Conventional Commits, including `research` for experiments. `fix(inference): attribute confidence to the selected driver` is an example.

Open a PR linked to the issue. Include scope, verification commands and outcomes, relevant data or model versions, and measured impact. Review the diff, satisfy required checks, then merge through the PR. Update progress, research records, and changelog as applicable. Keep datasets, caches, secrets, and binary artifacts out of the source repository.

PR checks cover Python formatting, lint and types, TypeScript and ESLint, unit and integration tests, frontend production build, fixture-based data validation, and small ML regression checks. Run dependency checks regularly. Full training and release evaluations use local workflows outside routine PR CI. Document setup and verification commands during Stage A.

Use application tags such as `v2.0.0` and independent bundles such as `models-v1.0.0` and `data-v1.0.0`. Use readable display names such as `F1 Intelligence 2.0.0`, `ML Models 1.0.0`, and `Race Dataset 1.0.0`. Model releases require passing gates and approval.
