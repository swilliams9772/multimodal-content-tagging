# Contributing

Thank you for your interest in contributing to `multimodal-content-tagging`! This document covers how to set up your environment, run tests, and submit changes.

## Development Setup

```bash
git clone https://github.com/swilliams9772/multimodal-content-tagging.git
cd multimodal-content-tagging
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

## Running Tests

```bash
pytest                      # full suite
pytest -x                   # stop on first failure
pytest tests/unit/          # unit tests only
pytest --cov=src            # with coverage report
```

## Code Style

This project uses [Ruff](https://docs.astral.sh/ruff/) for linting and formatting.

```bash
ruff check .                # lint
ruff format .               # format
mypy src/                   # type check
```

A pre-commit hook is recommended:

```bash
pip install pre-commit
pre-commit install
```

## Submitting a Pull Request

1. Fork the repo and create a feature branch from `main`:
   ```bash
   git checkout -b feat/my-feature
   ```
2. Make your changes with tests covering the new behavior.
3. Ensure `ruff check .`, `ruff format --check .`, and `pytest` all pass.
4. Open a PR against `main` and fill in the PR template.

## Reporting Bugs

Please use the [Bug Report](.github/ISSUE_TEMPLATE/bug_report.md) issue template. Include a minimal reproducible example and your environment details.

## License

By contributing, you agree that your contributions will be licensed under the [MIT License](LICENSE).
