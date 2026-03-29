# Contributing to Excel Data Science Toolkit

Thank you for taking the time to contribute! This document explains how to get set up and what we expect from contributors.

---

## Getting Started

```bash
# 1. Fork the repo on GitHub, then clone your fork
git clone https://github.com/YOUR_USERNAME/excel-data-science.git
cd excel-data-science

# 2. Create a virtual environment
python -m venv venv
source venv/bin/activate        # macOS/Linux
venv\Scripts\activate           # Windows

# 3. Install dev dependencies
pip install -r requirements-dev.txt

# 4. Generate sample data
python data/samples/generate_samples.py

# 5. Run tests to verify setup
pytest tests/ -v
```

---

## Workflow

```
main          ← stable, protected
  └── develop ← integration branch
        └── feature/your-feature   ← your work
```

1. **Branch from `develop`**
   ```bash
   git checkout develop
   git pull origin develop
   git checkout -b feature/your-feature-name
   ```

2. **Write code + tests** — every new function needs at least one test.

3. **Run quality checks locally** before pushing:
   ```bash
   black src/ tests/ examples/
   isort src/ tests/ examples/
   flake8 src/ tests/ examples/ --max-line-length=100
   pytest tests/ -v --cov=src
   ```

4. **Commit with a clear message** following [Conventional Commits](https://www.conventionalcommits.org/):
   ```
   feat: add percentile_range method to StatisticalAnalyzer
   fix: correct deprecated fillna usage in data_loader
   docs: add ANOVA example to README
   test: add edge-case tests for empty DataFrame
   refactor: extract _build_features into a helper
   ```

5. **Open a Pull Request** against `develop`. Fill in the PR template.

---

## Code Standards

- **Style:** `black` formatting, `isort` import ordering
- **Docstrings:** Google-style with `Args`, `Returns`, `Example` sections
- **Type hints:** Required on all public function signatures
- **Tests:** `pytest` — aim for ≥ 85% coverage on new code
- **No hardcoded paths** — use `pathlib.Path` and relative references

---

## Reporting Bugs

Open a [GitHub Issue](https://github.com/yourusername/excel-data-science/issues) with:

- Python version and OS
- Minimal reproducible example
- Full traceback

---

## Feature Requests

Open an Issue tagged `enhancement`. Describe the use case, not just the feature.
