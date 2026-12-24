# Python Packaging Best Practices

Modern Python projects use `pyproject.toml` instead of legacy `setup.py` files to declare package metadata, dependencies, and CLI entrypoints. Always isolate project dependencies inside a virtual environment such as `.venv` to prevent conflicts with global system packages.

For reliable CI pipelines, keep tests deterministic using temporary directories (`tmp_path` in pytest) and pin minimum compatible dependency versions in `requirements.txt` or `pyproject.toml`.
