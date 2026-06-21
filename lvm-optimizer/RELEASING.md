# Releasing `lvm-optimizer`

Version is derived from git tags by **setuptools-scm**, so the only source of the
version number is the tag. Do all of this *after* your own final verification.

## 0. One-time: make it a git repo

```bash
cd /home/gtm/2026/lvm-optimizer
git init
git add -A
git commit -m "lvm_optimizer v1 scaffold"
```

This is its own repo, so plain `v*` tags are used (pyproject is already configured).
If you ever vendor it into another repo as a subfolder, switch to prefixed tags per
detailed_plan.md §9.1.

## 1. Tag the release

```bash
git tag v0.1.0
python -m setuptools_scm      # sanity-check: should print 0.1.0   (or: make version)
```

## 2. Build + check

```bash
pip install -e ".[dev]"       # build, twine
make build                    # -> dist/*.whl, dist/*.tar.gz   (or: python -m build)
make check                    # twine check dist/*
```

## 3. TestPyPI, then a clean-venv smoke test

```bash
make testpypi                 # twine upload --repository testpypi dist/*

python -m venv /tmp/lvmo-test && . /tmp/lvmo-test/bin/activate
pip install --index-url https://test.pypi.org/simple/ \
            --extra-index-url https://pypi.org/simple/ "lvm-optimizer[quality]"
python -c "import lvm_optimizer as lvmo; print(lvmo.__version__, lvmo.available_levers())"
deactivate
```

## 4. PyPI

```bash
make pypi                     # twine upload dist/*
```

> Requires `~/.pypirc` (or `TWINE_USERNAME=__token__` / `TWINE_PASSWORD=<token>`).
> GitHub Actions trusted publishing (OIDC) is intentionally not set up yet.
