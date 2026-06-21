# Release helpers for lvm-optimizer (see detailed_plan.md §9.3 and RELEASING.md).
# Version is derived from git tags via setuptools-scm, so tag before building.
.PHONY: help version clean build check testpypi pypi

help:
	@echo "make version   - print the version setuptools-scm will use"
	@echo "make build     - clean + build sdist and wheel into dist/"
	@echo "make check     - build + twine check dist/*"
	@echo "make testpypi  - check + upload to TestPyPI"
	@echo "make pypi      - check + upload to PyPI"
	@echo "make clean     - remove build artifacts"

version:
	python -m setuptools_scm

clean:
	rm -rf dist build src/*.egg-info

build: clean
	python -m build

check: build
	twine check dist/*

testpypi: check
	twine upload --repository testpypi dist/*

pypi: check
	twine upload dist/*
