PYTHON ?= python
EXPORT ?= export/tiny
VERSION ?= v1.0

.PHONY: test test-all release-zip

test:
	$(PYTHON) -m pytest -n 4 tests

test-all:
	$(PYTHON) -m pytest -n 4 tests -m "slow or not slow"

release-zip:
	$(PYTHON) package_release.py --export-dir $(EXPORT) --out dist/tinystories-30m-$(VERSION).zip
