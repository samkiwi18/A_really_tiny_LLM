PYTHON ?= python
EXPORT ?= export/tiny
VERSION ?= v1.0

.PHONY: test release-zip

test:
	$(PYTHON) -m pytest -v tests

release-zip:
	$(PYTHON) package_release.py --export-dir $(EXPORT) --out dist/tinystories-30m-$(VERSION).zip
