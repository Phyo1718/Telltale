PY ?= .venv/bin/python

.PHONY: lint test data report
lint:
	$(PY) -m ruff check . && $(PY) -m ruff format --check .
test:
	$(PY) -m pytest -q
data:
	$(PY) scripts/generate_dataset.py
report:
	$(PY) -m telltale.cli analyze data/samples/run01.parquet --out site/index.html --no-open
