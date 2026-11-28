PY ?= .venv/bin/python

.PHONY: lint test data train bench report
lint:
	$(PY) -m ruff check . && $(PY) -m ruff format --check .
test:
	$(PY) -m pytest -q
data:
	$(PY) scripts/generate_dataset.py
train:
	$(PY) scripts/train.py
bench:
	$(PY) -m telltale.benchmark
report:
	$(PY) -m telltale.cli analyze data/samples/run04.parquet --out site/index.html --no-open
