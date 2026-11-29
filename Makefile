PY ?= .venv/bin/python

.PHONY: lint test data train bench report readme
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
	$(PY) -m telltale.cli site
readme:
	$(PY) scripts/update_readme.py
