PY ?= python3

.PHONY: install test smoke lint clean

install:
	$(PY) -m pip install --break-system-packages -r requirements.txt

test:
	$(PY) -m pytest -q

smoke:
	$(PY) scripts/smoke.py

lint:
	$(PY) -m compileall -q src scripts tests

clean:
	rm -rf results/smoke/*.json .pytest_cache
