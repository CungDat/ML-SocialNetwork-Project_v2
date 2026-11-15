# Vỏ mỏng gọi tasks.py (Windows không có make: dùng `python tasks.py <lệnh>` trực tiếp).
PY ?= python

.PHONY: install test smoke lint clean

install:
	$(PY) tasks.py install

test:
	$(PY) tasks.py test

smoke:
	$(PY) tasks.py smoke

lint:
	$(PY) tasks.py lint

clean:
	$(PY) tasks.py clean
