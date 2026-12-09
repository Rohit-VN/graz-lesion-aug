PY ?= $(shell [ -x .venv/bin/python ] && echo .venv/bin/python || echo python3)
export GLA_PATHS ?= configs/paths_auto.yaml
export PYTHONPATH := src:$(PYTHONPATH)

.PHONY: test smoke lock
test:
	$(PY) -m pytest -q tests

smoke:
	$(PY) -m gla.cli --help

lock:
	pip freeze > env/requirements.lock.txt
