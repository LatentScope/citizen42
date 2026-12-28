UV ?= uv
RUN = $(UV) run --python 3.12 --no-sync
.PHONY: check install lint test integration build serve verify

check: lint test

install:
	$(UV) sync --python 3.12 --locked --extra dev

lint: install
	$(RUN) ruff check .
	$(RUN) ruff format --check .
	$(RUN) mypy citizen42

test: install
	HF_HUB_OFFLINE=1 $(RUN) pytest -q -m 'not integration' --cov=citizen42 --cov=scripts --cov-report=term-missing

integration: install
	$(RUN) pytest -q -m integration

build: install
	$(UV) build --python 3.12

serve: install
	$(RUN) python -m uvicorn citizen42.api:app --host 127.0.0.1 --port 8000

verify: install
	@test -n "$(CAPTURE)" || { echo 'Set CAPTURE to a local NPZ path'; exit 2; }
	$(RUN) python scripts/verify_capture.py "$(CAPTURE)"
