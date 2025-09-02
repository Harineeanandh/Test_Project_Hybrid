.PHONY: setup run test fmt

setup:
	python3 -m venv .venv && \
	. .venv/bin/activate || . .venv/Scripts/activate && \
	pip install -U pip && pip install -r requirements.txt && \
	python3 -m nltk.downloader punkt

run:
	uvicorn app.main:app --reload

test:
	pytest -q

fmt:
	ruff check . --fix || true
