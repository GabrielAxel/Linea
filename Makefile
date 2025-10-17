.PHONY: bootstrap up down fmt test

bootstrap:
	python3 -m venv .venv
	. .venv/bin/activate && pip install --upgrade pip
	. .venv/bin/activate && pip install -r requirements.txt

up:
	docker compose up --build

down:
	docker compose down -v

fmt:
	python3 -m pip install --upgrade --quiet ruff
	ruff check --fix . || true

test:
	pytest -q
