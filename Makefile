.PHONY: setup dev dev-mock lint format typecheck test eval audit check docker-build docker-build-api

setup:
	uv sync --group dev

dev:
	uv run uvicorn fnd.api:app --reload

dev-mock:
	FND_MOCK=1 uv run uvicorn fnd.api:app --reload

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff format .

typecheck:
	uv run mypy fnd scripts

test:
	uv run pytest --cov=fnd --cov-report=term-missing --cov-fail-under=90

eval:
	uv run python -m fnd.eval

audit:
	tmpfile=$$(mktemp) && trap 'rm -f "$$tmpfile"' EXIT && uv export --quiet --frozen --no-hashes --no-emit-project -o "$$tmpfile" && uvx pip-audit -r "$$tmpfile"

check: lint typecheck test eval

IMAGE_TAG ?= 0.2.2

docker-build:
	docker build -t fnd:$(IMAGE_TAG) .

docker-build-api:
	docker build --target serve -t fnd-api:$(IMAGE_TAG) .
