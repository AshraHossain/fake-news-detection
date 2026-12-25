.PHONY: setup dev dev-mock lint format typecheck test eval audit build smoke-wheel check docker-build docker-build-api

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

build:
	uv build

smoke-wheel:
	tmpdir=$$(mktemp -d) && trap 'rm -rf "$$tmpdir"' EXIT && uv build --out-dir "$$tmpdir" && python3 -c "import glob,tarfile,zipfile; whl=glob.glob('$$tmpdir/*.whl')[0]; sdist=glob.glob('$$tmpdir/*.tar.gz')[0]; w=set(zipfile.ZipFile(whl).namelist()); assert 'fnd/py.typed' in w and 'fnd/static/index.html' in w, w; s=tarfile.open(sdist).getnames(); bad=[n for n in s if any(x in n for x in ('/.agents/','/.claude/','/graphify-out/','/AGENTS.md'))]; assert not bad, bad; print(f'Wheel ({len(w)} files) & clean sdist ({len(s)} files) verified')" && (cd /tmp && uv run --isolated --no-project --with "$$tmpdir"/*.whl fnd --version && uv run --isolated --no-project --with "$$tmpdir"/*.whl fnd predict --mock --text "SHOCKING: secret plot revealed that officials refuse to report." && uv run --isolated --no-project --with "$$tmpdir"/*.whl python -c "import fnd.api; from fnd.adapters.paths import resolve_state_dir; assert 'site-packages' not in str(resolve_state_dir()); assert 'fake' in fnd.api._load_ui_html(); print('Isolated wheel runtime verified')")

check: lint typecheck test eval

IMAGE_TAG ?= 0.3.0

docker-build:
	docker build -t fnd:$(IMAGE_TAG) .

docker-build-api:
	docker build --target serve -t fnd-api:$(IMAGE_TAG) .
