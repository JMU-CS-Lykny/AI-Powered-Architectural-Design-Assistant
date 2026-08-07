.PHONY: help install install-dev lint format check precommit-install precommit test test-cov run api worker frontend docker-up docker-down docker-build clean

help:
	@echo "AI Architectural Design Assistant"
	@echo ""
	@echo "  make install            Install core dependencies"
	@echo "  make install-dev        Install with dev extras + pre-commit hooks"
	@echo "  make format             Auto-format with ruff"
	@echo "  make lint               Run ruff check + format --check + mypy"
	@echo "  make test               Run pytest"
	@echo "  make check              Lint + test (same gate as pre-commit / CI)"
	@echo "  make precommit-install  Install git pre-commit hooks"
	@echo "  make precommit          Run all pre-commit hooks on the repo"
	@echo "  make test-cov           Run tests with coverage"
	@echo "  make api                Start FastAPI (local)"
	@echo "  make worker             Start Celery worker"
	@echo "  make frontend           Start Next.js frontend"
	@echo "  make docker-up          docker compose up --build"
	@echo "  make docker-down        docker compose down"
	@echo "  make clean              Remove caches and build artifacts"

install:
	pip install -e .

install-dev:
	pip install -e ".[dev,ml,llm]"
	pre-commit install

lint:
	ruff format --check app tests
	ruff check app tests
	mypy app --ignore-missing-imports

format:
	ruff format app tests
	ruff check --fix app tests

test:
	pytest tests -q

# Local gate matching GitHub CI lint + test (run before commit / PR)
check: lint test

precommit-install:
	pre-commit install

precommit:
	pre-commit run --all-files

test-cov:
	pytest tests --cov=app --cov-report=term-missing

api:
	uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

worker:
	celery -A app.workers.celery_app.celery worker --loglevel=info

frontend:
	cd frontend && npm run dev

docker-up:
	docker compose up --build

docker-down:
	docker compose down -v

docker-build:
	docker compose build

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .pytest_cache -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .mypy_cache -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .ruff_cache -exec rm -rf {} + 2>/dev/null || true
	rm -rf htmlcov .coverage dist build *.egg-info
