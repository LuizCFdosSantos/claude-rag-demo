.PHONY: install install-dev run index test test-unit test-integration test-e2e test-cov lint docker-up docker-down docker-logs clean

VENV = .venv
PYTHON = $(VENV)/bin/python
PIP = $(VENV)/bin/pip

install:
	$(PIP) install -r requirements.txt

install-dev: install
	$(PIP) install -r requirements-test.txt

run:
	$(VENV)/bin/uvicorn main:app --reload --host 0.0.0.0 --port 8000

index:
	$(PYTHON) -c "from rag.indexer import index_documents; n = index_documents(); print(f'Indexed {n} chunks')"

test:
	$(VENV)/bin/pytest -v

test-unit:
	$(VENV)/bin/pytest -v -m unit

test-integration:
	$(VENV)/bin/pytest -v -m integration

test-e2e:
	$(VENV)/bin/pytest -v -m e2e

test-cov:
	$(VENV)/bin/pytest --cov=rag --cov-report=html --cov-report=term-missing

lint:
	$(VENV)/bin/ruff check . || true
	$(VENV)/bin/mypy rag/ || true

docker-up:
	docker-compose up -d --build

docker-down:
	docker-compose down

docker-logs:
	docker-compose logs -f

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
	rm -rf .pytest_cache htmlcov .coverage chroma_db
