.PHONY: install run test lint security ingest eval docker

install:
	python -m pip install -r requirements-dev.txt

run:
	streamlit run app.py

test:
	pytest -q

lint:
	ruff check .

security:
	bandit -r app.py revy scripts -ll
	pip-audit -r requirements.txt

ingest:
	python scripts/ingest_knowledge.py

eval:
	python scripts/evaluate_rag.py --dataset eval/sample_ragas.json

docker:
	docker compose up --build
