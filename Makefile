.PHONY: install test lint ingest run evals evals-guard docker ingest-docker k8s

install:        ## Create a venv and install everything
	python -m venv .venv && . .venv/bin/activate && pip install -e ".[dev]"

test:           ## Unit + graph tests (no API key needed)
	pytest -q

lint:
	ruff check . && ruff format --check .

ingest:         ## Download MedlinePlus topics and build the vector index
	python -m app.ingest

run:            ## Start the API on http://localhost:8000
	uvicorn app.api:app --reload

evals:          ## Full eval run (calls the LLM; ~120 questions)
	python -m evals.run_evals --judge

evals-guard:    ## Guardrail-only eval (free, no LLM)
	python -m evals.run_evals --guard-only

docker:
	docker build -t careguide-agent:local .

ingest-docker:  ## Build the index inside the compose volume
	docker compose run --rm app python -m app.ingest

k8s:            ## Deploy to the current kubectl context
	kubectl apply -k k8s/
