.PHONY: env up migrate seed index search context demo-model demo-tools ask ask-stream history remember recall forget find-memory reindex-memory health down test test-storage release-check load

env:
	python3 tools/prepare_env.py

migrate: env
	docker compose build migrate
	docker compose up -d --wait postgres
	docker compose run --rm --no-deps migrate

up: migrate
	docker compose up -d --wait

seed:
	docker compose exec -T domain python -m nimbus.seed < data/service_state.json

index:
	docker compose exec -T agent python -m nimbus.agent.index < data/knowledge.jsonl

search:
	@docker compose exec -T agent python -m nimbus.agent.retrieval

context:
	@docker compose exec -T agent python -m nimbus.agent.sources

demo-model:
	@docker compose exec -T agent python -m nimbus.agent.model_demo

demo-tools:
	@docker compose exec -T domain sh -ec 'printf "%s" "$$NIMBUS_TOKEN_alice"' | \
	  docker compose exec -T agent python -m nimbus.agent.tool_demo

ask ask-stream history remember recall forget find-memory:
	@docker compose exec -T -e DIALOG_ID -e MEMORY_KEY agent python -m nimbus.agent.cli $@

reindex-memory:
	@docker compose exec -T agent python -m nimbus.agent.memory

health:
	docker compose ps
	@docker compose exec -T domain python -c "from urllib.request import urlopen; print(urlopen('http://localhost:8000/health', timeout=3).read().decode())"
	@docker compose exec -T agent python -c "from urllib.request import urlopen; print(urlopen('http://localhost:8000/health', timeout=3).read().decode())"

test: env
	TEST_API=1 TEST_STORAGE=1 uv run --locked python -m pytest -q tests

release-check:
	python3 tools/validate_data.py
	uv lock --check
	GROQ_API_KEY='' $(MAKE) test

LOAD_DIR ?= results/load-h1
load: env
	uv run --locked python -m tools.load "$(LOAD_DIR)"

down:
	docker compose down

test-storage: env
	TEST_STORAGE=1 uv run --locked pytest -q tests/integration/test_storage.py
