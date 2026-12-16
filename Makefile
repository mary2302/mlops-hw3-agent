.PHONY: env up migrate seed index search context health down test test-storage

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

health:
	docker compose ps
	@docker compose exec -T domain python -c "from urllib.request import urlopen; print(urlopen('http://localhost:8000/health', timeout=3).read().decode())"
	@docker compose exec -T agent python -c "from urllib.request import urlopen; print(urlopen('http://localhost:8000/health', timeout=3).read().decode())"

test: env
	TEST_API=1 TEST_STORAGE=1 uv run --locked python -m pytest -q tests

down:
	docker compose down

test-storage: env
	TEST_STORAGE=1 uv run --locked pytest -q tests/integration/test_storage.py
