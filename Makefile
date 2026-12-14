.PHONY: env up health down

env: .env

.env:
	@umask 077 && python3 -c 'from pathlib import Path; import secrets; template = Path(".env.example").read_text(); open(".env", "x").write(template.replace("POSTGRES_PASSWORD=", "POSTGRES_PASSWORD=" + secrets.token_hex(32)))'

up: env
	docker compose up -d --wait

health:
	docker compose ps
	docker compose exec -T postgres sh -ec 'psql -U "$$POSTGRES_USER" -d "$$POSTGRES_DB" -c "SELECT 1"'
	docker compose exec -T qdrant bash -ec 'exec 3<>/dev/tcp/127.0.0.1/6333; printf "GET /readyz HTTP/1.0\r\nHost: localhost\r\n\r\n" >&3; read -r protocol status rest <&3; echo "Qdrant HTTP $$status"; test "$$status" = 200'

down:
	docker compose down

.PHONY: test-storage
test-storage: env
	TEST_STORAGE=1 uv run --locked pytest -q tests/integration/test_storage.py
