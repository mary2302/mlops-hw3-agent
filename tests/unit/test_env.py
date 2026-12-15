from tools.prepare_env import prepare_env


def test_preserve_existing_credentials(tmp_path):
    target = tmp_path / ".env"
    target.write_text("POSTGRES_PASSWORD=existing")
    (tmp_path / ".env.example").write_text("POSTGRES_PASSWORD=\nAGENT_DB_PASSWORD=\n")
    prepare_env(tmp_path)
    first = target.read_text()
    assert first.startswith("POSTGRES_PASSWORD=existing\nAGENT_DB_PASSWORD=")
    assert len(first.strip().split("=")[-1]) == 64
    prepare_env(tmp_path)
    assert first == target.read_text()


def test_generated_tokens_are_distinct_and_stable(tmp_path):
    (tmp_path / ".env.example").write_text("ALICE_TOKEN=\nANTON_TOKEN=\n")
    prepare_env(tmp_path)
    first = (tmp_path / ".env").read_text()
    tokens = {line.split("=")[1] for line in first.splitlines()}
    assert len(tokens) == 2
    assert all(len(token) == 64 for token in tokens)
    prepare_env(tmp_path)
    assert (tmp_path / ".env").read_text() == first
