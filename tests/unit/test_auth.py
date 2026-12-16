import pytest

from nimbus.api.auth import load_tokens
from nimbus.api.domain import app


def test_only_user_credentials_are_accepted():
    env = {"NIMBUS_TOKEN_alice": "opaque", "POSTGRES_PASSWORD": "other"}
    assert load_tokens(env) == {"opaque": "alice"}


@pytest.mark.parametrize("env", [
    {},
    {"NIMBUS_TOKEN_alice": ""},
    {"NIMBUS_TOKEN_alice": "a b"},
    {"NIMBUS_TOKEN_alice": "shared", "NIMBUS_TOKEN_boris": "shared"},
])
def test_invalid_token_configuration_is_rejected(env):
    with pytest.raises(ValueError):
        load_tokens(env)


def test_openapi_requires_both_credentials_only_for_writes():
    paths = app.openapi()["paths"]
    assert paths["/tickets"]["post"]["security"] == [{"HTTPBearer": [], "APIKeyHeader": []}]
    assert paths["/tickets/{ticket_id}"]["get"]["security"] == [{"HTTPBearer": []}]
    assert not paths["/health"]["get"].get("security")
