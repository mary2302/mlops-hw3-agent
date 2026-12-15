import pytest

from nimbus.api.auth import load_tokens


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
