import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from nimbus.domain.state import ServiceState


@pytest.fixture
def snapshot():
    return json.loads(Path("data/service_state.json").read_text())


def test_supplied_snapshot(snapshot):
    state = ServiceState.model_validate(snapshot)
    assert state.model_dump() == snapshot


@pytest.mark.parametrize(
    "key", ["accounts", "identities", "service_statuses", "tickets"]
)
def test_duplicate_keys(snapshot, key):
    snapshot[key].append(snapshot[key][0])
    with pytest.raises(ValidationError, match="Duplicate"):
        ServiceState.model_validate(snapshot)


def test_ticket_owner_must_match_organization(snapshot):
    snapshot["tickets"][0]["tenant_id"] = "other"
    with pytest.raises(ValidationError, match="Invalid ticket owner"):
        ServiceState.model_validate(snapshot)


def test_service_must_exist_in_region(snapshot):
    snapshot["tickets"][0]["service_id"] = "missing"
    with pytest.raises(ValidationError, match="Unknown service"):
        ServiceState.model_validate(snapshot)


def test_unsupported_version(snapshot):
    snapshot["schema_version"] = 2
    with pytest.raises(ValidationError, match="schema_version"):
        ServiceState.model_validate(snapshot)
