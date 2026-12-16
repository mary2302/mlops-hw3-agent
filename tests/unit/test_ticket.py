import pytest
from pydantic import ValidationError

from nimbus.domain.tickets import TicketCreate


def test_ticket_fingerprint():
    fields = dict(service_id="upload", subject="Файл", description="Ошибка", priority="P2")
    payload = TicketCreate(**fields)
    assert payload.fingerprint() == TicketCreate(**dict(reversed(fields.items()))).fingerprint()
    for key, value in (("service_id", "auth"), ("subject", "Вход"),
                       ("description", "Сбой"), ("priority", "P3")):
        changed = TicketCreate(**{**fields, key: value})
        assert changed.fingerprint() != payload.fingerprint()


@pytest.mark.parametrize("change", [
    {"priority": "P4"}, {"subject": "   "}, {"description": ""},
    {"service_id": "x/y"}, {"user_id": "alice"}, {"confirmed": True},
])
def test_invalid_ticket(change):
    fields = dict(service_id="upload", subject="Файл", description="Ошибка", priority="P2")
    with pytest.raises(ValidationError):
        TicketCreate(**{**fields, **change})
