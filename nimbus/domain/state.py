"""Validated input contract for service_state.json, version 1."""

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, NonNegativeInt, model_validator


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_min_length=1)


class AccountData(Record):
    tenant_id: str
    name: str
    plan: str
    region: str
    storage_used_gib: NonNegativeInt
    storage_limit_gib: NonNegativeInt


class IdentityData(Record):
    user_id: str
    tenant_id: str
    role: Literal["user", "operator"]


class ServiceStatusData(Record):
    service_id: str
    region: str
    status: Literal["operational", "degraded", "outage"]
    incident_id: str | None
    description: str


class TicketData(Record):
    ticket_id: str
    user_id: str
    tenant_id: str
    service_id: str
    subject: str
    description: str
    priority: Literal["P1", "P2", "P3"]
    status: str


class ServiceState(Record):
    schema_version: Literal[1]
    accounts: list[AccountData]
    identities: list[IdentityData]
    service_statuses: list[ServiceStatusData]
    tickets: list[TicketData]

    @model_validator(mode="after")
    def validate_references(self) -> Self:
        regions = {a.tenant_id: a.region for a in self.accounts}
        owners = {u.user_id: u.tenant_id for u in self.identities}
        services = {(s.service_id, s.region) for s in self.service_statuses}
        if len(regions) != len(self.accounts) or len(owners) != len(self.identities):
            raise ValueError("Duplicate tenant or user")
        if len(services) != len(self.service_statuses):
            raise ValueError("Duplicate service status for region")
        if len({t.ticket_id for t in self.tickets}) != len(self.tickets):
            raise ValueError("Duplicate ticket")
        if not set(owners.values()) <= regions.keys():
            raise ValueError("Unknown tenant for identity")
        for ticket in self.tickets:
            if owners.get(ticket.user_id) != ticket.tenant_id:
                raise ValueError("Invalid ticket owner")
            if (ticket.service_id, regions[ticket.tenant_id]) not in services:
                raise ValueError("Unknown service in ticket owner's region")
        return self
