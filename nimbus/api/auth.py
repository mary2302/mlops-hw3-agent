"""Resolve opaque training credentials without trusting client identity fields."""

from collections.abc import Mapping
from typing import Annotated

from fastapi import Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

TOKEN_PREFIX = "NIMBUS_TOKEN_"
bearer = HTTPBearer(auto_error=False)


def load_tokens(env: Mapping[str, str]) -> dict[str, str]:
    """Each NIMBUS_TOKEN_<user_id> maps one secret to one user."""
    tokens = {}
    for key, token in env.items():
        if not key.startswith(TOKEN_PREFIX):
            continue
        user_id = key.removeprefix(TOKEN_PREFIX)
        if not user_id or not token or not token.isascii() or any(c.isspace() for c in token):
            raise ValueError("Invalid user token configuration")
        if token in tokens:
            raise ValueError("User tokens must be unique")
        tokens[token] = user_id
    if not tokens:
        raise ValueError("No user tokens configured")
    return tokens


def unauthorized() -> HTTPException:
    return HTTPException(401, "Invalid credentials", headers={"WWW-Authenticate": "Bearer"})


async def authenticated_user(
    request: Request,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
) -> str:
    if credentials is None or len(request.headers.getlist("authorization")) != 1:
        raise unauthorized()
    user_id = request.app.state.tokens.get(credentials.credentials)
    if user_id is None:
        raise unauthorized()
    return user_id
