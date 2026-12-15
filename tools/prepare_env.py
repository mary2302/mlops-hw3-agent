"""Add missing local defaults without changing existing credentials."""

import os
import secrets
from pathlib import Path


def prepare_env(directory: Path) -> None:
    target = directory / ".env"
    current = target.read_text() if target.exists() else ""
    keys = {line.partition("=")[0].strip() for line in current.splitlines()}
    additions = []
    for line in (directory / ".env.example").read_text().splitlines():
        key, separator, value = line.partition("=")
        if separator and key not in keys and not key.startswith("#"):
            if key.endswith(("_PASSWORD", "_TOKEN")) and not value:
                value = secrets.token_hex(32)
            additions.append(f"{key}={value}")
    if additions:
        with target.open("a") as output:
            if current and not current.endswith("\n"):
                output.write("\n")
            output.write("\n".join(additions) + "\n")


if __name__ == "__main__":
    os.umask(0o077)
    prepare_env(Path.cwd())
