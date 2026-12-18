"""Different checkouts generate different DB credentials and must not share test volumes."""

from hashlib import sha256
from pathlib import Path

PROJECT = "nimbusdesk-check-" + sha256(str(Path.cwd().resolve()).encode()).hexdigest()[:12]
