"""
Password rules for new passwords (setup + change-password). MFA stays in auth_security.

Five rules when complexity is on (default for internet-facing deploys):
  1. Minimum length (AUTH_PASSWORD_MIN_LENGTH, default 12; floor 5).
  2. At least one uppercase letter.
  3. At least one lowercase letter.
  4. At least one digit.
  5. At least one special character from a standard set.

Env:
  AUTH_PASSWORD_MIN_LENGTH   Default 12.
  AUTH_PASSWORD_REQUIRE_COMPLEX  1 = enforce rules 2–5 (default 1). Set 0 only for local dev.
"""
from __future__ import annotations

import os
import re
from typing import Final

_SPECIAL_CHARS: Final[frozenset[str]] = frozenset(
    '!@#$%^&*()_+-=[]{}|;:,.<>?/`~\'"'
)


def password_min_length() -> int:
    try:
        n = int(os.environ.get("AUTH_PASSWORD_MIN_LENGTH", "12"))
    except ValueError:
        return 12
    return max(5, min(128, n))


def password_require_complex() -> bool:
    return os.environ.get("AUTH_PASSWORD_REQUIRE_COMPLEX", "1").strip() in (
        "1",
        "true",
        "yes",
        "on",
    )


def validate_new_password(password: str) -> tuple[bool, str]:
    if not password:
        return False, "Password is required."
    ml = password_min_length()
    if len(password) < ml:
        return False, f"Password must be at least {ml} characters."

    if not password_require_complex():
        return True, "ok"

    if not re.search(r"[A-Z]", password):
        return False, "Password must include at least one uppercase letter."
    if not re.search(r"[a-z]", password):
        return False, "Password must include at least one lowercase letter."
    if not re.search(r"\d", password):
        return False, "Password must include at least one digit."
    if not any(c in _SPECIAL_CHARS for c in password):
        return False, "Password must include at least one special character (e.g. !@#$%)."

    return True, "ok"


def password_policy_summary() -> str:
    ml = password_min_length()
    if not password_require_complex():
        return f"Minimum length {ml} characters (complexity checks off)."
    return (
        f"Minimum {ml} chars; include upper, lower, digit, and one of: "
        + "".join(sorted(_SPECIAL_CHARS)[:24])
        + " …"
    )
