#!/usr/bin/env python3
"""Add or replace three extra login PINs (bcrypt) for an existing user in auth_users.json.

Usage:
  cd ai_stock_investor && python3 set_extra_pins.py YOUR_USERNAME

Or set the same PIN for all three via environment (e.g. 11111):
  AUTH_PIN_VALUE=11111 python3 set_extra_pins.py YOUR_USERNAME

Otherwise you will be prompted three times.
"""
from __future__ import annotations

import getpass
import json
import os
import sys
from pathlib import Path

try:
    import bcrypt
except ImportError:
    print("Install: pip install bcrypt", file=sys.stderr)
    sys.exit(1)

APP_DIR = Path(__file__).resolve().parent
AUTH_PATH = APP_DIR / "auth_users.json"


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python3 set_extra_pins.py USERNAME", file=sys.stderr)
        sys.exit(1)
    un = sys.argv[1].strip()
    if not un:
        print("Empty username.", file=sys.stderr)
        sys.exit(1)
    if not AUTH_PATH.is_file():
        print(f"Missing {AUTH_PATH}", file=sys.stderr)
        sys.exit(1)

    data = json.loads(AUTH_PATH.read_text(encoding="utf-8"))
    users = data.get("users") or {}
    if un not in users or not isinstance(users[un], dict):
        print(f"User not found: {un}", file=sys.stderr)
        sys.exit(1)

    same = (os.environ.get("AUTH_PIN_VALUE") or "").strip()
    if same:
        p1 = p2 = p3 = same
        print(f"Using AUTH_PIN_VALUE for all three codes ({len(same)} chars).")
    else:
        p1 = getpass.getpass("Extra code 1: ")
        p2 = getpass.getpass("Extra code 2: ")
        p3 = getpass.getpass("Extra code 3: ")
    if not all((p1, p2, p3)):
        print("All three codes required.", file=sys.stderr)
        sys.exit(1)
    for i, x in enumerate((p1, p2, p3), start=1):
        if len(x) < 4 or len(x) > 32:
            print(f"Code {i} must be 4–32 characters.", file=sys.stderr)
            sys.exit(1)

    users[un]["extra_pins_bcrypt"] = [
        bcrypt.hashpw(p1.encode("utf-8"), bcrypt.gensalt(rounds=12)).decode("utf-8"),
        bcrypt.hashpw(p2.encode("utf-8"), bcrypt.gensalt(rounds=12)).decode("utf-8"),
        bcrypt.hashpw(p3.encode("utf-8"), bcrypt.gensalt(rounds=12)).decode("utf-8"),
    ]
    data["users"] = users
    AUTH_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"✓ Updated extra codes for {un} in {AUTH_PATH}")


if __name__ == "__main__":
    main()
