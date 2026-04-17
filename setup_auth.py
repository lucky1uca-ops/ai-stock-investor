#!/usr/bin/env python3
"""Create auth_users.json with bcrypt password hash + random TOTP secret.

Usage:
  cd ai_stock_investor && python3 setup_auth.py

Then add the printed base32 secret to Google Authenticator / Authy (or scan if you use a QR tool).

Password rules: see password_policy.py (env AUTH_PASSWORD_MIN_LENGTH, AUTH_PASSWORD_REQUIRE_COMPLEX).
"""
from __future__ import annotations

import getpass
import json
import sys
from pathlib import Path

try:
    import bcrypt
    import pyotp
except ImportError:
    print("Install: pip install bcrypt pyotp", file=sys.stderr)
    sys.exit(1)

from password_policy import password_policy_summary, validate_new_password

APP_DIR = Path(__file__).resolve().parent
OUT = APP_DIR / "auth_users.json"


def main() -> None:
    print("AI Stock Investor — secure login setup (bcrypt + TOTP MFA)\n")
    print(f"Policy: {password_policy_summary()}\n")
    username = (input("Username [admin]: ").strip() or "admin")
    pw = getpass.getpass("Password: ")
    pw2 = getpass.getpass("Password again: ")
    if pw != pw2:
        print("Passwords do not match.", file=sys.stderr)
        sys.exit(1)
    ok, msg = validate_new_password(pw)
    if not ok:
        print(msg, file=sys.stderr)
        sys.exit(1)

    print(
        "\nThree extra codes (after TOTP at each login). "
        "4–32 characters each — or leave ALL blank to skip.\n"
    )
    ep1 = getpass.getpass("Extra code 1: ")
    ep2 = getpass.getpass("Extra code 2: ")
    ep3 = getpass.getpass("Extra code 3: ")
    if any((ep1, ep2, ep3)) and not all((ep1, ep2, ep3)):
        print("Enter all three extra codes, or leave all three empty.", file=sys.stderr)
        sys.exit(1)
    if any(len(x) < 4 or len(x) > 32 for x in (ep1, ep2, ep3) if all((ep1, ep2, ep3))):
        print("Each extra code must be 4–32 characters.", file=sys.stderr)
        sys.exit(1)

    secret = pyotp.random_base32()
    pw_hash = bcrypt.hashpw(pw.encode("utf-8"), bcrypt.gensalt(rounds=12)).decode("utf-8")

    user_obj: dict = {
        "password_bcrypt": pw_hash,
        "totp_secret_base32": secret,
    }
    if all((ep1, ep2, ep3)):
        user_obj["extra_pins_bcrypt"] = [
            bcrypt.hashpw(ep1.encode("utf-8"), bcrypt.gensalt(rounds=12)).decode("utf-8"),
            bcrypt.hashpw(ep2.encode("utf-8"), bcrypt.gensalt(rounds=12)).decode("utf-8"),
            bcrypt.hashpw(ep3.encode("utf-8"), bcrypt.gensalt(rounds=12)).decode("utf-8"),
        ]

    data = {
        "_comment": "Keep this file private. Do not commit to git.",
        "users": {
            username: user_obj,
        },
    }
    OUT.write_text(json.dumps(data, indent=2), encoding="utf-8")

    totp = pyotp.TOTP(secret)
    uri = totp.provisioning_uri(name=username, issuer_name="AI Stock Investor")

    print(f"\n✓ Wrote {OUT}\n")
    print("--- Add to your authenticator app ---")
    print(f"Secret (base32): {secret}")
    print(f"otpauth URI:\n{uri}\n")
    print("Google Authenticator: + → Enter a setup key → Account name + secret above.")


if __name__ == "__main__":
    main()
