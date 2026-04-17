"""
Secure login: bcrypt password hashes + TOTP MFA (Google Authenticator / Authy).

Setup:
  1. pip install bcrypt pyotp itsdangerous extra-streamlit-components
  2. python setup_auth.py   # creates auth_users.json with hash + TOTP secret
  3. Set AUTH_SECRET_KEY (stay logged in across refreshes — see below).

Env:
  AUTH_DISABLED=1     Skip login (local dev only — do not use on exposed servers).
  AUTH_SECRET_KEY     Long random string; required for persistent sessions (cookies).
                      Generate: python -c "import secrets; print(secrets.token_hex(32))"
  AUTH_SESSION_DAYS   Cookie + token max age in days (default: 30).
  AUTH_COOKIE_SECURE  Set to 1 when serving over HTTPS so the session cookie is Secure-only.
  AUTH_MAX_FAILS      Failed logins before lockout (default: 5).
  AUTH_LOCKOUT_MINUTES  Lockout duration (default: 15).

Password policy (see password_policy.py):
  AUTH_PASSWORD_MIN_LENGTH       Default 12 (minimum 5).
  AUTH_PASSWORD_REQUIRE_COMPLEX  1 = require upper, lower, digit, special (default 1).

Three extra PINs (after password + TOTP):
  Option A — Per user in auth_users.json: extra_pins_bcrypt = [hash1, hash2, hash3] (see setup_auth.py).
  Option B — Env: AUTH_PIN_1, AUTH_PIN_2, AUTH_PIN_3 (all set = require three codes for every user).
"""
from __future__ import annotations

import hmac
import json
import os
import time
from pathlib import Path
from typing import Any

import streamlit as st

try:
    import bcrypt
except ImportError:
    bcrypt = None  # type: ignore[misc, assignment]

try:
    import pyotp
except ImportError:
    pyotp = None  # type: ignore[misc, assignment]

try:
    from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer
except ImportError:
    URLSafeTimedSerializer = None  # type: ignore[misc, assignment]
    BadSignature = SignatureExpired = Exception  # type: ignore[misc, assignment]

try:
    import extra_streamlit_components as stx
except ImportError:
    stx = None  # type: ignore[misc, assignment]

from password_policy import password_policy_summary, validate_new_password

APP_DIR = Path(__file__).resolve().parent
AUTH_USERS_PATH = APP_DIR / "auth_users.json"

# Signed session cookie (HttpOnly not available from Streamlit; value is signed server-side).
COOKIE_NAME = "asi_session_v1"
TOKEN_SALT = "asi-auth-v1"

def _max_fails() -> int:
    try:
        return max(3, min(30, int(os.environ.get("AUTH_MAX_FAILS", "5"))))
    except ValueError:
        return 5


def _lockout_sec() -> int:
    try:
        m = int(os.environ.get("AUTH_LOCKOUT_MINUTES", "15"))
        return max(60, min(24 * 3600, m * 60))
    except ValueError:
        return 15 * 60


def auth_dependencies_ok() -> bool:
    return bcrypt is not None and pyotp is not None


def is_auth_disabled_by_env() -> bool:
    return os.environ.get("AUTH_DISABLED", "").strip() in ("1", "true", "yes", "on")


def auth_file_exists() -> bool:
    return AUTH_USERS_PATH.is_file() and AUTH_USERS_PATH.stat().st_size > 0


def has_configured_users() -> bool:
    if not auth_file_exists():
        return False
    try:
        data = json.loads(AUTH_USERS_PATH.read_text(encoding="utf-8"))
        users = data.get("users") or {}
        return isinstance(users, dict) and len(users) > 0
    except (json.JSONDecodeError, OSError):
        return False


def is_auth_required() -> bool:
    if is_auth_disabled_by_env():
        return False
    if os.environ.get("AUTH_REQUIRED", "").strip() in ("0", "false", "no", "off"):
        return has_configured_users()
    return has_configured_users()


def signing_secret_configured() -> bool:
    return bool((os.environ.get("AUTH_SECRET_KEY") or "").strip())


def _session_days() -> int:
    try:
        d = int(os.environ.get("AUTH_SESSION_DAYS", "30"))
        return max(1, min(365, d))
    except ValueError:
        return 30


def _session_seconds() -> int:
    return _session_days() * 86400


def _cookie_secure_flag() -> bool | None:
    if os.environ.get("AUTH_COOKIE_SECURE", "").strip() in ("1", "true", "yes", "on"):
        return True
    return None


def _serializer() -> URLSafeTimedSerializer:
    if URLSafeTimedSerializer is None:
        raise RuntimeError("itsdangerous is not installed")
    secret = (os.environ.get("AUTH_SECRET_KEY") or "").strip()
    if len(secret) < 16:
        raise RuntimeError("AUTH_SECRET_KEY must be at least 16 characters")
    return URLSafeTimedSerializer(secret, salt=TOKEN_SALT)


def create_persistent_token(username: str) -> str:
    return _serializer().dumps({"u": username.strip()})


def verify_persistent_token(token: str) -> str | None:
    if not URLSafeTimedSerializer or not token:
        return None
    try:
        data = _serializer().loads(token, max_age=_session_seconds())
    except (BadSignature, SignatureExpired, RuntimeError):
        return None
    u = data.get("u") if isinstance(data, dict) else None
    if not u or not isinstance(u, str):
        return None
    u = u.strip()
    return u if u else None


def persistent_cookie_supported() -> bool:
    return stx is not None and URLSafeTimedSerializer is not None


def get_auth_cookie_manager() -> Any | None:
    """Browser cookie bridge; one CookieManager per Streamlit session (cannot use @st.cache_resource — widgets)."""
    if not stx:
        return None
    if "_auth_cookie_manager" not in st.session_state:
        st.session_state["_auth_cookie_manager"] = stx.CookieManager(key="ai_investor_auth_cm")
    return st.session_state["_auth_cookie_manager"]


def restore_session_from_cookie(cm: Any) -> None:
    """If session is empty but a valid signed cookie exists, restore _auth_user."""
    if current_user():
        return
    if cm is None or not signing_secret_configured() or not persistent_cookie_supported():
        return
    # CookieManager caches cookies from __init__ (often {} before the iframe finishes).
    # get() does not refetch — must call get_all() first so the browser cookie is synced.
    raw = None
    try:
        if hasattr(cm, "get_all"):
            bag = cm.get_all(key="asi_cookie_sync")
            if isinstance(bag, dict):
                raw = bag.get(COOKIE_NAME)
        if not raw:
            raw = cm.get(COOKIE_NAME)
    except Exception:
        raw = None
    if not raw:
        return
    username = verify_persistent_token(str(raw))
    if not username:
        try:
            cm.delete(COOKIE_NAME, key="asi_del_bad")
        except Exception:
            pass
        return
    if not load_user_record(username):
        try:
            cm.delete(COOKIE_NAME, key="asi_del_unknown")
        except Exception:
            pass
        return
    st.session_state["_auth_fails"] = 0
    st.session_state.pop("_auth_lock_until", None)
    st.session_state["_auth_user"] = username
    st.session_state["_auth_at"] = time.time()


def persist_session_cookie(cm: Any, username: str) -> None:
    if cm is None or not signing_secret_configured() or not persistent_cookie_supported():
        return
    try:
        token = create_persistent_token(username)
        cm.set(
            COOKIE_NAME,
            token,
            key="asi_persist",
            path="/",
            max_age=float(_session_seconds()),
            same_site="lax",
            secure=_cookie_secure_flag(),
        )
    except Exception:
        pass


def clear_session_cookie(cm: Any) -> None:
    if cm is None:
        return
    try:
        cm.delete(COOKIE_NAME, key="asi_logout")
    except Exception:
        pass


def load_user_record(username: str) -> dict[str, Any] | None:
    if not auth_file_exists():
        return None
    try:
        data = json.loads(AUTH_USERS_PATH.read_text(encoding="utf-8"))
        users = data.get("users") or {}
        u = users.get(username.strip())
        return u if isinstance(u, dict) else None
    except (json.JSONDecodeError, OSError):
        return None


def verify_password(plain: str, bcrypt_hash: str) -> bool:
    if not bcrypt or not plain or not bcrypt_hash:
        return False
    try:
        return bool(bcrypt.checkpw(plain.encode("utf-8"), bcrypt_hash.encode("utf-8")))
    except Exception:
        return False


def _extra_pin_hashes_for_user(user: dict[str, Any]) -> list[str] | None:
    raw = user.get("extra_pins_bcrypt")
    if not isinstance(raw, list) or len(raw) != 3:
        return None
    out: list[str] = []
    for x in raw:
        if not isinstance(x, str) or not x.startswith("$2"):
            return None
        out.append(x)
    return out


def global_extra_pins_configured() -> bool:
    return all((os.environ.get(f"AUTH_PIN_{i}") or "").strip() for i in (1, 2, 3))


def any_user_has_extra_pins_in_file() -> bool:
    if not auth_file_exists():
        return False
    try:
        data = json.loads(AUTH_USERS_PATH.read_text(encoding="utf-8"))
        for u in (data.get("users") or {}).values():
            if isinstance(u, dict) and _extra_pin_hashes_for_user(u):
                return True
    except (json.JSONDecodeError, OSError):
        pass
    return False


def login_form_shows_extra_pins() -> bool:
    return global_extra_pins_configured() or any_user_has_extra_pins_in_file()


def _verify_one_extra_pin(plain: str, bcrypt_hash: str) -> bool:
    if not bcrypt or not plain or not bcrypt_hash:
        return False
    try:
        return bool(bcrypt.checkpw(plain.encode("utf-8"), bcrypt_hash.encode("utf-8")))
    except Exception:
        return False


def verify_three_extra_pins(user: dict[str, Any], pin1: str, pin2: str, pin3: str) -> tuple[bool, str]:
    """After TOTP: check three PINs from user record or global env."""
    p1, p2, p3 = (pin1 or "").strip(), (pin2 or "").strip(), (pin3 or "").strip()
    hashes = _extra_pin_hashes_for_user(user)
    if hashes is not None:
        if not _verify_one_extra_pin(p1, hashes[0]):
            return False, "Invalid extra code 1."
        if not _verify_one_extra_pin(p2, hashes[1]):
            return False, "Invalid extra code 2."
        if not _verify_one_extra_pin(p3, hashes[2]):
            return False, "Invalid extra code 3."
        return True, "ok"
    if global_extra_pins_configured():
        e1 = (os.environ.get("AUTH_PIN_1") or "").strip()
        e2 = (os.environ.get("AUTH_PIN_2") or "").strip()
        e3 = (os.environ.get("AUTH_PIN_3") or "").strip()

        def _pin_match(entered: str, expected: str) -> bool:
            if len(entered) != len(expected):
                return False
            return hmac.compare_digest(entered.encode("utf-8"), expected.encode("utf-8"))

        if not (_pin_match(p1, e1) and _pin_match(p2, e2) and _pin_match(p3, e3)):
            return False, "Invalid extra codes."
        return True, "ok"
    return True, "ok"


def requires_three_extra_pins(user: dict[str, Any]) -> bool:
    if _extra_pin_hashes_for_user(user) is not None:
        return True
    if global_extra_pins_configured():
        return True
    return False


def verify_totp(secret_base32: str, code: str) -> bool:
    if not pyotp or not secret_base32 or not code:
        return False
    code = "".join(code.split())
    if not code.isdigit() or len(code) not in (6, 8):
        return False
    try:
        totp = pyotp.TOTP(secret_base32.strip().upper())
        return bool(totp.verify(code, valid_window=1))
    except Exception:
        return False


def _lockout_active() -> bool:
    until = float(st.session_state.get("_auth_lock_until") or 0)
    return time.time() < until


def _set_lockout() -> None:
    st.session_state["_auth_lock_until"] = time.time() + _lockout_sec()
    st.session_state["_auth_fails"] = 0


def try_login(
    username: str,
    password: str,
    totp_code: str,
    extra_pin_1: str = "",
    extra_pin_2: str = "",
    extra_pin_3: str = "",
) -> tuple[bool, str]:
    if not auth_dependencies_ok():
        return False, "Install bcrypt and pyotp: pip install bcrypt pyotp"

    if _lockout_active():
        remain = int(float(st.session_state.get("_auth_lock_until", 0)) - time.time())
        return False, f"Too many attempts. Try again in {max(1, remain // 60)} min."

    user = load_user_record(username)
    if user is None:
        time.sleep(0.4)
        _bump_fails()
        return False, "Invalid username or password."

    if not verify_password(password, str(user.get("password_bcrypt", ""))):
        _bump_fails()
        return False, "Invalid username or password."

    secret = str(user.get("totp_secret_base32", "")).strip()
    if not secret:
        _bump_fails()
        return False, "Account misconfigured (missing TOTP secret)."

    if not verify_totp(secret, totp_code):
        _bump_fails()
        return False, "Invalid authenticator code."

    if requires_three_extra_pins(user):
        ok_x, msg_x = verify_three_extra_pins(user, extra_pin_1, extra_pin_2, extra_pin_3)
        if not ok_x:
            _bump_fails()
            return False, msg_x

    st.session_state["_auth_fails"] = 0
    st.session_state.pop("_auth_lock_until", None)
    st.session_state["_auth_user"] = username.strip()
    st.session_state["_auth_at"] = time.time()
    return True, "ok"


def _bump_fails() -> None:
    n = int(st.session_state.get("_auth_fails") or 0) + 1
    st.session_state["_auth_fails"] = n
    if n >= _max_fails():
        _set_lockout()


def logout() -> None:
    for k in ("_auth_user", "_auth_at"):
        st.session_state.pop(k, None)
    cm = get_auth_cookie_manager()
    clear_session_cookie(cm)


def update_password_for_user(
    username: str,
    old_password: str,
    new_password: str,
    totp_code: str,
) -> tuple[bool, str]:
    """Verify old password + TOTP, then write new bcrypt hash. Keeps the same TOTP secret."""
    if not auth_dependencies_ok():
        return False, "Missing bcrypt or pyotp."
    ok_pw, msg_pw = validate_new_password(new_password)
    if not ok_pw:
        return False, msg_pw
    user = load_user_record(username)
    if not user:
        return False, "User not found."
    if not verify_password(old_password, str(user.get("password_bcrypt", ""))):
        return False, "Current password is incorrect."
    secret = str(user.get("totp_secret_base32", "")).strip()
    if not verify_totp(secret, totp_code):
        return False, "Invalid authenticator code."
    if not bcrypt:
        return False, "bcrypt not available."
    try:
        new_hash = bcrypt.hashpw(new_password.encode("utf-8"), bcrypt.gensalt(rounds=12)).decode("utf-8")
        data = json.loads(AUTH_USERS_PATH.read_text(encoding="utf-8"))
        users = data.get("users") or {}
        un = username.strip()
        if un not in users:
            return False, "User missing from auth file."
        users[un]["password_bcrypt"] = new_hash
        data["users"] = users
        AUTH_USERS_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")
        return True, "Password saved. Use it next time you log in."
    except (OSError, json.JSONDecodeError, TypeError, KeyError) as e:
        return False, f"Could not save file: {e}"


def current_user() -> str | None:
    u = st.session_state.get("_auth_user")
    return str(u) if u else None


def inject_login_css() -> None:
    st.markdown(
        """
<style>
    .login-shell { max-width: 420px; margin: 4rem auto; padding: 2rem 2.25rem;
      background: linear-gradient(165deg, #1a1f2e 0%, #131722 100%);
      border: 1px solid #2a2e39; border-radius: 16px;
      box-shadow: 0 24px 48px rgba(0,0,0,0.45); }
    .login-title { font-size: 1.5rem; font-weight: 700; color: #f0f3f6; margin-bottom: 0.35rem;
      letter-spacing: -0.02em; }
    .login-sub { font-size: 0.85rem; color: #787b86; margin-bottom: 1.5rem; }
    .login-badge { display: inline-block; background: #1e3a2f; color: #089981; font-size: 0.7rem;
      font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em; padding: 4px 10px;
      border-radius: 6px; margin-bottom: 1rem; border: 1px solid #08998155; }
    div[data-testid="stVerticalBlock"]:has(.login-shell) label { color: #d1d4dc !important; }
</style>
""",
        unsafe_allow_html=True,
    )


def render_login_screen(cookie_manager: Any = None) -> None:
    inject_login_css()
    st.markdown(
        """
<div class="login-shell">
  <div class="login-badge">Secured · bcrypt + TOTP + optional 3 PINs</div>
  <div class="login-title">AI Stock Investor</div>
  <div class="login-sub">Sign in with password, 6-digit authenticator code, then three extra codes if configured.</div>
</div>
<div style="height:12px"></div>
""",
        unsafe_allow_html=True,
    )

    if not auth_dependencies_ok():
        st.error("Missing **bcrypt** or **pyotp**. Run: `pip install bcrypt pyotp`")
        return

    if not has_configured_users():
        st.warning(
            f"No valid users in **`{AUTH_USERS_PATH.name}`**. Run **`python setup_auth.py`** in this folder "
            "to create the file with a **bcrypt** hash and **TOTP** secret, then restart the app."
        )
        return

    if signing_secret_configured():
        st.success(
            "Stay signed in: **enabled** (signed session cookie). "
            f"Renews for up to **{_session_days()}** days while you use the app."
        )
    elif persistent_cookie_supported():
        st.info(
            "Optional: set **`AUTH_SECRET_KEY`** in the environment to stay signed in after refresh "
            "(generate with `python -c \"import secrets; print(secrets.token_hex(32))\"`)."
        )

    st.caption(
        f"MFA required (TOTP). Lockout after **{_max_fails()}** failed attempts for **{_lockout_sec() // 60}** min. "
        f"Password policy: {password_policy_summary()}"
    )

    with st.form("login_form", clear_on_submit=False):
        user = st.text_input("Username", autocomplete="username")
        pw = st.text_input("Password", type="password", autocomplete="current-password")
        totp = st.text_input("Authenticator code (6 digits)", placeholder="000000", max_chars=8)
        xp1 = xp2 = xp3 = ""
        if login_form_shows_extra_pins():
            st.caption("Three extra codes (set in **`auth_users.json`** or env **`AUTH_PIN_1` … `AUTH_PIN_3`**).")
            xp1 = st.text_input("Extra code 1", type="password", autocomplete="off", max_chars=32)
            xp2 = st.text_input("Extra code 2", type="password", autocomplete="off", max_chars=32)
            xp3 = st.text_input("Extra code 3", type="password", autocomplete="off", max_chars=32)
        submitted = st.form_submit_button("Sign in", type="primary", use_container_width=True)

    if submitted:
        ok, msg = try_login(user or "", pw or "", totp or "", xp1, xp2, xp3)
        if ok:
            persist_session_cookie(cookie_manager, (user or "").strip())
            st.success("Signed in. Loading…")
            st.rerun()
        else:
            st.error(msg)
