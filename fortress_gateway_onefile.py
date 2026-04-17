#!/usr/bin/env python3
# fortress_gateway_onefile.py
#
# High-security single-file FastAPI gateway baseline
# --------------------------------------------------
# Features:
# - Trust-proxy aware real client IP extraction
# - IP allowlist/blocklist + CIDR support
# - Sliding-window rate limiting + burst limiting
# - Auto temp-ban on abusive behavior
# - Basic WAF signatures (path/query/body/user-agent)
# - Method allow policy
# - Request body size limit + content-type sanity checks
# - Admin API key auth (timing-safe) + HMAC signed admin actions
# - Replay protection for signed actions (nonce + timestamp)
# - Security headers + strict cache controls
# - CORS policy (disabled by default; optional explicit origins)
# - Minimal honeypot endpoints + deception logging
# - JSON structured audit logs with event severity
# - In-memory stores (swap to Redis for multi-instance production)
#
# IMPORTANT:
# 1) Put behind Cloudflare/AWS WAF + TLS reverse proxy (Nginx/Caddy).
# 2) Use Redis for rate-limit/ban/nonce in production clusters.
# 3) Rotate ADMIN_API_KEY and ADMIN_HMAC_SECRET regularly.
#
# Run:
#   pip install fastapi uvicorn
#   python fortress_gateway_onefile.py
#
# Env vars (optional):
#   HOST=0.0.0.0
#   PORT=8443
#   TRUST_PROXY=true
#   TRUSTED_PROXY_IPS=127.0.0.1,::1
#   ALLOW_IPS=
#   BLOCK_IPS=
#   ALLOW_CIDRS=
#   BLOCK_CIDRS=
#   ENABLE_CORS=false
#   CORS_ORIGINS=https://example.com,https://app.example.com
#   RATE_LIMIT_PER_MIN=120
#   BURST_LIMIT_10S=40
#   LOGIN_LIMIT_10M=20
#   BAN_THRESHOLD_10M=30
#   BAN_SECONDS=1800
#   MAX_BODY_BYTES=1048576
#   MAX_JSON_KEYS=300
#   ADMIN_API_KEY=replace_me
#   ADMIN_HMAC_SECRET=replace_me_too
#   SIGNED_ACTION_MAX_SKEW_SEC=120
#   LOG_LEVEL=INFO
#   BLOCK_ON_SUSPICIOUS_UA=true
#   ENFORCE_JSON_CONTENT_TYPE=true
#   REQUIRE_HOST_HEADER=true
#   EXPECTED_HOSTS=api.example.com,localhost,127.0.0.1
#
# NOTE:
# This script is defensive. It is not a substitute for full appsec practices.

import os
import re
import json
import time
import hmac
import hashlib
import ipaddress
from enum import IntEnum
from typing import Dict, Deque, List, Optional
from collections import defaultdict, deque

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse
import uvicorn

# ==========================================================
# Config
# ==========================================================
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "8000"))

TRUST_PROXY = os.getenv("TRUST_PROXY", "false").lower() == "true"
TRUSTED_PROXY_IPS = set(
    x.strip() for x in os.getenv("TRUSTED_PROXY_IPS", "127.0.0.1,::1").split(",") if x.strip()
)

ALLOW_IPS = set(x.strip() for x in os.getenv("ALLOW_IPS", "").split(",") if x.strip())
BLOCK_IPS = set(x.strip() for x in os.getenv("BLOCK_IPS", "").split(",") if x.strip())

ALLOW_CIDRS = [x.strip() for x in os.getenv("ALLOW_CIDRS", "").split(",") if x.strip()]
BLOCK_CIDRS = [x.strip() for x in os.getenv("BLOCK_CIDRS", "").split(",") if x.strip()]

ENABLE_CORS = os.getenv("ENABLE_CORS", "false").lower() == "true"
CORS_ORIGINS = set(x.strip() for x in os.getenv("CORS_ORIGINS", "").split(",") if x.strip())

RATE_LIMIT_PER_MIN = int(os.getenv("RATE_LIMIT_PER_MIN", "120"))
BURST_LIMIT_10S = int(os.getenv("BURST_LIMIT_10S", "40"))
LOGIN_LIMIT_10M = int(os.getenv("LOGIN_LIMIT_10M", "20"))

BAN_THRESHOLD_10M = int(os.getenv("BAN_THRESHOLD_10M", "30"))
BAN_SECONDS = int(os.getenv("BAN_SECONDS", "1800"))

MAX_BODY_BYTES = int(os.getenv("MAX_BODY_BYTES", str(1024 * 1024)))  # 1MB default
MAX_JSON_KEYS = int(os.getenv("MAX_JSON_KEYS", "300"))

ADMIN_API_KEY = os.getenv("ADMIN_API_KEY", "replace_me")
ADMIN_HMAC_SECRET = os.getenv("ADMIN_HMAC_SECRET", "replace_me_too")
SIGNED_ACTION_MAX_SKEW_SEC = int(os.getenv("SIGNED_ACTION_MAX_SKEW_SEC", "120"))

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
BLOCK_ON_SUSPICIOUS_UA = os.getenv("BLOCK_ON_SUSPICIOUS_UA", "true").lower() == "true"
ENFORCE_JSON_CONTENT_TYPE = os.getenv("ENFORCE_JSON_CONTENT_TYPE", "true").lower() == "true"
REQUIRE_HOST_HEADER = os.getenv("REQUIRE_HOST_HEADER", "true").lower() == "true"
EXPECTED_HOSTS = set(
    x.strip().lower()
    for x in os.getenv("EXPECTED_HOSTS", "localhost,127.0.0.1").split(",")
    if x.strip()
)

# ==========================================================
# Logging
# ==========================================================


class Level(IntEnum):
    DEBUG = 10
    INFO = 20
    WARN = 30
    ERROR = 40
    CRITICAL = 50


LOG_THRESHOLD = getattr(Level, LOG_LEVEL, Level.INFO)


def jlog(level: Level, event: str, **fields):
    if level < LOG_THRESHOLD:
        return
    rec = {"ts": time.time(), "level": level.name, "event": event, **fields}
    print(json.dumps(rec, separators=(",", ":"), sort_keys=True))


# ==========================================================
# App and stores
# ==========================================================
app = FastAPI(title="Fortress Gateway OneFile")

# rate windows
req_60s: Dict[str, Deque[float]] = defaultdict(deque)
req_10s: Dict[str, Deque[float]] = defaultdict(deque)
abuse_10m: Dict[str, Deque[float]] = defaultdict(deque)
login_10m: Dict[str, Deque[float]] = defaultdict(deque)

# bans and replay guard
banned_until: Dict[str, float] = {}
used_nonces: Dict[str, float] = {}  # nonce -> expires_at

# ==========================================================
# Patterns and policy
# ==========================================================
# Common probing targets
BLOCKED_PATH_PREFIXES = (
    "/.env",
    "/.git",
    "/.svn",
    "/.hg",
    "/.DS_Store",
    "/wp-admin",
    "/wp-login.php",
    "/xmlrpc.php",
    "/phpmyadmin",
    "/pma",
    "/myadmin",
    "/cgi-bin",
    "/server-status",
    "/actuator",
    "/manager/html",
    "/HNAP1",
    "/boaform",
    "/vendor/phpunit",
    "/owa",
    "/ecp",
)

# Known deceptive honeypots (always 404 + log)
HONEYPOT_PATHS = {
    "/admin.php",
    "/login.php",
    "/db.sql",
    "/backup.zip",
    "/config.bak",
    "/.aws/credentials",
    "/id_rsa",
    "/private.key",
}

# Methods policy
ALLOWED_METHODS = {"GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"}

# Suspicious signatures
SUSPICIOUS_PATTERNS = [
    r"(?i)\bunion(?:\s+all)?\s+select\b",
    r"(?i)\bselect\b.{0,200}\bfrom\b",
    r"(?i)\binsert\b.{0,200}\binto\b",
    r"(?i)\bupdate\b.{0,200}\bset\b",
    r"(?i)\bdelete\b.{0,200}\bfrom\b",
    r"(?i)\bdrop\s+table\b",
    r"(?i)\balter\s+table\b",
    r"(?i)\bor\s+1=1\b",
    r"(?i)<script\b",
    r"(?i)javascript:",
    r"(?i)\.\./\.\.",
    r"(?i)%2e%2e%2f",
    r"(?i)/etc/passwd",
    r"(?i)\b(?:cmd=|powershell|/bin/sh|bash -c)\b",
    r"(?i)\bload_file\s*\(",
    r"(?i)\binto\s+outfile\b",
]

SUSPICIOUS_UA_PATTERNS = [
    r"(?i)\bsqlmap\b",
    r"(?i)\bnmap\b",
    r"(?i)\bnikto\b",
    r"(?i)\bmasscan\b",
    r"(?i)\bacunetix\b",
    r"(?i)\bzgrab\b",
    r"(?i)\bdirbuster\b",
    r"(?i)\bgobuster\b",
]

compiled_sig = [re.compile(p) for p in SUSPICIOUS_PATTERNS]
compiled_ua = [re.compile(p) for p in SUSPICIOUS_UA_PATTERNS]

# ==========================================================
# Utility functions
# ==========================================================


def clean_window(dq: Deque[float], now: float, sec: float):
    while dq and now - dq[0] > sec:
        dq.popleft()


def parse_ip(ip_str: str):
    try:
        return ipaddress.ip_address(ip_str)
    except Exception:
        return None


def ip_in_cidrs(ip_str: str, cidrs: List[str]) -> bool:
    ip_obj = parse_ip(ip_str)
    if not ip_obj:
        return False
    for c in cidrs:
        try:
            if ip_obj in ipaddress.ip_network(c, strict=False):
                return True
        except Exception:
            continue
    return False


def get_client_ip(request: Request) -> str:
    peer = request.client.host if request.client else "unknown"
    if not TRUST_PROXY:
        return peer

    # Only trust forwarded headers if immediate peer is trusted proxy
    if peer not in TRUSTED_PROXY_IPS:
        return peer

    xff = request.headers.get("x-forwarded-for", "").strip()
    if xff:
        return xff.split(",")[0].strip()

    xrip = request.headers.get("x-real-ip", "").strip()
    return xrip or peer


def constant_time_eq(a: str, b: str) -> bool:
    try:
        return hmac.compare_digest(a.encode("utf-8"), b.encode("utf-8"))
    except Exception:
        return False


def sign_payload(secret: str, msg: str) -> str:
    return hmac.new(secret.encode(), msg.encode(), hashlib.sha256).hexdigest()


def is_suspicious_text(s: str) -> bool:
    for rgx in compiled_sig:
        if rgx.search(s):
            return True
    return False


def is_suspicious_ua(ua: str) -> bool:
    for rgx in compiled_ua:
        if rgx.search(ua):
            return True
    return False


def record_abuse(ip: str, reason: str):
    now = time.time()
    dq = abuse_10m[ip]
    clean_window(dq, now, 600)
    dq.append(now)
    if len(dq) >= BAN_THRESHOLD_10M:
        banned_until[ip] = now + BAN_SECONDS
        jlog(
            Level.WARN,
            "temp_ban_applied",
            ip=ip,
            reason=reason,
            ban_seconds=BAN_SECONDS,
            abuse_hits=len(dq),
        )


def is_banned(ip: str) -> bool:
    now = time.time()
    until = banned_until.get(ip, 0)
    if until > now:
        return True
    if until:
        banned_until.pop(ip, None)
    return False


def reject(ip: str, status: int, detail: str, reason: str, path: str = "", method: str = ""):
    jlog(
        Level.WARN,
        "request_blocked",
        ip=ip,
        status=status,
        detail=detail,
        reason=reason,
        method=method,
        path=path,
    )
    record_abuse(ip, reason)
    return JSONResponse({"detail": detail}, status_code=status)


def cleanup_nonces():
    now = time.time()
    expired = [n for n, exp in used_nonces.items() if exp < now]
    for n in expired:
        used_nonces.pop(n, None)


def host_valid(request: Request) -> bool:
    host = (request.headers.get("host") or "").split(":")[0].lower().strip()
    if not REQUIRE_HOST_HEADER:
        return True
    if not host:
        return False
    return host in EXPECTED_HOSTS


def cors_allowed(origin: str) -> bool:
    if not ENABLE_CORS:
        return False
    if not origin:
        return False
    return origin in CORS_ORIGINS


def set_security_headers(response):
    # Core hardening
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Permissions-Policy"] = (
        "geolocation=(), microphone=(), camera=(), payment=(), usb=()"
    )
    response.headers["Cross-Origin-Opener-Policy"] = "same-origin"
    response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
    response.headers["X-Permitted-Cross-Domain-Policies"] = "none"

    # Disable caching for API responses
    response.headers["Cache-Control"] = "no-store"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"

    # CSP for API (strict)
    response.headers["Content-Security-Policy"] = (
        "default-src 'none'; "
        "frame-ancestors 'none'; "
        "base-uri 'none'; "
        "form-action 'none'; "
        "object-src 'none'; "
        "script-src 'none'; "
        "style-src 'none'; "
        "img-src 'none'; "
        "connect-src 'self'"
    )

    # HSTS only meaningful over HTTPS
    response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"


# ==========================================================
# Middleware
# ==========================================================
@app.middleware("http")
async def fortress_middleware(request: Request, call_next):
    t0 = time.time()
    cleanup_nonces()

    ip = get_client_ip(request)
    path = request.url.path or ""
    query = request.url.query or ""
    method = request.method.upper()
    ua = request.headers.get("user-agent", "")
    origin = request.headers.get("origin", "")

    # Method policy
    if method not in ALLOWED_METHODS:
        return reject(ip, 405, "method not allowed", "method_policy", path, method)

    # Host header check
    if not host_valid(request):
        return reject(ip, 400, "bad host header", "host_header_invalid", path, method)

    # CORS preflight handling
    if method == "OPTIONS":
        resp = PlainTextResponse("", status_code=204)
        if cors_allowed(origin):
            resp.headers["Access-Control-Allow-Origin"] = origin
            resp.headers["Vary"] = "Origin"
            resp.headers["Access-Control-Allow-Methods"] = "GET,POST,PUT,PATCH,DELETE,OPTIONS,HEAD"
            resp.headers["Access-Control-Allow-Headers"] = (
                "content-type,authorization,x-api-key,x-signature,x-timestamp,x-nonce"
            )
            resp.headers["Access-Control-Max-Age"] = "600"
        set_security_headers(resp)
        return resp

    # IP block/allow policies
    if ip in BLOCK_IPS or ip_in_cidrs(ip, BLOCK_CIDRS):
        return reject(ip, 403, "forbidden", "blocklist", path, method)

    if ALLOW_IPS or ALLOW_CIDRS:
        allow_hit = (ip in ALLOW_IPS) or ip_in_cidrs(ip, ALLOW_CIDRS)
        if not allow_hit:
            return reject(ip, 403, "forbidden", "allowlist_enforced", path, method)

    # Temp ban check
    if is_banned(ip):
        return reject(ip, 403, "forbidden", "temp_banned", path, method)

    # Honeypot and probe-path checks
    if path in HONEYPOT_PATHS:
        return reject(ip, 404, "not found", "honeypot_tripped", path, method)
    for pfx in BLOCKED_PATH_PREFIXES:
        if path.startswith(pfx):
            return reject(ip, 404, "not found", "probe_path", path, method)

    # UA signature checks
    if BLOCK_ON_SUSPICIOUS_UA and is_suspicious_ua(ua):
        return reject(ip, 403, "forbidden", "suspicious_user_agent", path, method)

    # Size checks by Content-Length pre-check
    cl = request.headers.get("content-length", "")
    if cl.isdigit() and int(cl) > MAX_BODY_BYTES:
        return reject(ip, 413, "payload too large", "content_length_exceeded", path, method)

    # Read body for scanning / parsing constraints
    raw_body = b""
    if method in {"POST", "PUT", "PATCH"}:
        raw_body = await request.body()
        if len(raw_body) > MAX_BODY_BYTES:
            return reject(ip, 413, "payload too large", "body_size_exceeded", path, method)

    # Content-Type policy for JSON APIs
    if ENFORCE_JSON_CONTENT_TYPE and method in {"POST", "PUT", "PATCH"}:
        # allow empty body without strict content type
        if raw_body:
            ctype = (request.headers.get("content-type") or "").lower()
            if "application/json" not in ctype:
                return reject(ip, 415, "unsupported media type", "content_type_policy", path, method)

    # WAF scan path/query/body
    scan_blob = f"{path} {query} {ua}"
    if raw_body:
        scan_blob += " " + raw_body.decode("utf-8", errors="ignore")
    if is_suspicious_text(scan_blob):
        return reject(ip, 403, "request blocked", "waf_signature", path, method)

    # Basic JSON shape controls (anti parser abuse)
    if raw_body:
        ctype = (request.headers.get("content-type") or "").lower()
        if "application/json" in ctype:
            try:
                data = json.loads(raw_body.decode("utf-8"))
                if isinstance(data, dict) and len(data.keys()) > MAX_JSON_KEYS:
                    return reject(ip, 413, "too many json keys", "json_key_limit", path, method)
            except Exception:
                return reject(ip, 400, "invalid json", "json_parse_error", path, method)

    # Rate limits (sliding windows)
    now = time.time()
    dq60 = req_60s[ip]
    dq10 = req_10s[ip]
    clean_window(dq60, now, 60)
    clean_window(dq10, now, 10)
    dq60.append(now)
    dq10.append(now)

    if len(dq60) > RATE_LIMIT_PER_MIN:
        return reject(ip, 429, "rate limit exceeded", "rate_limit_60s", path, method)
    if len(dq10) > BURST_LIMIT_10S:
        return reject(ip, 429, "too many requests", "rate_limit_10s", path, method)

    # Sensitive route policies
    # /admin/*: API key required
    if path.startswith("/admin"):
        presented = request.headers.get("x-api-key", "")
        if not constant_time_eq(presented, ADMIN_API_KEY):
            # track login abuse
            lq = login_10m[ip]
            clean_window(lq, now, 600)
            lq.append(now)
            if len(lq) > LOGIN_LIMIT_10M:
                banned_until[ip] = now + BAN_SECONDS
                jlog(
                    Level.WARN,
                    "temp_ban_login_abuse",
                    ip=ip,
                    login_hits=len(lq),
                    ban_seconds=BAN_SECONDS,
                )
            return reject(ip, 401, "unauthorized", "admin_api_key_invalid", path, method)

    # Signed-action policy for dangerous admin endpoints
    # Required for /admin/ban, /admin/unban, /admin/config/*
    if path.startswith("/admin/ban") or path.startswith("/admin/unban") or path.startswith("/admin/config"):
        ts = request.headers.get("x-timestamp", "")
        nonce = request.headers.get("x-nonce", "")
        sig = request.headers.get("x-signature", "")
        if not ts or not nonce or not sig:
            return reject(ip, 401, "missing signed action headers", "signed_headers_missing", path, method)

        if nonce in used_nonces:
            return reject(ip, 401, "replay detected", "nonce_reuse", path, method)

        try:
            ts_i = int(ts)
        except Exception:
            return reject(ip, 401, "invalid timestamp", "timestamp_invalid", path, method)

        skew = abs(int(now) - ts_i)
        if skew > SIGNED_ACTION_MAX_SKEW_SEC:
            return reject(ip, 401, "timestamp skew too large", "timestamp_skew", path, method)

        body_str = raw_body.decode("utf-8", errors="ignore") if raw_body else ""
        msg = f"{method}\n{path}\n{ts}\n{nonce}\n{body_str}"
        expected = sign_payload(ADMIN_HMAC_SECRET, msg)
        if not constant_time_eq(sig, expected):
            return reject(ip, 401, "invalid signature", "signature_invalid", path, method)

        used_nonces[nonce] = now + SIGNED_ACTION_MAX_SKEW_SEC

    # Forward request
    response = await call_next(request)

    # CORS response (strict allowlist only)
    if cors_allowed(origin):
        response.headers["Access-Control-Allow-Origin"] = origin
        response.headers["Vary"] = "Origin"

    # security headers
    set_security_headers(response)

    # telemetry header
    response.headers["X-Request-Duration-Ms"] = str(int((time.time() - t0) * 1000))
    return response


# ==========================================================
# Routes
# ==========================================================
@app.get("/healthz")
def healthz():
    return {"ok": True, "service": "fortress-gateway"}


@app.get("/readyz")
def readyz():
    # extend for db/redis checks
    return {"ready": True}


@app.get("/")
def root():
    return {"message": "Fortress gateway is running."}


@app.get("/admin/stats")
def admin_stats():
    now = time.time()
    active_bans = sum(1 for _, exp in banned_until.items() if exp > now)
    return {
        "active_bans": active_bans,
        "tracked_ips_60s": len(req_60s),
        "tracked_ips_10s": len(req_10s),
        "tracked_abuse_ips": len(abuse_10m),
        "tracked_login_ips": len(login_10m),
        "nonce_cache_size": len(used_nonces),
        "config": {
            "rate_limit_per_min": RATE_LIMIT_PER_MIN,
            "burst_limit_10s": BURST_LIMIT_10S,
            "ban_threshold_10m": BAN_THRESHOLD_10M,
            "ban_seconds": BAN_SECONDS,
            "max_body_bytes": MAX_BODY_BYTES,
        },
    }


@app.post("/admin/unban/{ip}")
def admin_unban(ip: str):
    banned_until.pop(ip, None)
    return {"ok": True, "unbanned_ip": ip}


@app.post("/admin/ban/{ip}")
def admin_ban(ip: str, seconds: int = 1800):
    seconds = max(60, min(seconds, 86400))
    banned_until[ip] = time.time() + seconds
    return {"ok": True, "banned_ip": ip, "seconds": seconds}


@app.get("/admin/whoami")
def admin_whoami(request: Request):
    ip = get_client_ip(request)
    return {"ip": ip, "trusted_proxy_mode": TRUST_PROXY}


@app.get("/admin/config/view")
def admin_config_view():
    # safe subset only
    return {
        "TRUST_PROXY": TRUST_PROXY,
        "TRUSTED_PROXY_IPS": sorted(list(TRUSTED_PROXY_IPS)),
        "ENABLE_CORS": ENABLE_CORS,
        "CORS_ORIGINS": sorted(list(CORS_ORIGINS)),
        "RATE_LIMIT_PER_MIN": RATE_LIMIT_PER_MIN,
        "BURST_LIMIT_10S": BURST_LIMIT_10S,
        "BAN_THRESHOLD_10M": BAN_THRESHOLD_10M,
        "BAN_SECONDS": BAN_SECONDS,
        "MAX_BODY_BYTES": MAX_BODY_BYTES,
        "MAX_JSON_KEYS": MAX_JSON_KEYS,
        "REQUIRE_HOST_HEADER": REQUIRE_HOST_HEADER,
        "EXPECTED_HOSTS": sorted(list(EXPECTED_HOSTS)),
    }


# Example public API endpoint
@app.post("/api/echo")
async def echo(request: Request):
    body = await request.body()
    if not body:
        return {"ok": True, "echo": None}
    try:
        payload = json.loads(body.decode("utf-8"))
    except Exception:
        return JSONResponse({"detail": "invalid json"}, status_code=400)
    return {"ok": True, "echo": payload}


# ==========================================================
# Startup
# ==========================================================
if __name__ == "__main__":
    jlog(
        Level.INFO,
        "startup",
        host=HOST,
        port=PORT,
        trust_proxy=TRUST_PROXY,
        trusted_proxy_ips=sorted(list(TRUSTED_PROXY_IPS)),
        rate_limit_per_min=RATE_LIMIT_PER_MIN,
        burst_limit_10s=BURST_LIMIT_10S,
        ban_threshold_10m=BAN_THRESHOLD_10M,
        ban_seconds=BAN_SECONDS,
        max_body_bytes=MAX_BODY_BYTES,
        max_json_keys=MAX_JSON_KEYS,
        require_host_header=REQUIRE_HOST_HEADER,
        expected_hosts=sorted(list(EXPECTED_HOSTS)),
    )
    uvicorn.run(app, host=HOST, port=PORT, reload=False)
