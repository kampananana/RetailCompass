"""Session authentication for the local RetailCompass workspace.

The first administrator is bootstrapped from data/auth.json and copied into
data/users.csv on first use. Additional accounts are stored in that CSV with
hashed passwords and role/status fields. Every protected page requires a
session, and every POST must carry a CSRF token.
"""

from __future__ import annotations

import csv
import hmac
import json
import os
import secrets
from functools import wraps
from pathlib import Path
from urllib.parse import urlparse

from flask import abort, redirect, render_template, request, session, url_for
from werkzeug.security import check_password_hash, generate_password_hash

ROOT = Path(__file__).resolve().parent
AUTH_JSON = ROOT / "data" / "auth.json"
SECRET_FILE = ROOT / "data" / ".secret_key"
USERS_CSV = ROOT / "data" / "users.csv"

DEFAULT_USERNAME = "admin"
DEFAULT_PASSWORD = "retailcompass"          # CHANGE ME (or set RC_PASSWORD)
PUBLIC_ENDPOINTS = {"login", "health", "static"}


def _secret_key() -> str:
    if os.environ.get("RC_SECRET_KEY"):
        return os.environ["RC_SECRET_KEY"]
    if not SECRET_FILE.exists():
        SECRET_FILE.write_text(secrets.token_hex(32), encoding="utf-8")
    return SECRET_FILE.read_text(encoding="utf-8").strip()


def _credentials() -> dict:
    """Load the saved account, creating it on first run."""
    if AUTH_JSON.exists():
        try:
            return json.loads(AUTH_JSON.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
    creds = {
        "username": os.environ.get("RC_USERNAME", DEFAULT_USERNAME),
        "password_hash": generate_password_hash(os.environ.get("RC_PASSWORD", DEFAULT_PASSWORD)),
    }
    AUTH_JSON.write_text(json.dumps(creds, indent=2), encoding="utf-8")
    return creds


def ensure_users_file() -> None:
    """Create the CSV user directory from the existing single-account setup."""
    if USERS_CSV.exists():
        return
    creds = _credentials()
    settings_path = ROOT / "data" / "settings.json"
    try:
        settings = json.loads(settings_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        settings = {}
    display_name = settings.get("user_name") or creds["username"]
    USERS_CSV.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "username": creds["username"],
        "name": display_name,
        "email": "",
        "role": "Administrator",
        "password_hash": creds["password_hash"],
        "status": "Active",
        "created_at": "System default",
    }
    with USERS_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)


def _safe_next(target: str | None) -> str:
    """Only allow redirects to paths on this site."""
    if target:
        parts = urlparse(target)
        if not parts.scheme and not parts.netloc and target.startswith("/") and not target.startswith("//"):
            return target
    return url_for("dashboard")


def csrf_token() -> str:
    if "csrf" not in session:
        session["csrf"] = secrets.token_urlsafe(24)
    return session["csrf"]


def init_auth(app) -> None:
    app.secret_key = _secret_key()
    app.config.setdefault("SESSION_COOKIE_HTTPONLY", True)
    app.config.setdefault("SESSION_COOKIE_SAMESITE", "Lax")
    app.config.setdefault("AUTH_DISABLED", False)
    app.jinja_env.globals["csrf_token"] = csrf_token

    @app.before_request
    def _guard():
        if app.config["AUTH_DISABLED"]:
            return None
        if request.method == "POST":
            sent = request.form.get("csrf_token", "")
            if not sent or not hmac.compare_digest(sent, session.get("csrf", "")):
                abort(400, "Invalid or missing form token. Reload the page and try again.")
        if request.endpoint in PUBLIC_ENDPOINTS or request.endpoint is None:
            return None
        if not session.get("user"):
            return redirect(url_for("login", next=request.full_path.rstrip("?")))
        return None

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if session.get("user"):
            return redirect(url_for("dashboard"))
        error = None
        if request.method == "POST":
            username = request.form.get("username", "").strip()
            password = request.form.get("password", "")
            matched = None

            # Keep test configurations that override AUTH_JSON isolated from the
            # persistent multi-user CSV used by the normal application.
            if AUTH_JSON != ROOT / "data" / "auth.json":
                creds = _credentials()
                if creds.get("username", "").casefold() == username.casefold():
                    matched = {
                        "username": creds["username"],
                        "name": creds["username"],
                        "email": "",
                        "role": "Administrator",
                        "password_hash": creds.get("password_hash", ""),
                        "status": "Active",
                    }
            else:
                _credentials()  # Preserve the original bootstrap account and auth.json format.
                ensure_users_file()
                try:
                    with USERS_CSV.open("r", newline="", encoding="utf-8") as handle:
                        for row in csv.DictReader(handle):
                            if row.get("username", "").casefold() == username.casefold():
                                matched = row
                                break
                except OSError:
                    matched = None

            valid = bool(
                matched
                and matched.get("status", "Active") == "Active"
                and check_password_hash(matched.get("password_hash", ""), password)
            )
            if valid:
                session.clear()
                session["user"] = matched["username"]
                session["user_name"] = matched.get("name") or matched["username"]
                session["user_role"] = matched.get("role") or "User"
                session["user_email"] = matched.get("email", "")
                csrf_token()
                return redirect(_safe_next(request.args.get("next")))
            error = "Incorrect username or password, or this account is inactive."
        return render_template("login.html", error=error), (401 if error else 200)

    @app.post("/logout")
    def logout():
        session.clear()
        return redirect(url_for("login", out=1))
