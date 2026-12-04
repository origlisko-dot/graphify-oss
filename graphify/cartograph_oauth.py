# Copyright 2026 Cartograph contributors.
# SPDX-License-Identifier: Apache-2.0
"""OAuth 2.1 authorization server for the Cartograph MCP endpoint.

Implements the pieces a remote MCP client needs: protected-resource metadata
(RFC 9728), authorization-server metadata (RFC 8414), dynamic client
registration (RFC 7591), and authorization-code with PKCE S256 (OAuth 2.1).
The operator approves a client with the same API key that guards the server.
API-key access keeps working beside these tokens.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import sqlite3
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlencode, urlsplit, urlunsplit, parse_qsl

SCOPE = "cartograph:query"
ACCESS_TTL = 3600
REFRESH_TTL = 30 * 24 * 3600
CODE_TTL = 300


def _b64(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def pkce_s256(verifier: str) -> str:
    return _b64(hashlib.sha256(verifier.encode("ascii")).digest())


def _hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _now() -> float:
    return time.time()


class OAuthServer:
    def __init__(self, db_path: Path, operator_secret: str | None):
        self.db_path = Path(db_path)
        self.operator_secret = operator_secret or ""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._con() as con:
            con.executescript(
                """
                CREATE TABLE IF NOT EXISTS clients (
                    client_id TEXT PRIMARY KEY,
                    client_name TEXT,
                    redirect_uris TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS codes (
                    code TEXT PRIMARY KEY,
                    client_id TEXT NOT NULL,
                    redirect_uri TEXT NOT NULL,
                    challenge TEXT NOT NULL,
                    scope TEXT NOT NULL,
                    expires_at REAL NOT NULL,
                    used INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS tokens (
                    token_hash TEXT PRIMARY KEY,
                    client_id TEXT NOT NULL,
                    scope TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    expires_at REAL NOT NULL,
                    pair_hash TEXT
                );
                """
            )

    def _con(self) -> sqlite3.Connection:
        con = sqlite3.connect(str(self.db_path))
        con.row_factory = sqlite3.Row
        return con

    def resource_metadata(self, issuer: str, resource: str) -> dict[str, Any]:
        return {
            "resource": resource,
            "authorization_servers": [issuer],
            "bearer_methods_supported": ["header"],
            "scopes_supported": [SCOPE],
        }

    def authorization_metadata(self, issuer: str) -> dict[str, Any]:
        return {
            "issuer": issuer,
            "authorization_endpoint": f"{issuer}/authorize",
            "token_endpoint": f"{issuer}/token",
            "registration_endpoint": f"{issuer}/register",
            "response_types_supported": ["code"],
            "grant_types_supported": ["authorization_code", "refresh_token"],
            "code_challenge_methods_supported": ["S256"],
            "token_endpoint_auth_methods_supported": ["none"],
            "scopes_supported": [SCOPE],
        }

    def register(self, body: dict) -> dict[str, Any]:
        redirects = body.get("redirect_uris") or []
        if not isinstance(redirects, list) or not redirects or not all(isinstance(u, str) and u for u in redirects):
            raise ValueError("redirect_uris is required")
        for uri in redirects:
            parts = urlsplit(uri)
            if parts.scheme not in {"http", "https"} or not parts.netloc:
                raise ValueError("redirect_uris must be absolute http(s) URLs")
        client_id = secrets.token_urlsafe(18)
        name = str(body.get("client_name") or "mcp-client")[:120]
        with self._con() as con:
            con.execute(
                "INSERT INTO clients (client_id, client_name, redirect_uris, created_at) VALUES (?, ?, ?, ?)",
                (client_id, name, json.dumps(redirects), _now()),
            )
        return {
            "client_id": client_id,
            "client_name": name,
            "redirect_uris": redirects,
            "grant_types": ["authorization_code", "refresh_token"],
            "response_types": ["code"],
            "token_endpoint_auth_method": "none",
            "client_id_issued_at": int(_now()),
        }

    def _client(self, client_id: str) -> sqlite3.Row | None:
        with self._con() as con:
            return con.execute("SELECT * FROM clients WHERE client_id = ?", (client_id,)).fetchone()

    def consent_ok(self, provided: str | None) -> bool:
        secret = self.operator_secret
        if not secret or not provided:
            return False
        given = provided.encode("utf-8")
        expect = secret.encode("utf-8")
        if len(given) != len(expect):
            return False
        return hmac.compare_digest(given, expect)

    def issue_code(self, params: dict[str, str]) -> str:
        """Return the redirect URL carrying the authorization code."""
        client_id = params.get("client_id") or ""
        redirect = params.get("redirect_uri") or ""
        client = self._client(client_id)
        if client is None:
            raise ValueError("unknown client_id")
        allowed = json.loads(client["redirect_uris"])
        if redirect not in allowed:
            raise ValueError("redirect_uri is not registered")
        if params.get("response_type") not in {None, "", "code"}:
            raise ValueError("response_type must be code")
        method = params.get("code_challenge_method") or ""
        challenge = params.get("code_challenge") or ""
        if method != "S256" or len(challenge) < 20:
            raise ValueError("PKCE S256 code_challenge is required")
        code = secrets.token_urlsafe(24)
        scope = params.get("scope") or SCOPE
        with self._con() as con:
            con.execute(
                """
                INSERT INTO codes (code, client_id, redirect_uri, challenge, scope, expires_at, used)
                VALUES (?, ?, ?, ?, ?, ?, 0)
                """,
                (code, client_id, redirect, challenge, scope, _now() + CODE_TTL),
            )
        query = urlencode({"code": code, "state": params.get("state") or ""})
        parts = urlsplit(redirect)
        joiner = "&" if parts.query else ""
        new_query = parts.query + joiner + query if parts.query else query
        return urlunsplit((parts.scheme, parts.netloc, parts.path, new_query, parts.fragment))

    def _store_pair(self, client_id: str, scope: str) -> dict[str, Any]:
        access = secrets.token_urlsafe(32)
        refresh = secrets.token_urlsafe(32)
        access_hash = _hash(access)
        refresh_hash = _hash(refresh)
        now = _now()
        with self._con() as con:
            con.execute(
                "INSERT INTO tokens (token_hash, client_id, scope, kind, expires_at, pair_hash) VALUES (?, ?, ?, 'access', ?, ?)",
                (access_hash, client_id, scope, now + ACCESS_TTL, refresh_hash),
            )
            con.execute(
                "INSERT INTO tokens (token_hash, client_id, scope, kind, expires_at, pair_hash) VALUES (?, ?, ?, 'refresh', ?, ?)",
                (refresh_hash, client_id, scope, now + REFRESH_TTL, access_hash),
            )
        return {
            "access_token": access,
            "token_type": "Bearer",
            "expires_in": ACCESS_TTL,
            "refresh_token": refresh,
            "scope": scope,
        }

    def exchange(self, form: dict[str, str]) -> dict[str, Any]:
        grant = form.get("grant_type") or ""
        if grant == "refresh_token":
            return self._refresh(form)
        if grant != "authorization_code":
            raise ValueError("unsupported grant_type")
        code = form.get("code") or ""
        verifier = form.get("code_verifier") or ""
        client_id = form.get("client_id") or ""
        redirect = form.get("redirect_uri") or ""
        with self._con() as con:
            row = con.execute("SELECT * FROM codes WHERE code = ?", (code,)).fetchone()
            if row is None or row["used"] or row["expires_at"] < _now():
                raise ValueError("invalid or expired code")
            if row["client_id"] != client_id or row["redirect_uri"] != redirect:
                raise ValueError("code does not match this client")
            if pkce_s256(verifier) != row["challenge"]:
                raise ValueError("PKCE verification failed")
            con.execute("UPDATE codes SET used = 1 WHERE code = ?", (code,))
            scope = row["scope"]
        return self._store_pair(client_id, scope)

    def _refresh(self, form: dict[str, str]) -> dict[str, Any]:
        raw = form.get("refresh_token") or ""
        client_id = form.get("client_id") or ""
        digest = _hash(raw)
        with self._con() as con:
            row = con.execute(
                "SELECT * FROM tokens WHERE token_hash = ? AND kind = 'refresh'",
                (digest,),
            ).fetchone()
            if row is None or row["expires_at"] < _now() or (client_id and row["client_id"] != client_id):
                raise ValueError("invalid refresh token")
            con.execute("DELETE FROM tokens WHERE token_hash = ? OR pair_hash = ?", (digest, digest))
            scope = row["scope"]
            owner = row["client_id"]
        return self._store_pair(owner, scope)

    def valid(self, token: str | None) -> bool:
        if not token:
            return False
        digest = _hash(token)
        with self._con() as con:
            row = con.execute(
                "SELECT expires_at, kind FROM tokens WHERE token_hash = ?",
                (digest,),
            ).fetchone()
        return bool(row and row["kind"] == "access" and row["expires_at"] >= _now())


def form_dict(raw: str) -> dict[str, str]:
    return {k: v for k, v in parse_qsl(raw, keep_blank_values=True)}


def oauth_db_path() -> Path:
    from graphify.cartograph import cartograph_home

    return cartograph_home() / "oauth.db"


def server_from_env(operator_secret: str | None = None) -> OAuthServer:
    secret = operator_secret if operator_secret is not None else (
        os.environ.get("CARTOGRAPH_API_KEY") or os.environ.get("GRAPHIFY_API_KEY") or ""
    )
    return OAuthServer(oauth_db_path(), secret)
