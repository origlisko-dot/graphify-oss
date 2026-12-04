# Copyright 2026 Cartograph contributors.
# SPDX-License-Identifier: Apache-2.0
"""HTTP routes for the console, OAuth, and verified git webhooks."""

from __future__ import annotations

import json
from pathlib import Path


def make_routes(graph_path: str, *, oauth=None, webhook_secret: str | None = None, mcp_path: str = "/mcp"):
    from starlette.requests import Request
    from starlette.responses import HTMLResponse, JSONResponse, PlainTextResponse, StreamingResponse
    from starlette.routing import Route

    from graphify.cartograph_console import console_html, wiki_markdown
    from graphify.paths import graph_root_for

    cache: dict = {}

    def load_graph():
        path = Path(graph_path)
        if not path.is_file():
            return None
        stamp = (path.stat().st_mtime_ns, path.stat().st_size)
        if cache.get("stamp") == stamp:
            return cache["graph"]
        from graphify.serve import _load_graph

        graph = _load_graph(str(path))
        cache["stamp"] = stamp
        cache["graph"] = graph
        return graph

    def root() -> Path:
        return graph_root_for(Path(graph_path))

    def issuer(request: Request) -> str:
        return str(request.base_url).rstrip("/")

    async def console(_request: Request):
        return HTMLResponse(console_html())

    async def city(_request: Request):
        from graphify.cartograph_city import build_scene
        from graphify.cartograph_history import read_history
        from graphify.cartograph_rules import violation_files

        graph = load_graph()
        repo = root()
        return JSONResponse(build_scene(
            graph,
            history=read_history(repo),
            violation_files=violation_files(graph, repo),
        ))

    async def search(request: Request):
        from graphify.cartograph import dispatch

        graph = load_graph()
        semantic = request.query_params.get("semantic") in {"1", "true", "yes"}
        text = dispatch(
            "graphify_find",
            {"name": request.query_params.get("q") or "", "semantic": semantic},
            graph,
            graph_path=graph_path,
            root=root(),
            loaded=graph is not None,
        )
        return JSONResponse(json.loads(text))

    async def node(request: Request):
        from graphify.cartograph import dispatch

        graph = load_graph()
        text = dispatch(
            "graphify_node",
            {"symbol": request.query_params.get("id") or ""},
            graph,
            graph_path=graph_path,
            root=root(),
            loaded=graph is not None,
        )
        return JSONResponse(json.loads(text))

    async def impact(request: Request):
        from graphify.cartograph import dispatch

        graph = load_graph()
        text = dispatch(
            "graphify_impact",
            {"target": request.query_params.get("target") or "", "include_risk": True},
            graph,
            graph_path=graph_path,
            root=root(),
            loaded=graph is not None,
        )
        return JSONResponse(json.loads(text))

    async def memories(_request: Request):
        from graphify.cartograph import list_memories

        rows = list_memories(root=root())
        return JSONResponse({"memories": [
            {"id": row["id"], "status": row["status"], "text": row["text"]} for row in rows
        ]})

    async def wiki(_request: Request):
        return PlainTextResponse(wiki_markdown(load_graph()))

    async def ask(request: Request):
        import os
        from urllib.request import Request as UrlRequest, urlopen

        from graphify.cartograph import _seeds

        body = await request.json()
        question = str(body.get("question") or "")
        graph = load_graph()
        seeds = _seeds(graph, question) if graph is not None and question else []
        context = "; ".join(f"{row.get('label')} ({row.get('source_file')})" for row in seeds[:8])
        note = (
            "No LLM key is configured, so this is the graph context only. "
            "Set CARTOGRAPH_LLM_URL to a local OpenAI-compatible endpoint to add a written answer."
        )
        answer = None
        llm = os.environ.get("CARTOGRAPH_LLM_URL")
        if llm and question:
            try:
                payload = json.dumps({"question": question, "context": context}).encode()
                req = UrlRequest(llm, data=payload, headers={"Content-Type": "application/json"})
                with urlopen(req, timeout=8) as resp:  # noqa: S310 - operator-configured local endpoint
                    answer = resp.read().decode("utf-8", errors="replace")[:4000]
                note = "Answer from the configured local model, grounded in graph seeds."
            except Exception as exc:
                note = f"The configured model did not answer ({type(exc).__name__}). Showing graph context."
        return JSONResponse({
            "mode": "llm" if answer else "graph",
            "question": question,
            "answer": answer,
            "seeds": seeds,
            "note": note,
            "summary": f"{len(seeds)} seed node(s) for the question.",
        })

    async def activity(_request: Request):
        from graphify.cartograph_activity import session_report

        return JSONResponse(session_report())

    async def activity_stream(_request: Request):
        import asyncio

        from graphify.cartograph_activity import HUB

        sub = HUB.subscribe()

        async def gen():
            try:
                yield "retry: 2000\n\n"
                while True:
                    try:
                        event = await asyncio.to_thread(sub.get, True, 12)
                    except Exception:
                        yield ": keepalive\n\n"
                        continue
                    yield "data: " + json.dumps(event) + "\n\n"
            finally:
                HUB.unsubscribe(sub)

        return StreamingResponse(gen(), media_type="text/event-stream")

    async def rules(_request: Request):
        from graphify.cartograph_rules import check_graph

        return JSONResponse(check_graph(load_graph(), root()))

    routes = [
        Route("/cartograph", endpoint=console, methods=["GET"]),
        Route("/api/city", endpoint=city, methods=["GET"]),
        Route("/api/search", endpoint=search, methods=["GET"]),
        Route("/api/node", endpoint=node, methods=["GET"]),
        Route("/api/impact", endpoint=impact, methods=["GET"]),
        Route("/api/memories", endpoint=memories, methods=["GET"]),
        Route("/api/wiki", endpoint=wiki, methods=["GET"]),
        Route("/api/ask", endpoint=ask, methods=["POST"]),
        Route("/api/activity", endpoint=activity, methods=["GET"]),
        Route("/api/activity/stream", endpoint=activity_stream, methods=["GET"]),
        Route("/api/rules", endpoint=rules, methods=["GET"]),
    ]

    if oauth is not None:
        async def protected(request: Request):
            base = issuer(request)
            return JSONResponse(oauth.resource_metadata(base, base + mcp_path))

        async def authorization(request: Request):
            return JSONResponse(oauth.authorization_metadata(issuer(request)))

        async def register(request: Request):
            try:
                body = await request.json()
            except Exception:
                return JSONResponse({"error": "invalid_client_metadata"}, status_code=400)
            try:
                return JSONResponse(oauth.register(body), status_code=201)
            except ValueError as exc:
                return JSONResponse({"error": str(exc)}, status_code=400)

        async def authorize(request: Request):
            params = dict(request.query_params)
            secret = request.headers.get("authorization", "")
            if secret.lower().startswith("bearer "):
                secret = secret.split(" ", 1)[1]
            else:
                secret = request.query_params.get("approval") or ""
            if not oauth.consent_ok(secret):
                return HTMLResponse(_CONSENT)
            try:
                target = oauth.issue_code(params)
            except ValueError as exc:
                return JSONResponse({"error": str(exc)}, status_code=400)
            from starlette.responses import RedirectResponse
            return RedirectResponse(target, status_code=302)

        async def token(request: Request):
            form = await request.form()
            try:
                return JSONResponse(oauth.exchange({k: str(form.get(k) or "") for k in form.keys()}))
            except ValueError as exc:
                return JSONResponse({"error": "invalid_grant", "error_description": str(exc)}, status_code=400)

        routes.extend([
            Route("/.well-known/oauth-protected-resource", endpoint=protected, methods=["GET"]),
            Route("/.well-known/oauth-authorization-server", endpoint=authorization, methods=["GET"]),
            Route("/register", endpoint=register, methods=["POST"]),
            Route("/authorize", endpoint=authorize, methods=["GET"]),
            Route("/token", endpoint=token, methods=["POST"]),
        ])

    if webhook_secret:
        async def github(request: Request):
            body = await request.body()
            from graphify.cartograph_hooks import changed_files_from_push, parse_payload, reindex_files, verify_github

            if not verify_github(webhook_secret, body, request.headers.get("x-hub-signature-256")):
                return JSONResponse({"error": "invalid signature"}, status_code=401)
            files = changed_files_from_push(parse_payload(body))
            dry = request.headers.get("x-cartograph-dry-run") == "1"
            return JSONResponse(reindex_files(root(), files, dry_run=dry))

        async def gitlab(request: Request):
            body = await request.body()
            from graphify.cartograph_hooks import changed_files_from_push, parse_payload, reindex_files, verify_gitlab

            if not verify_gitlab(
                webhook_secret,
                body,
                request.headers.get("x-gitlab-token"),
                request.headers.get("x-gitlab-signature"),
            ):
                return JSONResponse({"error": "invalid signature"}, status_code=401)
            files = changed_files_from_push(parse_payload(body))
            dry = request.headers.get("x-cartograph-dry-run") == "1"
            return JSONResponse(reindex_files(root(), files, dry_run=dry))

        routes.extend([
            Route("/hooks/github", endpoint=github, methods=["POST"]),
            Route("/hooks/gitlab", endpoint=gitlab, methods=["POST"]),
        ])
    return routes


_CONSENT = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Cartograph authorize</title></head>
<body>
<h1>Cartograph</h1>
<p>Approve this MCP client by resubmitting with the server API key as a bearer token,
or add <code>?approval=YOUR_KEY</code>. OAuth does not grant access by itself.</p>
</body></html>
"""
