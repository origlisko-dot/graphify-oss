# Releasing Cartograph

The product name, the `cartograph` command, and the container image are
Cartograph. The Python distribution stays `graphifyy` so `graphify`,
`graphify-mcp`, and `uv tool install graphifyy` keep working, and so this
fork can still take upstream graphifyy changes. Upstream attribution stays
in `NOTICE`. The license stays Apache-2.0.

This document builds the artifacts. It does not upload them.

## Wheel and sdist

From a clean checkout, with the dev tools installed (`uv sync` or
`pip install build`):

```bash
python -m build
```

That writes:

```text
dist/graphifyy-0.9.127.tar.gz
dist/graphifyy-0.9.127-py3-none-any.whl
```

The version comes from `pyproject.toml`. Confirm the wheel before anyone
uploads it:

```bash
python -m twine check dist/*
unzip -p dist/graphifyy-*.whl '*/entry_points.txt'
```

`entry_points.txt` should list `graphify`, `graphify-mcp`, and `cartograph`.

## PyPI

Do not point this fork at the upstream `graphifyy` project on PyPI.
`.github/workflows/publish.yml` is the upstream trusted-publisher workflow
and it targets that project. Leave it unrun here.

To ship a fork-owned package later:

1. Register a new PyPI project whose name is not `graphifyy`.
2. Add a trusted publisher for this repository and a workflow you control.
3. Upload the artifacts you just built with `twine upload dist/*`, or with
   that workflow, only after the project name in `pyproject.toml` matches
   the project you registered.

Until that name change, install from a checkout:

```bash
pip install '.[mcp]'
# or
uv tool install --from . graphifyy
```

## Container

`.github/workflows/cartograph-docker.yml` pushes
`ghcr.io/<owner>/cartograph` on a GitHub Release or a manual run. It uses
the workflow's `GITHUB_TOKEN` and does not need a saved secret. It does not
run on pull requests.

Locally:

```bash
docker build -t cartograph .
docker run -e CARTOGRAPH_API_KEY=secret -p 8080:8080 -v "$PWD":/work cartograph
```

The image runs as the `cartograph` user and serves HTTP with OAuth and the
daily refresh schedule.
