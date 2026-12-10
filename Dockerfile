# Cartograph MCP server as a shared HTTP service.
#
# Build:  docker build -t cartograph .
# Run:    docker run -p 8080:8080 -e CARTOGRAPH_API_KEY="$SECRET" \
#             -v "$PWD":/work cartograph
#
# The process is not root. --schedule pulls and re-indexes /work once a day.
# --oauth adds OAuth 2.1 with PKCE; the API key still authorizes requests.
FROM python:3.12-slim-bookworm

LABEL org.opencontainers.image.title="Cartograph" \
      org.opencontainers.image.description="Self-hosted code graph for MCP clients. Engine: graphifyy (Apache-2.0)." \
      org.opencontainers.image.licenses="Apache-2.0"

RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/cartograph
COPY . .
RUN pip install --no-cache-dir '.[mcp]' \
    && useradd --create-home --uid 10001 cartograph

USER cartograph
WORKDIR /work
EXPOSE 8080
ENV CARTOGRAPH_SCHEDULE="0 6 * * *"
ENTRYPOINT ["python", "-m", "graphify.cartograph"]
CMD ["serve", "--transport", "http", "--host", "0.0.0.0", "--port", "8080", "--oauth", "--schedule"]
