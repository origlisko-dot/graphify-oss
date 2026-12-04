FROM python:3.12-slim-bookworm

RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/cartograph
COPY . .
RUN pip install --no-cache-dir '.[mcp]'

EXPOSE 8080
ENV CARTOGRAPH_SCHEDULE="0 6 * * *"
# Set CARTOGRAPH_API_KEY before binding a non-loopback host.
# --oauth keeps API-key auth and adds OAuth 2.1 with PKCE.
# --schedule pulls and re-indexes once a day inside the container.
ENTRYPOINT ["python", "-m", "graphify.cartograph"]
CMD ["serve", "--transport", "http", "--host", "0.0.0.0", "--port", "8080", "--oauth", "--schedule"]
