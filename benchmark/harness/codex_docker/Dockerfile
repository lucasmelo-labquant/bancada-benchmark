FROM node:22-bookworm-slim

RUN npm install -g @openai/codex@0.147.0 \
    && mkdir -p /codex-home /workspace /ipc /opt/tcc /auth-out \
    && chown 65534:65534 /codex-home /workspace /ipc /auth-out

COPY bootstrap.mjs mcp_proxy.mjs /opt/tcc/

USER 65534:65534
WORKDIR /workspace
ENTRYPOINT ["node", "/opt/tcc/bootstrap.mjs"]
