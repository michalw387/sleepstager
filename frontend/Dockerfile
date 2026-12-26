# Build the interface, then serve it with Caddy, which also forwards requests to the API.
FROM node:22-slim AS frontend
WORKDIR /app
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend .
RUN npm run build

# Rate limiting is a plugin, and Caddy plugins have to be compiled in.
FROM caddy:2.11-builder AS caddy
RUN xcaddy build v2.11.9 \
    --with github.com/mholt/caddy-ratelimit@5625512f24f6f59d6f64fb3aafe5eecff0b286db

FROM caddy:2.11
COPY --from=caddy /usr/bin/caddy /usr/bin/caddy
COPY frontend/Caddyfile /etc/caddy/Caddyfile
COPY --from=frontend /app/dist /srv
