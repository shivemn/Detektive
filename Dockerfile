# One image with every binary: detektive-consumer (the default),
# detektive-replay (built with Redpanda support), detektive-store,
# detektive-api and detektive-forward, plus the built analyst console that
# detektive-api serves.
#
#   docker build -t detektive:dev .
#
# Console stage: the React app, built to static files.
FROM node:22-bookworm-slim AS console
WORKDIR /console
COPY console/package.json console/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY console/ ./
RUN npm run build

# Build stage: compiles librdkafka from source, so it needs cmake and the
# curl headers (curl itself is not used at run time).
FROM rust:1-bookworm AS build
RUN apt-get update \
 && apt-get install -y --no-install-recommends cmake libcurl4-openssl-dev \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY crates ./crates
# the cache mounts keep downloaded crates and compiled dependencies between
# builds, so changing one source file does not rebuild librdkafka
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/src/target \
    cargo build --release --locked \
        -p detektive-consumer -p detektive-replay -p detektive-store -p detektive-api \
        -p detektive-forward --features detektive-replay/kafka \
 && cp target/release/detektive-consumer target/release/detektive-replay \
       target/release/detektive-store target/release/detektive-api \
       target/release/detektive-forward /usr/local/bin/

# Run stage: the binaries only need libc, libm and libgcc_s, which the slim
# image already has, and the forwarder needs CA certificates to reach a case
# manager over HTTPS.
FROM debian:bookworm-slim
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates \
 && rm -rf /var/lib/apt/lists/* \
 && useradd --system --uid 10001 --no-create-home detektive
COPY --from=build /usr/local/bin/detektive-consumer /usr/local/bin/detektive-replay \
     /usr/local/bin/detektive-store /usr/local/bin/detektive-api \
     /usr/local/bin/detektive-forward /usr/local/bin/
COPY --from=console /console/dist /usr/share/detektive/console
USER detektive
EXPOSE 9898 9897 8090
ENTRYPOINT ["detektive-consumer"]
