# Maxcalibur's match stack on Linux, for Arena experiment cards run in shards (local Docker or Prime sandboxes).
# Build context: python3 packages/arena/linux/context.py DIR, then `docker build DIR` (or `prime images push … --context DIR`).
FROM python:3.13-slim-bookworm

ARG NODE_VERSION=25.6.1
ARG RUST_VERSION=1.87.0
ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl xz-utils git build-essential pkg-config \
    && rm -rf /var/lib/apt/lists/* && git config --system safe.directory '*'
RUN arch="$(dpkg --print-architecture)"; case "$arch" in amd64) n=x64;; arm64) n=arm64;; *) exit 1;; esac; \
    curl -fsSL "https://nodejs.org/dist/v${NODE_VERSION}/node-v${NODE_VERSION}-linux-${n}.tar.xz" | tar -xJ -C /opt \
    && ln -s "/opt/node-v${NODE_VERSION}-linux-${n}/bin/node" /usr/local/bin/node
RUN curl -fsSL https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain "${RUST_VERSION}"
ENV PATH=/root/.cargo/bin:$PATH

WORKDIR /maxcalibur
# Engines first, so a code change doesn't rebuild Rust.
COPY engines /build/engines
ENV ENGINE_FLAGS="build-args=--features poke-engine/terastallization --no-default-features"
RUN python -m venv .venv-f34-external \
    && .venv-f34-external/bin/pip install requests==2.33.0 websockets==14.1 python-dateutil==2.8.0 \
    && .venv-f34-external/bin/pip install --config-settings "${ENGINE_FLAGS}" /build/engines/poke_engine-0.0.48.tar.gz \
    && for e in f72 f74; do \
         [ -f /build/engines/$e/readme.md ] || cp /build/engines/$e/README.md /build/engines/$e/readme.md; \
         .venv-f34-external/bin/pip wheel --no-deps --config-settings "${ENGINE_FLAGS}" -w /build/wheels/$e /build/engines/$e; \
       done
RUN python -m venv .venv && .venv/bin/pip install numpy==2.5.4 jax==0.11.2 jaxlib==0.11.2 ml_dtypes==0.6.0 opt_einsum==3.4.0 scipy==1.18.1

COPY payload /maxcalibur
COPY pin.py smoke.sh /maxcalibur/packages/arena/linux/
# The Linux pin: unpack the F72/F74 builds where their workers look, record every compiled hash,
# and point this image's copies of the pin checks at those Linux builds (sources and prior unchanged).
RUN .venv/bin/python packages/arena/linux/pin.py
CMD ["bash", "packages/arena/linux/smoke.sh"]
