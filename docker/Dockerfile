ARG PYTHON_VERSION=3.12

FROM rust:1.100-slim-trixie AS rust

FROM python:${PYTHON_VERSION}-slim-trixie AS pydeps
WORKDIR /src
COPY pyproject.toml .
RUN apt-get update && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/* \
    && python -c "import tomllib; p = tomllib.load(open('pyproject.toml', 'rb'))['project']; \
print('\n'.join(p['dependencies'] + p['optional-dependencies']['dev']))" > /requirements.txt \
    && pip install --no-cache-dir -r /requirements.txt

FROM python:${PYTHON_VERSION}-slim-trixie AS toolchain
RUN apt-get update && apt-get install -y --no-install-recommends git gcc libc6-dev \
    && rm -rf /var/lib/apt/lists/*
ENV RUSTUP_HOME=/usr/local/rustup CARGO_HOME=/usr/local/cargo PATH=/usr/local/cargo/bin:$PATH
COPY --from=rust /usr/local/rustup /usr/local/rustup
COPY --from=rust /usr/local/cargo /usr/local/cargo
RUN rustup component add rustfmt clippy && pip install --no-cache-dir maturin

FROM toolchain AS build
WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY crates/awhbitahl-core/Cargo.toml crates/awhbitahl-core/
COPY crates/awhbitahl-py/Cargo.toml crates/awhbitahl-py/
RUN for c in core py; do mkdir -p crates/awhbitahl-$c/src \
        && touch crates/awhbitahl-$c/src/lib.rs; done \
    && cargo fetch --locked
COPY crates crates
ENV CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
RUN --mount=type=cache,target=/src/target cargo fmt --all --check \
    && cargo clippy --workspace --all-targets --locked -- -D warnings \
    && cargo test --workspace --locked --release
COPY pyproject.toml README.md LICENSE ./
COPY awhbitahl awhbitahl
RUN --mount=type=cache,target=/src/target maturin build --release --locked -i python -o /wheels

FROM python:${PYTHON_VERSION}-slim-trixie AS wheelcheck
COPY --from=build /wheels /wheels
COPY tools/import_all.py /check/import_all.py
RUN pip install --no-cache-dir /wheels/*.whl \
    && cd /check && python -I import_all.py

FROM pydeps AS test
ENV OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONPATH=/src
WORKDIR /src
COPY . .
COPY --from=build /wheels /wheels
RUN python -c "import glob, zipfile; z = zipfile.ZipFile(glob.glob('/wheels/*.whl')[0]); \
[z.extract(n, '.') for n in z.namelist() if n.startswith('awhbitahl/_native')]" \
    && pip install --no-cache-dir --no-deps /wheels/*.whl \
    && python -c "from awhbitahl import native; native.mpu_of()"
CMD ["docker/check.sh"]
