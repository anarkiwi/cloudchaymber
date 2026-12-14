ARG PYTHON_VERSION=3.12

FROM rust:1.100-slim-trixie AS rust

FROM python:${PYTHON_VERSION}-slim-trixie AS pydeps
WORKDIR /src
COPY pyproject.toml .
RUN python -c "import tomllib; p = tomllib.load(open('pyproject.toml', 'rb'))['project']; \
print('\n'.join(p['dependencies'] + p['optional-dependencies']['dev']))" > /requirements.txt \
    && pip install --no-cache-dir -r /requirements.txt

FROM pydeps AS toolchain
RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev \
    && rm -rf /var/lib/apt/lists/*
ENV RUSTUP_HOME=/usr/local/rustup CARGO_HOME=/usr/local/cargo PATH=/usr/local/cargo/bin:$PATH
COPY --from=rust /usr/local/rustup /usr/local/rustup
COPY --from=rust /usr/local/cargo /usr/local/cargo
RUN rustup component add rustfmt clippy && pip install --no-cache-dir maturin

FROM python:${PYTHON_VERSION}-slim-trixie AS sleigh
COPY docker/sleigh-requirements.txt /sleigh-requirements.txt
RUN pip install --no-cache-dir -r /sleigh-requirements.txt \
    && python -m deity_informant.sleigh.build --out /sleigh

FROM toolchain AS icicle
WORKDIR /icicle
COPY tests/icicle/Cargo.toml tests/icicle/Cargo.lock ./
RUN mkdir src && echo "fn main() {}" > src/main.rs && cargo build --release --locked
COPY tests/icicle/src src
RUN touch src/main.rs \
    && cargo fmt --check \
    && cargo clippy --release --locked -- -D warnings \
    && cargo build --release --locked

FROM toolchain AS build
WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY crates/cloudchaymber-pcode/Cargo.toml crates/cloudchaymber-pcode/
COPY crates/cloudchaymber-sem/Cargo.toml crates/cloudchaymber-sem/
COPY crates/cloudchaymber-flow/Cargo.toml crates/cloudchaymber-flow/
COPY crates/cloudchaymber-py/Cargo.toml crates/cloudchaymber-py/
RUN for c in pcode sem flow py; do mkdir -p crates/cloudchaymber-$c/src \
        && touch crates/cloudchaymber-$c/src/lib.rs; done \
    && cargo fetch --locked
COPY pyproject.toml README.md LICENSE ./
COPY crates crates
COPY cloudchaymber cloudchaymber
RUN cargo fmt --all --check \
    && cargo clippy --workspace --all-targets --locked -- -D warnings \
    && cargo test --workspace --locked \
    && maturin build --release --locked -i python -o /wheels

FROM pydeps AS test
ENV OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONPATH=/src \
    CLOUDCHAYMBER_SLEIGH=/sleigh CLOUDCHAYMBER_ICICLE=/usr/local/bin/icicle-6510
COPY --from=sleigh /sleigh /sleigh
COPY --from=icicle /icicle/target/release/icicle-6510 /usr/local/bin/
WORKDIR /src
COPY . .
COPY --from=build /wheels /wheels
RUN python -c "import glob, zipfile; z = zipfile.ZipFile(glob.glob('/wheels/*.whl')[0]); \
[z.extract(n, '.') for n in z.namelist() if n.startswith('cloudchaymber/_native')]" \
    && python -c "from cloudchaymber import isa; isa.template(0xA9)"
CMD ["docker/check.sh"]
