FROM python:3.14.4-slim@sha256:2ca02f32b4d9d893863367ce07ec1972819f476dd38d8612f2a9cb6a41cbb727 AS builder

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PATH="/opt/artifact-venv/bin:${PATH}"

RUN apt-get update \
    && apt-get install --yes --no-install-recommends \
        git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build
COPY environment/build-requirements.lock ./build-requirements.lock
COPY environment/requirements.lock ./requirements.lock
RUN python -m venv /opt/artifact-venv \
    && /opt/artifact-venv/bin/python -m pip install \
        --requirement build-requirements.lock \
    && /opt/artifact-venv/bin/python -m pip install \
        --build-constraint build-requirements.lock \
        --only-binary=ConfigSpace,numpy,pandas,scipy \
        --requirement requirements.lock \
    && /opt/artifact-venv/bin/python -m pip check


FROM python:3.14.4-slim@sha256:2ca02f32b4d9d893863367ce07ec1972819f476dd38d8612f2a9cb6a41cbb727 AS runtime

ARG ARTIFACT_UID=1000
ARG ARTIFACT_GID=1000

ENV AAAI27_CONTAINER=1 \
    DISABLE_RUSTAMER=1 \
    HOME=/tmp \
    PATH="/opt/artifact-venv/bin:${PATH}" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONHASHSEED=0 \
    PYTHONUNBUFFERED=1 \
    XDG_CACHE_HOME=/tmp/.cache

RUN groupadd --gid "${ARTIFACT_GID}" artifact \
    && useradd \
        --uid "${ARTIFACT_UID}" \
        --gid "${ARTIFACT_GID}" \
        --no-create-home \
        --shell /usr/sbin/nologin \
        artifact \
    && mkdir -p \
        /artifact/experiments/RL \
        /artifact/experiments/augmented \
    && chown -R artifact:artifact /artifact

COPY --from=builder /opt/artifact-venv/ /opt/artifact-venv/

WORKDIR /artifact
COPY --chown=artifact:artifact code/ ./code/
COPY --chown=artifact:artifact environment/ ./environment/
COPY --chown=artifact:artifact rl-tool/ ./rl-tool/
COPY --chown=artifact:artifact slurm/ ./slurm/
COPY --chown=artifact:artifact \
    ARTIFACT_MANIFEST.json \
    LICENSE \
    README.md \
    compose.yaml \
    datasets.json \
    run_analysis.py \
    run_planning.py \
    run_refinement.py \
    run_training.py \
    setup_environment.sh \
    test_dataset_build.py \
    test_dataset_policy.py \
    test_experiment_routing.py \
    test_installation.py \
    verify_artifact.py \
    ./

USER artifact

CMD ["python", "test_installation.py"]
