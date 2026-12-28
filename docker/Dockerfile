# syntax=docker/dockerfile:1.7
# Falcor2 + falcor2_volpath_sm development image (Vulkan + hardware ray queries).
#
# Build:  docker compose build            (first build compiles Falcor2 + vcpkg deps incl. USD; slow)
# Run:    docker compose run --rm dev     (interactive shell, repo bind-mounted at /workspace)
#
# Requires the NVIDIA Container Toolkit on the host and `--gpus all` with
# NVIDIA_DRIVER_CAPABILITIES including `graphics` so the Vulkan driver libraries are mounted.

ARG UBUNTU_VERSION=24.04

# ---------------------------------------------------------------------------
# base: runtime libraries, Vulkan loader + NVIDIA ICD, Python venv
# ---------------------------------------------------------------------------
FROM ubuntu:${UBUNTU_VERSION} AS base

ENV DEBIAN_FRONTEND=noninteractive \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=all \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        python3 python3-dev python3-venv \
        libvulkan1 vulkan-tools \
        libx11-6 libxrandr2 libxinerama1 libxcursor1 libxi6 libxext6 \
        libgl1 libglu1-mesa libegl1 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# The NVIDIA Container Toolkit mounts the driver libraries (incl. libnvidia-rtcore) but no
# Vulkan ICD manifest. The manifest points at libEGL_nvidia (headless); the GLX entry point
# fails in a container without an X server (vkCreateInstance -> ERROR_INCOMPATIBLE_DRIVER).
COPY docker/nvidia_icd.json /etc/vulkan/icd.d/nvidia_icd.json

RUN python3 -m venv /opt/venv
ENV VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:${PATH}

# ---------------------------------------------------------------------------
# falcor2: build NVlabs/falcor2 (and its bundled slangpy) from source
# ---------------------------------------------------------------------------
FROM base AS falcor2

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential git curl zip unzip tar pkg-config \
        autoconf automake autoconf-archive libtool bison flex \
        xorg-dev libxinerama-dev libxcursor-dev libglu1-mesa-dev \
        linux-libc-dev \
    && rm -rf /var/lib/apt/lists/*

# Falcor2's CMake presets want a recent CMake + Ninja on PATH (pyproject pins cmake 3.31.6).
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install "cmake==3.31.6" ninja

# Pin a Falcor2 commit for reproducible images; override with --build-arg FALCOR2_REF=<sha|branch>.
ARG FALCOR2_REPO=https://github.com/NVlabs/falcor2.git
ARG FALCOR2_REF=897e64223e673890e978307ec4e2a2bbc8daf092

RUN git clone ${FALCOR2_REPO} /opt/falcor2 \
    && cd /opt/falcor2 \
    && git checkout ${FALCOR2_REF} \
    && git submodule sync --recursive \
    && git submodule update --init --recursive --jobs 8

WORKDIR /opt/falcor2

# Mirrors falcor2/tools/pipinstall.sh (skips the AI-skills setup step of setup.sh).
# The vcpkg binary cache is kept in a BuildKit cache mount so a rebuild of this layer
# does not recompile USD and friends from scratch.
RUN --mount=type=cache,target=/root/.cache/pip \
    --mount=type=cache,target=/root/.cache/vcpkg \
    set -eux; \
    pip install -r requirements-dev.txt; \
    NO_CMAKE_BUILD=1 pip install --editable external/slangpy; \
    NO_CMAKE_BUILD=1 pip install --editable .; \
    python tools/build.py; \
    # Drop build scratch (~4.5 GB): vcpkg buildtrees/packages/downloads, CMake FetchContent
    # *-subbuild scaffolding, Slang debug symbols, object files. Runtime libs and bindings stay.
    rm -rf build/buildtrees build/packages build/downloads \
           external/slangpy/external/vcpkg/buildtrees \
           external/slangpy/external/vcpkg/downloads \
           external/slangpy/external/vcpkg/packages \
           build/linux-gcc/_deps/*-subbuild \
           build/linux-gcc/_deps/slang_debug_info-src; \
    find build -name '*.o' -delete; \
    python -c "import falcor2, slangpy; print('falcor2', falcor2.__file__); print('slangpy', slangpy.__file__)"

# Optional PyTorch for make_torch_render_function() (--build-arg INSTALL_TORCH=1).
ARG INSTALL_TORCH=0
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cu128
RUN --mount=type=cache,target=/root/.cache/pip \
    if [ "${INSTALL_TORCH}" = "1" ]; then \
        pip install torch --index-url ${TORCH_INDEX_URL} && python tools/install_slangpy_torch.py; \
    fi

# ---------------------------------------------------------------------------
# dev: this repository, installed editable at /workspace
# ---------------------------------------------------------------------------
FROM falcor2 AS dev

WORKDIR /workspace
COPY . /workspace
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --editable ".[dev]" \
    && chmod -R a+rwX /workspace

# Non-root users (compose runs as the host UID) need a writable HOME for shader/kernel caches.
ENV HOME=/tmp/home
RUN mkdir -p /tmp/home && chmod 1777 /tmp/home

CMD ["bash"]
