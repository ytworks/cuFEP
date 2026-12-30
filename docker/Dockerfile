# syntax=docker/dockerfile:1
#
# Official cuFEP runtime image.
#
#   docker build -f docker/Dockerfile -t cufep:latest .
#   docker run --rm --gpus all cufep:latest check-env
#
# Build args:
#   WITH_CUPOTENTIAL=1   build and install the cuPotential OpenMM plugin (default).
#                        Set to 0 for a stock-OpenMM-only image ("-stock" variant)
#                        that contains no NVIDIA proprietary runtime.
#
# The plugin is built from source in a stage of its own: the tree of
# CUPOTENTIAL_REPOSITORY at CUPOTENTIAL_COMMIT (NVIDIA's cuPotential 0.3.5 with an
# integrator that also runs Systems whose constraints need CCMA, for OpenMM 8.6),
# against the OpenMM of this image. The cuPotential runtime (libcupo) is downloaded
# from NVIDIA's GitHub release at build time, checked against
# CUPOTENTIAL_RUNTIME_SHA256, and is governed by the NVIDIA Software License
# Agreement; its licence texts are copied to /licenses. See docs/LICENSING.md before
# publishing an image.

ARG CUDA_VERSION=13.4.3
ARG WITH_CUPOTENTIAL=1

# === the scientific stack (conda-forge, one OpenMM only) ========================
FROM nvcr.io/nvidia/cuda:${CUDA_VERSION}-base-ubuntu24.04 AS environment

ENV DEBIAN_FRONTEND=noninteractive \
    MAMBA_ROOT_PREFIX=/opt/conda \
    PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update -qq \
 && apt-get install -y --no-install-recommends ca-certificates curl bzip2 \
 && rm -rf /var/lib/apt/lists/*

RUN curl -fsSL https://micro.mamba.pm/api/micromamba/linux-64/latest \
  | tar -xj -C /usr/local bin/micromamba

# Exactly the packages of the lock, each checked against its checksum: those of
# docker/environment.yml and docker/environment-rbfe.yml (atom mapping, networks and
# MLE of the relative binding free energies). Nothing is resolved here, so a rebuild
# cannot change a package.
COPY docker/conda-linux-64.lock /tmp/conda-linux-64.lock
RUN micromamba create -y -n cufep -f /tmp/conda-linux-64.lock \
 && micromamba clean -a -y

# === the cuPotential plugin, built against the OpenMM of that environment ========
# WITH_CUPOTENTIAL=0: nothing is built and nothing of NVIDIA's runtime is fetched.
FROM environment AS plugin-0
RUN mkdir -p /out/licenses

FROM nvcr.io/nvidia/cuda:${CUDA_VERSION}-devel-ubuntu24.04 AS plugin-1

ARG CUPOTENTIAL_REPOSITORY=https://github.com/ytworks/cuPotential.git
ARG CUPOTENTIAL_COMMIT=92c0a4f298c44a612e984cd0143cce025c6406dc
# sha256 of libcupo.so.0.3.5 of NVIDIA's release v0.3.5 (the tree's RELEASE_TAG)
ARG CUPOTENTIAL_RUNTIME_SHA256=da4f3a289acc208f08c1fd3212f51de4260a0a3b408a61d63b5a284995f4e966
# empty: every architecture the runtime holds (sm_75 to sm_120); or a list such as 120
ARG CUPOTENTIAL_CUDA_ARCHITECTURES=

ENV DEBIAN_FRONTEND=noninteractive \
    MAMBA_ROOT_PREFIX=/opt/conda \
    PIP_NO_CACHE_DIR=1

RUN apt-get update -qq \
 && apt-get install -y --no-install-recommends ca-certificates git make binutils python3 \
 && rm -rf /var/lib/apt/lists/*

# The environment of the image, at the path the image has it, and /opt/openmm, where
# the build of the plugin looks for OpenMM. CMake and SWIG are tools of the build
# only: SWIG from conda-forge, whose runtime is the one OpenMM's Python module was
# made with.
COPY --from=environment /usr/local/bin/micromamba /usr/local/bin/micromamba
COPY --from=environment /opt/conda /opt/conda
RUN micromamba create -y -p /opt/build-tools -c conda-forge "cmake=4.5.*" "swig=4.5.1" \
 && micromamba clean -a -y \
 && ln -s /opt/conda/envs/cufep /opt/openmm \
 && ln -s /opt/build-tools/bin/swig /opt/openmm/bin/swig
ENV PATH=/opt/build-tools/bin:${PATH} \
    Python3_ROOT_DIR=/opt/openmm

# The source at the commit, which names its content.
RUN git init -q /src \
 && cd /src \
 && git remote add origin "${CUPOTENTIAL_REPOSITORY}" \
 && git fetch -q --depth 1 origin "${CUPOTENTIAL_COMMIT}" \
 && git checkout -q FETCH_HEAD \
 && test "$(git rev-parse HEAD)" = "${CUPOTENTIAL_COMMIT}"

# NVIDIA's runtime from NVIDIA's release, checked before anything is built with it;
# then the plugin (plugins/openmm/run_build, which finds the runtime in build/) and
# its wheel, made by the Python of the environment.
RUN cd /src \
 && CUPO_REPOSITORY=NVIDIA/cuPotential python3 fetch_cupo \
 && echo "${CUPOTENTIAL_RUNTIME_SHA256}  build/libcupo.so.0.3.5" | sha256sum -c - \
 && CUDA_ARCHITECTURES="${CUPOTENTIAL_CUDA_ARCHITECTURES}" plugins/openmm/run_build \
 && series="$(/opt/openmm/bin/python -c 'import openmm.version as v; print(".".join(v.short_version.split(".")[:2]))')" \
 && mkdir -p /out/licenses \
 && /opt/openmm/bin/python -m pip wheel --no-deps --no-build-isolation \
        "plugins/openmm/build/openmm-${series}/package" -w /out \
 && for f in LICENSE LICENSE-apache.txt LICENSE-cupo.txt NOTICE THIRD-PARTY.txt; do \
      cp -L "/src/${f}" "/out/licenses/cuPotential-${f}"; \
    done \
 && git -C /src rev-parse HEAD > /out/commit

FROM plugin-${WITH_CUPOTENTIAL} AS plugin

# === the image ==================================================================
FROM environment

# The plugin is installed without its requirements of pip: OpenMM and the CUDA
# libraries it loads (cudart, cuFFT, nvJitLink, NVRTC) are those of the environment.
RUN --mount=type=bind,from=plugin,source=/out,target=/tmp/plugin \
    mkdir -p /licenses \
 && if ls /tmp/plugin/*.whl > /dev/null 2>&1; then \
      micromamba run -n cufep pip install --no-deps /tmp/plugin/*.whl \
   && cp /tmp/plugin/licenses/* /licenses/ \
   && cp /tmp/plugin/commit /licenses/cuPotential-COMMIT; \
    fi

# --- cuFEP itself -------------------------------------------------------------
COPY pyproject.toml README.md LICENSE /opt/cufep/
COPY src /opt/cufep/src
COPY benchmarks /opt/cufep/benchmarks
COPY examples /opt/cufep/examples
# Keep the selection and scoring code on the same revision as the engine for multi-stage runs.
COPY spikes/rbfe_grand_*.py spikes/rbfe_water_membrane.py spikes/m0_04_membrane_barostat.py spikes/m35_bulk_water_gcmc.py /opt/cufep/spikes/
RUN micromamba run -n cufep pip install --no-deps /opt/cufep \
 && cp /opt/cufep/LICENSE /licenses/cuFEP-LICENSE

# A world-writable home so the image works with `--user $(id -u):$(id -g)`.
RUN mkdir -p /home/cufep /work && chmod 1777 /home/cufep /work
ENV HOME=/home/cufep \
    CUFEP_DATA=/opt/cufep \
    PATH=/opt/conda/envs/cufep/bin:${PATH} \
    CONDA_PREFIX=/opt/conda/envs/cufep \
    OPENMM_PLUGIN_DIR=/opt/conda/envs/cufep/lib/plugins \
    MPLBACKEND=Agg

COPY docker/entrypoint.sh /usr/local/bin/cufep-entrypoint
RUN chmod 755 /usr/local/bin/cufep-entrypoint

USER 1000:1000
WORKDIR /work
ENTRYPOINT ["/usr/local/bin/cufep-entrypoint"]
CMD ["--help"]
