FROM nvcr.io/nvidia/tritonserver:24.12-py3

ENV CUDA_DEVICE_ORDER=PCI_BUS_ID
ENV CUDA_VISIBLE_DEVICES=0
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV WORKDIR="/cv_root"

# install opencv reqs
RUN apt-get update -y --no-install-recommends \
    && apt-get install -y --no-install-recommends python3-venv ffmpeg libsm6 libxext6 vim \
    && apt-get clean

# remove cache
RUN apt-get autoremove -y \
    && rm -rf /var/lib/apt/lists/*

WORKDIR ${WORKDIR}

# setup virtual env for python
ENV VIRTUAL_ENV="${WORKDIR}/venv"
RUN python3 -m venv $VIRTUAL_ENV
ENV PATH="$VIRTUAL_ENV/bin:$PATH"

# install poetry in its own venv, so that its packages do not mix with the project
RUN python3 -m venv /opt/poetry \
    && /opt/poetry/bin/pip install --no-cache-dir poetry==2.4.1

# install the exact versions from poetry.lock into $VIRTUAL_ENV
COPY pyproject.toml poetry.lock "${WORKDIR}/"
RUN /opt/poetry/bin/poetry install --only main --no-root --no-interaction \
    && rm -rf /root/.cache/pypoetry

# copy all model files into docker container
RUN mkdir -p "${WORKDIR}/models"
COPY models "${WORKDIR}/models"

# for running fast api with triton server
COPY ./uvicorn_server/start_servers.sh "${WORKDIR}/"
COPY ./uvicorn_server/server.py "${WORKDIR}/"
RUN mkdir -p "${WORKDIR}/human_body_length_est"
COPY human_body_length_est "${WORKDIR}/"

RUN chmod u+x "${WORKDIR}/start_servers.sh"
CMD /bin/bash "${WORKDIR}/start_servers.sh"
