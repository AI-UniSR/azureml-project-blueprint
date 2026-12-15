# R environment for Azure ML jobs: R for the analysis, plus a small Python venv used only to talk to MLflow.
#
# The R version is fixed by the base image. The packages are the latest versions on CRAN when the image is built:
# a registered environment version keeps its image, so its package versions do not change afterwards.
FROM rocker/r-ver:4.4.3

ENV DEBIAN_FRONTEND=noninteractive
ENV TZ=Etc/UTC

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    python3-venv \
    python3-dev \
    build-essential \
    cmake \
    curl \
    ca-certificates \
    libcurl4-openssl-dev \
    libssl-dev \
    libxml2-dev \
    libpng-dev \
    libfontconfig1-dev \
    && rm -rf /var/lib/apt/lists/*

# Python virtual environment: mlflow + azureml-mlflow (the plugin that sends MLflow calls to Azure ML)
RUN python3 -m venv /opt/pyenv
RUN /opt/pyenv/bin/pip install --no-cache-dir --upgrade pip && \
    /opt/pyenv/bin/pip install --no-cache-dir \
    mlflow==2.22.2 \
    azureml-mlflow==1.60.0.post1

ENV PATH="/opt/pyenv/bin:${PATH}"
# Tells reticulate which Python to use, so the R scripts do not need use_python()
ENV RETICULATE_PYTHON="/opt/pyenv/bin/python"

# R packages: add yours here AND in the check below. They are compiled from source, which takes several minutes.
# repos is needed: the default repository of the base image (p3m.dev) may be blocked in workspaces with a restricted network.
RUN R -q -e "install.packages(c( \
    'argparse', \
    'readr', \
    'dplyr', \
    'ggplot2', \
    'dcurves', \
    'jsonlite', \
    'reticulate' \
), repos='https://cloud.r-project.org', Ncpus=4)"

# install.packages() only prints a warning when a package fails: load them all, so the build stops here instead of the job later
RUN Rscript -e "for (p in c('argparse', 'readr', 'dplyr', 'ggplot2', 'dcurves', 'jsonlite', 'reticulate')) library(p, character.only = TRUE)"
RUN python -c "import mlflow, azureml.mlflow"
