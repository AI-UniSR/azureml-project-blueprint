#!/bin/bash
# Prepare a compute instance for interactive R. Run it once per compute instance, from its terminal:
#   bash extra/r_usage/interactive/setup.sh
# Running it again is safe: only what is missing is installed.

set -e
cd "$(dirname "$0")"

# 1. azureml-fsspec lets pandas open azureml:// paths (data assets).
#    It goes in the conda environment that already contains the Azure ML SDK v2.
eval "$(conda shell.bash hook)"
conda activate azureml_py310_sdkv2
pip install azureml-fsspec
conda deactivate

# 2. Folder for the R packages. R reads ~/.Renviron every time it starts, so notebooks, terminal and scripts
#    all look for packages here first.
R_PACKAGES_LINE="R_LIBS_USER=/home/azureuser/r-packages"
mkdir -p /home/azureuser/r-packages
grep -qxF "$R_PACKAGES_LINE" ~/.Renviron 2>/dev/null || printf '\n%s\n' "$R_PACKAGES_LINE" >> ~/.Renviron

# 3. R packages. libwebp-dev is a system library needed to compile one of them (ragg, see install_packages.R)
if ! dpkg -s libwebp-dev > /dev/null 2>&1; then
  sudo apt-get update -qq
  sudo apt-get install -y --no-install-recommends libwebp-dev
fi
Rscript install_packages.R
