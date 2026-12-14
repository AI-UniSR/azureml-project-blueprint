# PyTorch build for the Tesla T4 on an Azure ML attached VM.
#
# Target hardware (two independent constraints):
#   - Chipset: NVIDIA Tesla T4, Turing architecture, compute capability 7.5 (sm_75), 16 GB, no bf16.
#     The PyTorch build must ship sm_75 kernels.
#   - Driver:  installed on the host VM, not in the image. It must support the image's CUDA version
#     (CUDA 12.8 needs driver >= 570 on Linux). Check it with nvidia-smi on the VM.
#
FROM pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime

LABEL gpu.model="Tesla T4" \
      gpu.architecture="Turing" \
      gpu.compute_capability="7.5" \
      cuda.version="12.8" \
      pytorch.version="2.7.1"

# fuse: needed inside the container for ro_mount inputs on the attached VM's runtime
RUN apt-get update && apt-get install -y --no-install-recommends fuse && rm -rf /var/lib/apt/lists/*

# azureml-core + azureml-dataprep[fuse]: the attached VM's job runtime mounts/downloads data inputs from INSIDE the container with these packages.
# MLflow is pinned to 2.x: azureml-mlflow is fully compatible with it (e.g. MLflow 3.x log_model is not supported by Azure ML).
RUN pip install --no-cache-dir "mlflow==2.22.5" "azureml-mlflow==1.62.0.post7" "azureml-core==1.61.0.post4" "azureml-dataprep[fuse]==5.5.0"
