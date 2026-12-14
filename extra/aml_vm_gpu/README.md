# Azure ML on an attached GPU VM (Tesla T4)

Examples of common Azure ML operations when the compute is an **attached VM with a Tesla T4 GPU** (Kubernetes or Azure ML compute clusters behave differently).

The use case is fine-tuning a ResNet-50 on [Imagenette](https://github.com/fastai/imagenette) (~1.5 GB of JPEGs, 10 classes), registered as a Data Asset in Azure ML. Only training is covered, not inference. The same training runs with three different data sources, so you can compare what each one costs.

---

## Files

```
extra/aml_vm_gpu/
├── environments/
│   ├── environment_t4.yml              # Azure ML environment (build context: env_sample/)
│   └── env_sample/Dockerfile           # PyTorch 2.7.1 + CUDA 12.8 + MLflow 2.x + azureml-dataprep
├── src/
│   └── train.py                        # ResNet-50 fine-tuning, MLflow metrics, model registration
└── training/
    ├── train_job_t4_ro_mount.yml       # data asset streamed from blob (ro_mount)
    ├── train_job_t4_download.yml       # data asset downloaded into the container (download)
    └── download_to_mount/
        ├── prepare_data_job_t4.yml     # copies the data asset once to the VM's disk
        ├── prepare/prepare_data.sh     # the copy script run by the job above
        └── train_job_t4_disk_path.yml  # reads the copy from the VM's disk
```

- **Environment**: the T4 is Turing (sm_75) and has no bf16, so `train.py` uses fp16 mixed precision. The PyTorch build must ship sm_75 kernels, and the **host** NVIDIA driver must support the image's CUDA version (CUDA 12.8 needs driver >= 570). `fuse` and `azureml-dataprep[fuse]` are needed because, on an attached VM, the job runtime mounts and downloads data inputs from *inside* the container.
- **train.py** logs standard metrics and also registers the best checkpoint itself with MLflow (`--register_model_name`), since output registration does not work on the attached VM's runtime.

---

## Prerequisites

- A VM with a Tesla T4 and the NVIDIA driver installed, [attached to the workspace](https://learn.microsoft.com/azure/machine-learning/how-to-attach-compute-targets) as a compute.
- Azure CLI with the `ml` extension, logged in with defaults set (see the main [README](../../README.md), Step 2).
- Imagenette registered as a data asset, e.g. after downloading and extracting `imagenette2.tgz`:

  ```bash
  az ml data create --name imagenette --version 1 --type uri_folder --path ./imagenette2
  ```

Then replace the placeholders in the job YAMLs:

| Placeholder | Where | Value |
|---|---|---|
| `azureml:<YOUR-ATTACHED-VM-COMPUTE>` | all job YAMLs | name of the attached VM compute |
| `azureml://datastores/<DATASTORE>/paths/<PATH-TO-DATASET-FOLDER>/` | `prepare_data_job_t4.yml`, `train_job_t4_ro_mount.yml`, `train_job_t4_download.yml` | output of `az ml data show -n imagenette -v 1 --query path -o tsv` |

The attached VM's runtime cannot resolve `azureml:imagenette:1` or `azureml:imagenette@latest` as a job input ("invalid uri format"), which is why the datastore URI is used.

---

## How to run

From the repository root:

```bash
# Once, or with a new version when the Dockerfile changes
az ml environment create -f extra/aml_vm_gpu/environments/environment_t4.yml

# Data asset streamed or downloaded by Azure ML
az ml job create -f extra/aml_vm_gpu/training/train_job_t4_ro_mount.yml --web
az ml job create -f extra/aml_vm_gpu/training/train_job_t4_download.yml --web

# Data copied once to the VM's disk, then read from there
az ml job create -f extra/aml_vm_gpu/training/download_to_mount/prepare_data_job_t4.yml --web  # once
az ml job create -f extra/aml_vm_gpu/training/download_to_mount/train_job_t4_disk_path.yml --web
```

The first job on the VM also waits for the Docker image to be built locally (see the notes below).

---

## Data input modes

A job YAML can retrieve a Data Asset in two modes:

- **`ro_mount`**: the data asset's storage is mounted read-only inside the container (FUSE). Files are fetched from blob only when read: no upfront download, but every epoch and every job reads over the network again (latency, bandwidth, possible egress costs).
- **`download`**: the whole data asset is copied into the container **before** the training starts. Reads are local, but every job pays the full download first.

On an attached VM, both happen inside the job's container. Once the job ends and the container is removed, the data is gone from the VM, and the next job starts from scratch.

### Copying the data once to the VM's disk (`download_to_mount/`)

To avoid fetching the data on every job, `prepare_data_job_t4.yml` copies the data asset once to a folder on the VM's disk (`dataset_disk_location`), and `train_job_t4_disk_path.yml` reads it from there as a plain path (no data asset input).

- The VM folder is passed into the container with `resources.docker_args: "--volume=<vm-path>:<container-path>"`. Without it the folder would live on the container filesystem and be lost: `prepare_data.sh` detects this and stops.
- Write `docker_args` with `=` and no space. With `-v /mnt/...` the runtime passed the value to docker with a leading space, and docker rejected it.
- `prepare_data.sh` skips the copy if a previous run completed it, and refuses to write into a non-empty folder it did not fill.
- On Azure VMs `/mnt` is usually the **temp disk**: it is erased when the VM is deallocated. Re-run the prepare job then, or point `dataset_disk_location` to a data disk.
- `dataset_disk_location` is written in both YAMLs. Keep the two values equal.

## Notes on attached VMs

- **Runtime**: the job runtime on an attached VM is older than the one on compute clusters/Kubernetes. It needs `azureml-core` and `azureml-dataprep[fuse]` in the image to read data inputs, and it only accepts datastore URIs as data inputs, not `azureml:<name>:<version>`.
- **Job container**: each job runs in a Docker container started by Azure ML with the parameters and environment variables it needs to talk to the workspace (e.g. the MLflow tracking token).
- **Local disk usage**: the VM's `/tmp` holds the code snapshot of each job (one folder per job) and the Docker images built for the jobs.
- **Docker images**: images are cached in the VM's local Docker cache. With `environment: azureml:<name>:<version>` the image is **built again on the VM** the first time, even if Azure ML already built it in the workspace ACR. To only pull it, point the job to the built image directly:

  ```yaml
  environment:
    image: <ACR-NAME>.azurecr.io/azureml/azureml_<HASH>@sha256:<DIGEST>
  ```

  The image address is shown in Azure ML Studio → Environments → `pytorch-t4-image` → Details.
- **GPU sharing**: nothing limits the VRAM used by jobs running at the same time. If parallel jobs need more VRAM than the GPU has, the later ones fail with CUDA out-of-memory.
- **Outputs**: registering a model through a job output does not work on this runtime. Register it from the training script with MLflow instead (as `train.py` does).
