# R on Azure ML

How to use R in Azure Machine Learning, in two ways:

- **interactively**, on a compute instance, to explore data and develop the analysis;
- **as a job**, on a compute cluster, to run the finished script in a reproducible way.

The example is the same as in the main project, written in R: **same synthetic dataset, same folder structure, same steps, same inputs and metrics**. If you know the Python version, you can compare the two file by file. If you only know R, you can ignore the Python one.

The R pipeline adds one step, **calibration and decision curve analysis (DCA)**. These analyses are common in clinical prediction studies, and R has mature packages for them: they are a typical reason to choose R on this platform.

This page is the summary. **[GUIDE.md](GUIDE.md) explains every step**, and is the place to start if you have never used R on Azure ML.

---

## Interactive or job?

| | Interactive | Job |
|---|---|---|
| **Use it to** | explore data, try models, refine plots | run the final analysis, repeat it, schedule long runs |
| **Runs on** | compute instance (your personal VM) | compute cluster (starts and stops by itself) |
| **You write** | a notebook with the R kernel, or RStudio | an R script + a YAML |
| **R packages come from** | `install.packages()` on the VM | a Docker image (the *environment*) |
| **Read a data asset** | Python SDK through `reticulate` | Azure ML passes the file path to the script |
| **MLflow tracking** | not available | available through `reticulate` |

The usual path is to start interactively, move the stable code to a script, then submit the script as a job.

---

## Files

```
extra/r_usage/
├── README.md
├── GUIDE.md                            # Step-by-step guide: interactive, jobs, pipeline
│
├── interactive/
│   ├── setup.sh                        # Prepares a compute instance (run once)
│   ├── install_packages.R              # R packages for interactive use (called by setup.sh)
│   └── explore_data.ipynb              # R notebook: reads the data asset and explores it
│
├── environments/
│   ├── environment_r.yml               # Azure ML environment (build context: r_env/)
│   └── r_env/Dockerfile                # R 4.4.3 + packages + Python venv with MLflow
│
├── jobs/
│   ├── train_job.R                     # Standalone training script + odds ratios
│   └── train_job.yml                   # Command job YAML
│
└── pipelines/
    └── training_pipeline/
        ├── training_pipeline.yml       # Pipeline YAML (orchestration)
        ├── data_prep/                  # Stratified train/test split
        ├── train/                      # Logistic regression + CV
        ├── evaluate/                   # Test-set evaluation & metrics
        ├── register_model/             # Model registration
        └── calibration_dca/            # Calibration plot and decision curve
                                        # Each folder: one .R script + its component YAML
```

There is no `data/` folder: the data asset is the one defined in [`data/`](../../data/) at the root of the repository.

---

## Prerequisites

- Azure CLI with the `ml` extension, logged in with defaults set (see the main [README](../../README.md), Step 2).
- The example data asset, registered once from the repository root:

  ```bash
  az ml data create --file data/clinical_readmission.yml
  ```

- For interactive use: a compute instance.
- For jobs and pipelines: a compute cluster. Write its name in `jobs/train_job.yml` and `pipelines/training_pipeline/training_pipeline.yml`, in place of `azureml:<YOUR-COMPUTE-CLUSTER>`.

---

## Quick start

All commands run from the repository root.

**Interactive**, from the terminal of the compute instance:

```bash
bash extra/r_usage/interactive/setup.sh   # once per compute instance
```

Then open `interactive/explore_data.ipynb` in Azure ML Studio and select the **R** kernel.

**Job or pipeline**, from any terminal with the Azure CLI:

```bash
# Once, or with a new version when the Dockerfile changes
az ml environment create -f extra/r_usage/environments/environment_r.yml

# Standalone job
az ml job create -f extra/r_usage/jobs/train_job.yml --web

# Pipeline
az ml job create -f extra/r_usage/pipelines/training_pipeline/training_pipeline.yml --web
```

The first job also waits for the Docker image to be built. The next ones reuse it.

---

## References

- [Use R interactively on Azure Machine Learning](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-r-interactive-development?view=azureml-api-2) (Microsoft Learn)
- [Create a compute instance](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-create-compute-instance?view=azureml-api-2), including how to add RStudio (Microsoft Learn)
- [Using R with Azure Machine Learning](https://www.youtube.com/watch?v=ZjsTg2v5aSQ) (video)
- [Rocker](https://rocker-project.org/), the R Docker images used for the job environment
