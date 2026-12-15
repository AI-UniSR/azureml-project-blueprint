# Guide: R on Azure ML, step by step

- [Part A: Interactive R](#part-a-interactive-r) — set up a compute instance and explore data in a notebook or in RStudio
- [Part B: R as a job](#part-b-r-as-a-job) — run a script on a compute cluster
- [Part C: R in a pipeline](#part-c-r-in-a-pipeline) — chain several scripts
- [Part D: Use your own analysis](#part-d-use-your-own-analysis) — what to change, and how to add packages
- [Troubleshooting](#troubleshooting)

All commands run from the repository root. The [prerequisites](README.md#prerequisites) are in the README.

### Four terms used below

| Term | Meaning |
|---|---|
| **Compute instance** | A personal VM in the cloud. You start it, work on it and stop it. |
| **Compute cluster** | A group of VMs that run jobs. They start when a job arrives and stop when it ends. |
| **Data asset** | A name and a version that point to a file or folder in the workspace storage. |
| **Environment** | The Docker image a job runs in: R, its packages and the system libraries. |

---

## Part A: Interactive R

There are two options, and you can use both on the same compute instance.

| | Option 1: notebook with R kernel | Option 2: RStudio |
|---|---|---|
| **Setup** | one script | added when the compute instance is created |
| **Can read data assets** | yes | no, only files in the workspace file share |
| **Choose it if** | you work with registered data (**recommended**) | you prefer the RStudio interface |

### Option 1: Notebook with the R kernel

R is already installed on every compute instance. What is missing is the connection to the workspace data.

#### Step 1 — Prepare the compute instance

Start the compute instance and open its terminal (main [README](../../README.md), Step 1). Then, from the root of this repository:

```bash
bash extra/r_usage/interactive/setup.sh
```

The script does three things:

1. installs `azureml-fsspec` in the Python environment `azureml_py310_sdkv2`, so that `azureml://` paths can be opened;
2. creates the folder `/home/azureuser/r-packages` for your R packages, and registers it in `~/.Renviron`. R reads this file every time it starts, so notebooks and scripts find the packages without any extra code;
3. installs the missing R packages there. It also compiles `ragg` again if the copy on the machine was made for an older R: without this, plots fail and the R kernel restarts at every cell.

At the end you should read `R is ready`. Packages are compiled from source, so the first run can take several minutes. The result belongs to this compute instance: on a new one, run the script again. If a notebook was already open, restart its kernel.

#### Step 2 — Open the notebook

1. In **Azure ML Studio → Notebooks**, open `extra/r_usage/interactive/explore_data.ipynb`.
2. In the toolbar, check that your compute instance is selected and running.
3. Switch the kernel to **R**.
4. Run the cells one at a time.

#### Step 3 — Understand how R reads a data asset

Azure ML has a Python SDK but no R SDK. The notebook bridges the two with `reticulate`, an R package that calls Python from R:

```
data asset name + version  →  azureml:// path  →  pandas  →  R data.frame
      (you write this)         (Python SDK)    (azureml-fsspec)  (reticulate)
```

In R, this becomes:

```r
data_asset <- py$ml_client$data$get(name = "blueprint-example-clinical-readmission", version = "1")
pd <- import("pandas")
df <- pd$read_csv(data_asset$path)
```

`df` is a normal R `data.frame`: from here on, nothing is specific to Azure. This method works for **tabular data** only.

#### Step 4 — Save your results

Write files next to the notebook with the usual functions (`write.csv()`, `ggsave()`). They stay in the workspace file share.

Two things are not possible from an interactive R session: writing outside the workspace file share, and using MLflow. Use a job (Part B) when you need tracked results.

#### Install another package

Add it to the list in `interactive/install_packages.R` and run `setup.sh` again. For a quick test, in the notebook:

```r
install.packages("survival", repos = "https://cloud.r-project.org")
```

It goes to `/home/azureuser/r-packages` as well, the first folder of `.libPaths()`.

### Option 2: RStudio

RStudio runs in its own container on the compute instance. Microsoft documents it as an application added **while creating** the compute instance, so plan it in advance.

1. In **Azure ML Studio → Compute → Compute instances**, click **New**.
2. Choose name and size, then go to **Applications → Add application**.
3. In the **Application** dropdown, select **Custom Application** and fill in:

   | Field | Value |
   |---|---|
   | Application name | `RStudio` |
   | Target port | `8787` |
   | Published port | `8787` |
   | Docker image | `ghcr.io/azure/rocker-rstudio-ml-verse:latest` |
   | Bind mounts → Host path | `/home/azureuser/cloudfiles` |
   | Bind mounts → Container path | `/home/azureuser/cloudfiles` |

4. Click **Create**. When the instance is running, open RStudio from the **Applications** column. If you get a 502 error, wait a few minutes: the container is still starting.

The bind mount makes your workspace files visible in RStudio, under `/home/azureuser/cloudfiles/code/Users/<username>/`. Open the repository there and read the data as a file:

```r
df <- readr::read_csv("data/clinical_readmission.csv")
```

Keep in mind:

- **The container is separate from the VM.** It does not see the packages installed by `setup.sh` or the Python environment of the VM. Use the notebook for data assets.
- **Idle shutdown does not work** while a custom application is running. Set a shutdown schedule, or stop the instance yourself.
- **Workspace with private link:** the published port must be in the range 8704–8993, and the network must allow `ghcr.io` and `pkg-containers.githubusercontent.com`.

> **Stop the compute instance when you finish.** It is billed while it is running, even if you are not using it.

---

## Part B: R as a job

A job runs a script on the cluster with nobody in front of it. It needs three things:

| What | File | Question it answers |
|---|---|---|
| **Script** | `jobs/train_job.R` | What to compute? |
| **Environment** | `environments/` | With which R version and packages? |
| **Job YAML** | `jobs/train_job.yml` | On which data and which compute, and where do the results go? |

The example trains a logistic regression that predicts 30-day readmission, like `jobs/train_job.py` in the main project. It also saves the odds ratios, as a table and as a forest plot.

### Step 1 — Write a script that runs on its own

An interactive session and a job differ in one main way: the script cannot ask you anything, and it does not know in advance where the files are. So every path comes from the command line, here with `argparse`:

```r
parser <- ArgumentParser()
parser$add_argument("--input_data", type = "character", required = TRUE)
parser$add_argument("--output_model", type = "character", required = TRUE)
args <- parser$parse_args()
```

Checklist to turn a notebook into a script:

- [ ] no absolute paths, no `setwd()`, no `View()` or `readline()`;
- [ ] no `install.packages()`: packages belong to the environment;
- [ ] all plots saved to a file with `ggsave()`;
- [ ] all results written inside the output folder. Anything else is lost when the job ends;
- [ ] no patient data inside the saved model (see below).

> **A saved R model can contain your patients.** A `glm` object keeps a full copy of the training data, so whoever receives `model.rds` also receives the dataset. The scripts call `remove_training_data()` before `saveRDS()`: the model can still predict on new data. Other model types (`lm`, `coxph`, random forests, ...) store data in different places: check yours with `str(model)` before sharing or registering it.

### Step 2 — Try the script before submitting it

On the compute instance, after `setup.sh`:

```bash
Rscript extra/r_usage/jobs/train_job.R \
  --input_data data/clinical_readmission.csv \
  --output_model extra/r_usage/outputs
```

This finds most errors in seconds, instead of after the wait for the cluster. You should find `model.rds`, `odds_ratios.csv` and `odds_ratios.png` in `extra/r_usage/outputs/`.

### Step 3 — Register the environment

```bash
az ml environment create -f extra/r_usage/environments/environment_r.yml
```

`environment_r.yml` gives the environment a name and a version, and points to the `Dockerfile`, which contains:

1. **R at a fixed version** (`rocker/r-ver:4.4.3`).
2. **A small Python environment with MLflow.** The analysis does not use Python: `reticulate` needs it to send metrics and models to Azure ML.
3. **The R packages**, followed by a check that loads them all. `install.packages()` only prints a warning when a package fails, so without the check the error would appear later, inside the job.

The packages are the latest on CRAN on the day of the build, compiled from source: the build takes several minutes, but only once. After that the environment version is frozen. To reproduce an analysis, note the **environment version** it used, not only the Dockerfile.

### Step 4 — Submit the job

Set your cluster in `jobs/train_job.yml` (`compute: azureml:<YOUR-COMPUTE-CLUSTER>`), then:

```bash
az ml job create -f extra/r_usage/jobs/train_job.yml --web
```

The core of the YAML is the link between Azure ML and the script:

```yaml
inputs:
  input_data:
    type: uri_file
    path: azureml:blueprint-example-clinical-readmission:1

outputs:
  output_model:
    type: uri_folder

command: >
  Rscript train_job.R --input_data ${{inputs.input_data}} --output_model ${{outputs.output_model}}
```

When the job starts, Azure ML makes the data asset available in the container and replaces `${{inputs.input_data}}` with the path of the file. The script receives a normal path and reads it with `read_csv()`: **no `reticulate` and no `azureml://` paths to read data here**, unlike in the notebook. In the same way, everything written to `${{outputs.output_model}}` is uploaded to the workspace storage.

### Step 5 — Look at the results

```bash
# Follow the logs
az ml job stream --name <job-name>

# Download the output folder
az ml job download --name <job-name> --output-name output_model --download-path ./r_job_results
```

In **Azure ML Studio → Jobs → blueprint_r_standalone_job** you find the metrics (cross-validated ROC-AUC, accuracy, F1), the forest plot and everything the script printed. They arrive there through the last block of the script:

```r
if (nzchar(Sys.getenv("AZUREML_RUN_ID"))) {
  mlflow <- reticulate::import("mlflow")
  mlflow$log_metric("cv_roc_auc_mean", cv_mean)
  mlflow$log_artifact(plot_path)
}
```

`AZUREML_RUN_ID` exists only inside a job. This is why the same script also runs on the compute instance, where it skips this part.

---

## Part C: R in a pipeline

A job runs one script. A pipeline chains several, and when you submit it again Azure ML re-runs only the steps whose code or inputs have changed.

The R pipeline has the same four steps as the Python one, plus a fifth with the clinical figures:

| Step | Component | What it does | Passes on |
|---|---|---|---|
| 1 | `data_prep` | Stratified train/test split (70/30) | `train.csv`, `test.csv` |
| 2 | `train` | Logistic regression with cross-validation | `model.rds` |
| 3 | `evaluate` | Test-set metrics (accuracy, F1, ROC-AUC) | `evaluation_report.json` |
| 4 | `register_model` | Registers the model in the Model Registry | |
| 5 | `calibration_dca` | Calibration plot and decision curve on the test set | figures and tables |

### Step 1 — Submit it

Set your cluster in `pipelines/training_pipeline/training_pipeline.yml` (`default_compute`). The environment is the one registered in Part B.

```bash
az ml job create -f extra/r_usage/pipelines/training_pipeline/training_pipeline.yml --web
```

The graph is visible in **Azure ML Studio → Jobs → blueprint_r_training_pipeline**. At the end, the model is in **Models → blueprint-example-readmission-model-r**.

### Step 2 — Understand the components

Each step is a **component**: a folder with an R script and a YAML. The component YAML is similar to the job YAML, with one difference: it declares which inputs it needs, not their values. There is no `compute`, no `experiment_name` and no data path, because they belong to the pipeline.

```yaml
# train/train.yml: "I need a folder with the training data"
inputs:
  training_data:
    type: uri_folder
```

```yaml
# training_pipeline.yml: "the training data is the output of data_prep_step"
train_step:
  type: command
  component: ./train/train.yml
  inputs:
    training_data: ${{parent.jobs.data_prep_step.outputs.training_data}}
```

From these links Azure ML works out the order of the steps. Each step runs in its own container, so **files are the only way to pass something on**: objects in the R memory of one step do not exist in the next. This is why `train.R` ends with `saveRDS()` and `evaluate.R` starts with `readRDS()`.

### Step 3 — Compare it with the Python version

The component inputs and outputs, the metric names and the JSON report are the same. What changes inside the scripts:

| | Python | R |
|---|---|---|
| Read and write CSV | `pandas` | `readr` |
| Model | `LogisticRegression` (with a penalty) | `glm()` (no penalty) |
| Scaling | `StandardScaler` | not needed: without a penalty it does not change the predictions |
| Split and folds | scikit-learn functions | a few lines of base R |
| Saved model | `model.pkl` | `model.rds` |
| Calibration and DCA | calibration only, as an optional step in R | `calibration_dca`, with `dcurves` |
| MLflow | directly | through `reticulate` |

The metrics of the two versions are **close but not identical**: the model has no penalty in R, and the same seed (42) selects different patients in the two languages.

**F1, precision and recall are 0 in the R version, and this is not an error.** They count a patient as "readmitted" when the predicted risk is at least 50%, but only 10% of the patients are readmitted and almost no predicted risk is that high. With a rare outcome, look at the ROC-AUC and at the two figures described in the next step.

### Step 4 — Read the calibration plot and the decision curve

ROC-AUC tells you whether the model ranks patients correctly. It does not tell you whether the predicted risks are right, or whether using them would help. The `calibration_dca` step covers these two questions.

| Figure | Question | How to read it |
|---|---|---|
| **Calibration** (`calibration.png`) | When the model says 20%, are about 20% of the patients readmitted? | Points near the dashed line are good. Below the line the model overestimates the risk, above it underestimates it. |
| **Decision curve** (`decision_curve.png`) | Do decisions based on the model help more than treating everyone or no one? | The model is useful at the thresholds where its curve is above both *Treat All* and *Treat None*. |

Three numbers summarise the calibration. They are in the figure, in `calibration_metrics.csv` and among the metrics of the step:

| Measure | Ideal | Otherwise |
|---|---|---|
| **Intercept** | 0 | below 0: risks too high on average; above 0: too low |
| **Slope** | 1 | below 1: risks too extreme, typical of overfitting; above 1: too similar to each other |
| **O:E** (observed / expected events) | 1 | below 1: fewer events than predicted; above 1: more |

In the decision curve, the **threshold probability** is the risk above which you would act, e.g. plan a follow-up call. A low threshold means that missing a readmission is much worse than one call too many. The highlighted band is the range that makes sense in practice. It is a clinical choice, set with `relevant_min` and `relevant_max` in `training_pipeline.yml`: decide it before looking at the results.

> **Do not interpret the results of this example.** The data are synthetic, and the test set has only about 15 readmissions: the intervals are wide, and the curves change a lot with a different split. The example shows the method. With real data, as a rule of thumb, aim for at least 100 events in the set used for validation.

**If your outcome is a time to event** (e.g. survival at 6 months), the same functions work with small changes:

```r
library(survival)
# risk_6m: predicted probability of the event within 6 months
dca(Surv(time, event) ~ risk_6m, data = df, time = 6, thresholds = seq(0.01, 0.99, 0.01))
```

For the calibration, the observed proportion in each group comes from the Kaplan-Meier estimate (`survfit()`), because some patients are censored before 6 months.

### Step 5 — Use the registered model

MLflow for Python has no ready-made format for R models, so `train.R` describes the model with a small custom one (`r_glm`). The registry gives you storage, versions and a description, but **not one-click deployment**. To use the model, download it and load it in R:

```bash
az ml model download --name blueprint-example-readmission-model-r --version 1 --download-path ./r_model
```

```r
# model.rds is in the mlflow_model folder of the download
model <- readRDS("<path-to>/model.rds")
predict(model, newdata = new_patients, type = "response")
```

### Mix R and Python

Components exchange files, so a pipeline can use both languages: each component has its own environment. The main project has an example, [`calibration_plot_r/`](../../pipelines/training_pipeline/calibration_plot_r/), the optional Step 5 of [`training_pipeline.yml`](../../pipelines/training_pipeline/training_pipeline.yml). The model there is a scikit-learn one that R cannot read, so a short Python script saves its predictions to a CSV and then calls `Rscript`. To try it, register its environment (`calibration_plot_r/R_env/environment.yml`) and uncomment the step.

---

## Part D: Use your own analysis

### What to change

| To change | Edit |
|---|---|
| The analysis | `jobs/train_job.R`, or the script of one component |
| The data | `path` of the input in `jobs/train_job.yml` or `training_pipeline.yml` |
| The columns | `readmitted` is the target in every script: replace it with yours |
| The DCA thresholds and the calibration groups | `calibration_dca_step` in `training_pipeline.yml` |
| A parameter | `add_argument()` in the script, plus `inputs` and `command` in the YAML |
| The R packages | `environments/r_env/Dockerfile`, as described below |

### Add an R package to the environment

1. In the `Dockerfile`, add the package to **both** lists: `install.packages()` and the check below it.
2. Increase `version` in `environments/environment_r.yml` (e.g. `"2"`).
3. Run `az ml environment create` again.
4. Use the new version, `environment: azureml:blueprint-example-r-env:2`, in the job YAML and in each component YAML.

Some packages also need system libraries, to be added to the `apt-get install` list. The build log names the missing one, e.g. `libgit2-dev`.

---

## Troubleshooting

| Problem | Cause and solution |
|---|---|
| `there is no package called '...'` in a notebook | `setup.sh` was not run on this compute instance, or the kernel was started before: restart it. |
| The R kernel restarts at every cell, or a plot fails with `Graphics API version mismatch` | The `ragg` package was compiled for an older R. Run `setup.sh`, then restart the R kernel. |
| `there is no package called '...'` in a job | The package is not in the environment. Add it to the Dockerfile and use the new environment version in the job YAML. |
| The notebook cannot open an `azureml://` path | `azureml-fsspec` is missing. Run `setup.sh`, then restart the R kernel. |
| `reticulate` uses the wrong Python | `use_condaenv()` must run before any other Python call. Restart the kernel and run the cells from the top. |
| The environment build fails | Read the build log in **Azure ML Studio → Environments → blueprint-example-r-env**. The first error is the useful one. If packages are "not available", check that the workspace network can reach the CRAN address used in the Dockerfile. |
| `no space left on device` while pulling a Docker image | It happens when a job runs on a compute instance whose disk is full. Use a compute cluster, or free space from the terminal of the instance: `docker system df` shows what Docker uses, `docker image prune -a` deletes all the images not in use. |
| The job ends but the output folder is empty | The script wrote somewhere else. Build every path from the output argument, e.g. `file.path(args$output_model, ...)`. |
| The job stays in *Queued* | The cluster is starting a node, or all its nodes are busy. |
