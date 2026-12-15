#!/usr/bin/env Rscript
# Register Model component (R version of register_model.py).
#
# Registers the trained model in the Azure ML Model Registry via MLflow.
# Unlike the other steps, it only works inside an Azure ML job.

suppressPackageStartupMessages({
  library(argparse)
  library(jsonlite)
  library(reticulate)
})

parser <- ArgumentParser()
parser$add_argument("--trained_model", type = "character", required = TRUE)
parser$add_argument("--evaluation_output", type = "character", required = TRUE)
parser$add_argument("--model_name", type = "character", default = "blueprint-example-readmission-model-r")
parser$add_argument("--register_output", type = "character", required = TRUE)
args <- parser$parse_args()

# ---- Read evaluation report (log metrics for context) -----------------------
metrics <- read_json(file.path(args$evaluation_output, "evaluation_report.json"))
cat("Test metrics:", toJSON(metrics, auto_unbox = TRUE, pretty = TRUE, digits = NA), "\n")

# ---- Register model ---------------------------------------------------------
mlflow <- import("mlflow")
model_uri <- paste0("file://", normalizePath(file.path(args$trained_model, "mlflow_model")))
registered <- mlflow$register_model(model_uri = model_uri, name = args$model_name)
model_version <- as.character(registered$version)
cat(sprintf("Model registered: %s v%s\n", registered$name, model_version))

# ---- Save registration info -------------------------------------------------
dir.create(args$register_output, recursive = TRUE, showWarnings = FALSE)
registration_info <- list(
  registered    = TRUE,
  model_name    = registered$name,
  model_version = model_version,
  test_metrics  = metrics
)
write_json(registration_info, file.path(args$register_output, "registration_info.json"),
           auto_unbox = TRUE, pretty = TRUE, digits = NA)

cat("Registration step complete.\n")
