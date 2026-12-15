#!/usr/bin/env Rscript
# Training component (R version of train.py).
#
# Trains a logistic regression with stratified cross-validation.
# Logs metrics and the model to MLflow, and saves the model to the output folder.

suppressPackageStartupMessages({
  library(argparse)
  library(readr)
  library(jsonlite)
})

parser <- ArgumentParser()
parser$add_argument("--training_data", type = "character", required = TRUE)
parser$add_argument("--trained_model", type = "character", required = TRUE)
parser$add_argument("--cv_n_splits", type = "integer", default = 5L)
args <- parser$parse_args()

# ROC-AUC computed from the ranks of the predicted probabilities
roc_auc <- function(y, prob) {
  n_pos <- sum(y == 1)
  n_neg <- sum(y == 0)
  (sum(rank(prob)[y == 1]) - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
}

# A glm object keeps a copy of the training data (here: patient data). Remove everything
# that contains it before saving: predict() on new data still works, summary() does not.
remove_training_data <- function(model) {
  patient_level <- c("data", "model", "y", "residuals", "fitted.values", "effects",
                     "linear.predictors", "weights", "prior.weights")
  model[patient_level] <- NULL
  model$qr$qr <- NULL
  model
}

# ---- Load training data -----------------------------------------------------
df <- read_csv(file.path(args$training_data, "train.csv"), show_col_types = FALSE)
target_col <- "readmitted"
feature_cols <- setdiff(names(df), target_col)
y <- df[[target_col]]
cat(sprintf("Training data: %d rows, %d features\n", nrow(df), length(feature_cols)))

# ---- Model definition -------------------------------------------------------
# No scaling step, unlike the Python version: glm() has no penalty, so the scale of
# the variables does not change its predictions.
model_formula <- readmitted ~ .

# ---- Cross-validation -------------------------------------------------------
# Stratified folds: the fold numbers are shuffled separately within each class
set.seed(42)
n_splits <- args$cv_n_splits
fold <- ave(seq_along(y), y, FUN = function(i) sample(rep_len(seq_len(n_splits), length(i))))

cv_scores <- sapply(seq_len(n_splits), function(k) {
  fit <- glm(model_formula, family = binomial(), data = df[fold != k, ])
  roc_auc(y[fold == k], predict(fit, newdata = df[fold == k, ], type = "response"))
})
cv_mean <- mean(cv_scores)
cv_std <- sqrt(mean((cv_scores - cv_mean)^2))   # same definition as numpy.std
cat(sprintf("CV ROC-AUC: %.4f +/- %.4f\n", cv_mean, cv_std))

# ---- Fit on full training set -----------------------------------------------
model <- glm(model_formula, family = binomial(), data = df)
print(summary(model))
model <- remove_training_data(model)

# ---- Save to output uri_folder ----------------------------------------------
dir.create(args$trained_model, recursive = TRUE, showWarnings = FALSE)
saveRDS(model, file.path(args$trained_model, "model.rds"))

# Save feature list for downstream components
write_json(feature_cols, file.path(args$trained_model, "feature_columns.json"))

# ---- MLflow (only inside an Azure ML job) -----------------------------------
if (nzchar(Sys.getenv("AZUREML_RUN_ID"))) {
  mlflow <- reticulate::import("mlflow")
  mlflow$log_metric("cv_roc_auc_mean", cv_mean)
  mlflow$log_metric("cv_roc_auc_std", cv_std)
  mlflow$log_param("model_type", "LogisticRegression")
  mlflow$log_param("n_features", length(feature_cols))
  mlflow$log_param("n_samples", nrow(df))

  # Folder in MLflow model format, needed for registration: the model plus an "MLmodel"
  # file that describes it. MLflow for Python has no ready-made format for R models, so
  # we declare our own ("r_glm"): it can be stored and versioned, not deployed as is.
  mlflow_model_dir <- file.path(args$trained_model, "mlflow_model")
  dir.create(mlflow_model_dir, showWarnings = FALSE)
  saveRDS(model, file.path(mlflow_model_dir, "model.rds"))
  mlmodel <- mlflow$models$Model()
  mlmodel$add_flavor("r_glm", data = "model.rds", r_version = as.character(getRversion()))
  mlmodel$save(file.path(mlflow_model_dir, "MLmodel"))
  mlflow$log_artifacts(mlflow_model_dir, artifact_path = "model")
}

cat("Training complete.\n")
