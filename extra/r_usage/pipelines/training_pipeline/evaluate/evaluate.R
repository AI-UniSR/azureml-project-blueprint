#!/usr/bin/env Rscript
# Evaluate component (R version of evaluate.py).
#
# Loads the trained model and the test set, computes classification metrics, logs
# them to MLflow, and writes a JSON report to the output folder.

suppressPackageStartupMessages({
  library(argparse)
  library(readr)
  library(jsonlite)
})

parser <- ArgumentParser()
parser$add_argument("--test_data", type = "character", required = TRUE)
parser$add_argument("--trained_model", type = "character", required = TRUE)
parser$add_argument("--evaluation_output", type = "character", required = TRUE)
args <- parser$parse_args()

# ROC-AUC computed from the ranks of the predicted probabilities
roc_auc <- function(y, prob) {
  n_pos <- sum(y == 1)
  n_neg <- sum(y == 0)
  (sum(rank(prob)[y == 1]) - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
}

# ---- Load model & data ------------------------------------------------------
model <- readRDS(file.path(args$trained_model, "model.rds"))
df <- read_csv(file.path(args$test_data, "test.csv"), show_col_types = FALSE)
y_test <- df$readmitted
cat(sprintf("Test set: %d rows\n", nrow(df)))

# ---- Predict ----------------------------------------------------------------
y_prob <- predict(model, newdata = df, type = "response")
y_pred <- as.integer(y_prob >= 0.5)

# ---- Metrics ----------------------------------------------------------------
tp <- sum(y_pred == 1 & y_test == 1)
fp <- sum(y_pred == 1 & y_test == 0)
fn <- sum(y_pred == 0 & y_test == 1)

# max(..., 1) avoids a division by zero: the metric is then 0, as in the Python version
metrics <- list(
  accuracy  = mean(y_pred == y_test),
  f1        = 2 * tp / max(2 * tp + fp + fn, 1),
  precision = tp / max(tp + fp, 1),
  recall    = tp / max(tp + fn, 1),
  roc_auc   = roc_auc(y_test, y_prob)
)

cat("=== Test Set Results ===\n")
cat(toJSON(metrics, auto_unbox = TRUE, pretty = TRUE, digits = NA), "\n")
print(table(predicted = y_pred, observed = y_test))

# ---- Save report ------------------------------------------------------------
dir.create(args$evaluation_output, recursive = TRUE, showWarnings = FALSE)
report_path <- file.path(args$evaluation_output, "evaluation_report.json")
write_json(metrics, report_path, auto_unbox = TRUE, pretty = TRUE, digits = NA)
cat("Report saved to", report_path, "\n")

# ---- MLflow (only inside an Azure ML job) -----------------------------------
if (nzchar(Sys.getenv("AZUREML_RUN_ID"))) {
  mlflow <- reticulate::import("mlflow")
  for (name in names(metrics)) {
    mlflow$log_metric(paste0("test_", name), metrics[[name]])
  }
}
