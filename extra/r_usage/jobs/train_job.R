#!/usr/bin/env Rscript
# Minimal standalone training job (R version of jobs/train_job.py).
#
# Reads the clinical readmission CSV, trains a logistic regression, logs metrics
# to MLflow, and saves the model and the odds ratios (table + forest plot) to the
# output folder.
#
# It also runs outside Azure ML. From the repository root:
#   Rscript extra/r_usage/jobs/train_job.R \
#     --input_data data/clinical_readmission.csv \
#     --output_model extra/r_usage/outputs

suppressPackageStartupMessages({
  library(argparse)
  library(readr)
  library(ggplot2)
})

parser <- ArgumentParser()
parser$add_argument("--input_data", type = "character", required = TRUE)
parser$add_argument("--output_model", type = "character", required = TRUE)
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

# ---- Load data --------------------------------------------------------------
df <- read_csv(args$input_data, show_col_types = FALSE)
target_col <- "readmitted"
feature_cols <- setdiff(names(df), target_col)
y <- df[[target_col]]

# ---- Train with cross-validation --------------------------------------------
# "readmitted ~ ." means: readmitted explained by all the other columns
model_formula <- readmitted ~ .

# Stratified folds: the fold numbers are shuffled separately within each class
set.seed(42)
n_splits <- 5
fold <- ave(seq_along(y), y, FUN = function(i) sample(rep_len(seq_len(n_splits), length(i))))

cv_scores <- sapply(seq_len(n_splits), function(k) {
  fit <- glm(model_formula, family = binomial(), data = df[fold != k, ])
  roc_auc(y[fold == k], predict(fit, newdata = df[fold == k, ], type = "response"))
})
cv_mean <- mean(cv_scores)
cv_std <- sqrt(mean((cv_scores - cv_mean)^2))   # same definition as numpy.std

# Fit on full training set
model <- glm(model_formula, family = binomial(), data = df)
y_prob <- predict(model, type = "response")
y_pred <- as.integer(y_prob >= 0.5)

accuracy <- mean(y_pred == y)
tp <- sum(y_pred == 1 & y == 1)
f1 <- 2 * tp / (sum(y_pred == 1) + sum(y == 1))
auc <- roc_auc(y, y_prob)

cat(sprintf("CV ROC-AUC: %.4f +/- %.4f\n", cv_mean, cv_std))
print(summary(model))

# ---- Odds ratios ------------------------------------------------------------
# Continuous variables: odds ratio per 1 SD increase, so that they can be compared.
# Yes/no variables (only 0 and 1): odds ratio of "yes" vs "no".
unit <- sapply(df[feature_cols], function(x) if (all(x %in% c(0, 1))) 1 else sd(x))
coefs <- summary(model)$coefficients[feature_cols, ]
estimate <- coefs[, "Estimate"] * unit
std_error <- coefs[, "Std. Error"] * unit

odds_ratios <- data.frame(
  variable   = feature_cols,
  odds_ratio = exp(estimate),
  ci_lower   = exp(estimate - 1.96 * std_error),
  ci_upper   = exp(estimate + 1.96 * std_error),
  p_value    = coefs[, "Pr(>|z|)"]
)

forest_plot <- ggplot(odds_ratios, aes(x = odds_ratio, y = reorder(variable, odds_ratio))) +
  geom_vline(xintercept = 1, linetype = "dashed", color = "grey50") +
  geom_pointrange(aes(xmin = ci_lower, xmax = ci_upper), color = "#0072B2") +
  scale_x_log10() +
  labs(title = "Factors associated with 30-day readmission",
       x = "Odds ratio (95% CI, log scale)",
       y = NULL,
       caption = "Continuous variables: per 1 SD increase. Yes/no variables: yes vs no.") +
  theme_classic(base_size = 11)

# ---- Save to output folder --------------------------------------------------
dir.create(args$output_model, recursive = TRUE, showWarnings = FALSE)
table_path <- file.path(args$output_model, "odds_ratios.csv")
plot_path <- file.path(args$output_model, "odds_ratios.png")

saveRDS(remove_training_data(model), file.path(args$output_model, "model.rds"))
write_csv(odds_ratios, table_path)
ggsave(plot_path, forest_plot, width = 7, height = 5, dpi = 300)
cat("Model, table and plot saved to", args$output_model, "\n")

# ---- MLflow logging ---------------------------------------------------------
# AZUREML_RUN_ID exists only inside an Azure ML job: elsewhere, logging is skipped
if (nzchar(Sys.getenv("AZUREML_RUN_ID"))) {
  mlflow <- reticulate::import("mlflow")
  mlflow$log_metric("cv_roc_auc_mean", cv_mean)
  mlflow$log_metric("cv_roc_auc_std", cv_std)
  mlflow$log_metric("train_accuracy", accuracy)
  mlflow$log_metric("train_f1", f1)
  mlflow$log_metric("train_roc_auc", auc)
  mlflow$log_param("model_type", "LogisticRegression")
  mlflow$log_param("n_features", length(feature_cols))
  mlflow$log_param("n_samples", nrow(df))
  mlflow$log_artifact(table_path)
  mlflow$log_artifact(plot_path)
}
