#!/usr/bin/env Rscript
# Data preparation component (R version of data_prep.py).
#
# Reads the raw CSV, performs basic cleaning (no imputation needed for synthetic
# data, but shows the pattern), and creates a stratified train/test split.
# Outputs are written as CSVs inside uri_folder outputs.

suppressPackageStartupMessages({
  library(argparse)
  library(readr)
})

parser <- ArgumentParser()
parser$add_argument("--raw_data", type = "character", required = TRUE)
parser$add_argument("--training_data", type = "character", required = TRUE)
parser$add_argument("--test_data", type = "character", required = TRUE)
parser$add_argument("--test_size", type = "double", default = 0.3)
args <- parser$parse_args()

# ---- Load -------------------------------------------------------------------
df <- read_csv(args$raw_data, show_col_types = FALSE)
cat(sprintf("Loaded dataset: %d rows, %d columns\n", nrow(df), ncol(df)))

target_col <- "readmitted"

# ---- Basic cleaning (pattern) -----------------------------------------------
# Drop rows with any NA (synthetic data has none, but keeps pattern)
before <- nrow(df)
df <- df[complete.cases(df), ]
cat(sprintf("Dropped %d rows with missing values\n", before - nrow(df)))

# ---- Stratified split -------------------------------------------------------
# Sample the test rows separately within each class, so that the readmission rate
# is the same in the two sets
set.seed(42)
rows_by_class <- split(seq_len(nrow(df)), df[[target_col]])
test_idx <- unlist(lapply(rows_by_class, function(rows) {
  sample(rows, size = round(args$test_size * length(rows)))
}))
train_df <- df[-test_idx, ]
test_df <- df[test_idx, ]

cat(sprintf("Train set: %d rows  (readmission rate: %.2f%%)\n",
            nrow(train_df), 100 * mean(train_df[[target_col]])))
cat(sprintf("Test  set: %d rows  (readmission rate: %.2f%%)\n",
            nrow(test_df), 100 * mean(test_df[[target_col]])))

# ---- Save to output folders -------------------------------------------------
dir.create(args$training_data, recursive = TRUE, showWarnings = FALSE)
dir.create(args$test_data, recursive = TRUE, showWarnings = FALSE)

write_csv(train_df, file.path(args$training_data, "train.csv"))
write_csv(test_df, file.path(args$test_data, "test.csv"))
cat("Data preparation complete.\n")
