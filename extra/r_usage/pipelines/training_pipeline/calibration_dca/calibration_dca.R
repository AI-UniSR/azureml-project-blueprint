#!/usr/bin/env Rscript
# Calibration and decision curve analysis (DCA) component.
#
# ROC-AUC says whether the model ranks patients correctly. This step answers two
# further questions on the test set:
#   - calibration: when the model says 20%, are about 20% of the patients readmitted?
#   - DCA: do decisions based on the model help more than treating everyone or no one?
#
# Saves each figure as PNG (300 DPI) and PDF (vector), and the numbers behind it as CSV.

suppressPackageStartupMessages({
  library(argparse)
  library(readr)
  library(dplyr)
  library(ggplot2)
  library(dcurves)
})

parser <- ArgumentParser()
parser$add_argument("--test_data", type = "character", required = TRUE)
parser$add_argument("--trained_model", type = "character", required = TRUE)
parser$add_argument("--figures_output", type = "character", required = TRUE)
parser$add_argument("--n_groups", type = "integer", default = 5L)
parser$add_argument("--relevant_min", type = "double", default = 0.05)
parser$add_argument("--relevant_max", type = "double", default = 0.20)
args <- parser$parse_args()

dir.create(args$figures_output, recursive = TRUE, showWarnings = FALSE)

# ---- Publication style ------------------------------------------------------
theme_pub <- theme_classic(base_size = 11) +
  theme(
    axis.title      = element_text(face = "bold"),
    axis.text       = element_text(color = "black"),
    plot.title      = element_text(face = "bold", size = 13),
    plot.subtitle   = element_text(color = "grey40"),
    legend.position = "bottom",
    legend.title    = element_blank()
  )
col_main <- "#0072B2"
col_reference <- "grey50"
percent <- function(x) paste0(round(100 * x), "%")

save_figure <- function(plot, name) {
  for (extension in c("png", "pdf")) {
    path <- file.path(args$figures_output, paste0(name, ".", extension))
    ggsave(path, plot, width = 7, height = 6, dpi = 300)
  }
}

# ---- Predicted risks on the test set ----------------------------------------
model <- readRDS(file.path(args$trained_model, "model.rds"))
test_df <- read_csv(file.path(args$test_data, "test.csv"), show_col_types = FALSE)

pred <- data.frame(
  observed = test_df$readmitted,
  risk     = as.numeric(predict(model, newdata = test_df, type = "response"))
)
# Keep the risks strictly between 0 and 1, so that their logit is finite
pred$risk <- pmin(pmax(pred$risk, 1e-6), 1 - 1e-6)
pred$logit_risk <- qlogis(pred$risk)

n_events <- sum(pred$observed)
cat(sprintf("Test set: %d patients, %d events\n", nrow(pred), n_events))

# ==== 1. Calibration =========================================================

# ---- Summary measures (ideal values: intercept 0, slope 1, O:E 1) -----------
# Intercept: are the risks too high or too low on average?
# Slope: are the risks too extreme (< 1) or too similar to each other (> 1)?
# O:E: number of observed events / number of expected events
fit_intercept <- glm(observed ~ offset(logit_risk), family = binomial(), data = pred)
fit_slope <- glm(observed ~ logit_risk, family = binomial(), data = pred)

wald_ci <- function(fit, term) {
  row <- summary(fit)$coefficients[term, ]
  row[["Estimate"]] + c(0, -1.96, 1.96) * row[["Std. Error"]]
}
oe_ratio <- n_events / sum(pred$risk)
oe_ci <- oe_ratio * exp(c(0, -1.96, 1.96) / sqrt(n_events))

calibration_metrics <- as.data.frame(rbind(
  wald_ci(fit_intercept, "(Intercept)"),
  wald_ci(fit_slope, "logit_risk"),
  oe_ci
))
names(calibration_metrics) <- c("estimate", "ci_lower", "ci_upper")
calibration_metrics <- cbind(metric = c("intercept", "slope", "oe_ratio"), calibration_metrics)
rownames(calibration_metrics) <- NULL
print(calibration_metrics)

# ---- Observed vs predicted, in groups of increasing risk --------------------
calibration_groups <- pred %>%
  mutate(risk_group = ntile(risk, args$n_groups)) %>%
  group_by(risk_group) %>%
  summarise(
    n              = n(),
    events         = sum(observed),
    mean_predicted = mean(risk),
    observed_rate  = events / n,
    ci_lower       = binom.test(events, n)$conf.int[1],
    ci_upper       = binom.test(events, n)$conf.int[2],
    .groups        = "drop"
  )

# ---- Figure -----------------------------------------------------------------
# The axes stop where the data stop: with a rare outcome, a 0-100% plot is mostly empty
axis_max <- min(1, ceiling(10 * max(calibration_groups$ci_upper, calibration_groups$mean_predicted)) / 10)
metric_labels <- sprintf("%s %.2f [%.2f, %.2f]", c("Intercept", "Slope", "O:E"),
                         calibration_metrics$estimate, calibration_metrics$ci_lower, calibration_metrics$ci_upper)

calibration_plot <- ggplot(calibration_groups, aes(x = mean_predicted, y = observed_rate)) +
  geom_abline(intercept = 0, slope = 1, linetype = "dashed", color = col_reference) +
  # Smooth curve computed on the single patients, not on the groups
  geom_smooth(data = pred, aes(x = risk, y = observed), method = "loess", formula = y ~ x,
              span = 1, se = FALSE, color = col_main, alpha = 0.5) +
  geom_errorbar(aes(ymin = ci_lower, ymax = ci_upper), width = 0, color = col_main) +
  geom_point(shape = 21, size = 3, fill = col_main, color = "black", stroke = 0.3) +
  coord_cartesian(xlim = c(0, axis_max), ylim = c(0, axis_max)) +
  scale_x_continuous(labels = percent) +
  scale_y_continuous(labels = percent) +
  labs(title = "Calibration on the test set",
       subtitle = sprintf("%s\n%d patients, %d events", paste(metric_labels, collapse = "   "), nrow(pred), n_events),
       x = "Predicted risk",
       y = "Observed proportion",
       caption = "Points: groups of patients with similar risk (95% CI). Dashed line: perfect calibration.") +
  theme_pub

save_figure(calibration_plot, "calibration")
write_csv(calibration_metrics, file.path(args$figures_output, "calibration_metrics.csv"))
write_csv(calibration_groups, file.path(args$figures_output, "calibration_groups.csv"))

# ==== 2. Decision curve analysis =============================================

# Threshold probability: the risk above which the clinician would act. The net benefit
# is computed for each threshold, for the model, "treat all" and "treat none".
# The curves go a bit beyond the relevant range, which is highlighted in the figure.
max_threshold <- min(0.99, 2 * args$relevant_max)
dca_result <- dca(
  observed ~ risk,
  data       = pred,
  thresholds = seq(0.01, max_threshold, by = 0.01),
  label      = list(risk = "Model")
)

# The highest possible net benefit is the event rate: it sets the top of the plot
event_rate <- mean(pred$observed)
dca_plot <- plot(dca_result, smooth = TRUE) +
  annotate("rect", xmin = args$relevant_min, xmax = args$relevant_max, ymin = -Inf, ymax = Inf,
           fill = "#87CEEB", alpha = 0.25) +
  coord_cartesian(ylim = c(-0.2 * event_rate, 1.1 * event_rate)) +
  scale_x_continuous(labels = percent) +
  labs(title = "Decision curve analysis on the test set",
       subtitle = sprintf("Highlighted: clinically relevant thresholds, %s to %s",
                          percent(args$relevant_min), percent(args$relevant_max)),
       x = "Threshold probability",
       y = "Net benefit") +
  theme_pub

save_figure(dca_plot, "decision_curve")
write_csv(as.data.frame(dca_result$dca), file.path(args$figures_output, "net_benefit.csv"))
cat("Figures and tables saved to", args$figures_output, "\n")

# ---- MLflow (only inside an Azure ML job) -----------------------------------
if (nzchar(Sys.getenv("AZUREML_RUN_ID"))) {
  mlflow <- reticulate::import("mlflow")
  for (i in seq_len(nrow(calibration_metrics))) {
    mlflow$log_metric(paste0("calibration_", calibration_metrics$metric[i]), calibration_metrics$estimate[i])
  }
  mlflow$log_artifacts(args$figures_output, artifact_path = "figures")
}
