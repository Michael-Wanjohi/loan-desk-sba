# CP5: random forest and XGBoost specifications for SBA 7(a) loan default
#
# Six specifications = 2 methods (random forest, XGBoost) x 3 predictor sets:
#   full      = all predictors known at approval (build_model_table.py list) minus TermInMonths;
#               loans with blank business age excluded (CP4 main run)
#   no_bizage = same, business age dropped, all loans (CP4 sensitivity run)
#   small_set = six loan-level predictors only (blank business age excluded)
# Target: y60 = charged off within 60 months of approval, over all disbursed loans (active loans count as 0).
# TermInMonths is excluded: it is changed after a loan goes bad, so it leaks the outcome.
# Split (CP4): train FY2010-15, validation FY2016 (where the top candidates were chosen), test FY2017-19.
#   Settings were frozen on FY2016; the test years are only scored, once, and never used to fit or tune.
# Calibration: each model is also trained on FY2010-14 and a Platt correction is fitted on FY2015.
# Outputs: cp5_evaluation_table.csv (the CP5 table), validation and test metrics by year and pooled,
#   calibration, sector results, SHAP, and calibrated FY2017-19 probabilities from full-set XGBoost.

library(arrow)
library(ranger)
library(xgboost)
library(pROC)

# Paths are relative to the repository folder: run with that folder as the working directory
parquet_file <- "data/processed/model_table_7a_fy2010_2019.parquet"
out_dir <- "models/cp5"
numeric <- c("log_gross", "guar_share", "RevolverStatus", "CollateralInd", "franchise", "log_jobs", "jobs_zero",
             "us_ur", "us_ur_chg12", "st_ur", "st_ur_chg12", "baa10y", "rate_spread_over_prime")
categorical <- c("FixedorVariableInterestInd", "ProcessingMethod", "BusinessType", "bizage_group", "naics3",
                 "ProjectState")
small_set <- c("log_gross", "baa10y", "guar_share", "ProcessingMethod", "BusinessType", "FixedorVariableInterestInd")
min_level <- 200

# 1. Load FY2010-19
data <- as.data.frame(read_parquet(parquet_file, col_select = c(
  "loan_row_id", "ApprovalFY", "y60", "bizage_blank", all_of(c(numeric, categorical)), starts_with("slice_"))))
data$y60 <- as.numeric(data$y60)
train_years <- data$ApprovalFY <= 2015

# 2. Fill missing numbers with the training median; pool rare categories into "other" (training counts only)
for (v in numeric) data[[v]][is.na(data[[v]])] <- median(data[[v]][train_years], na.rm = TRUE)
for (v in categorical) {
  x <- ifelse(is.na(data[[v]]), "missing", as.character(data[[v]]))
  counts <- table(x[train_years])
  x[!(x %in% names(counts)[counts >= min_level])] <- "other"
  data[[v]] <- factor(x)
}

# 3. Helpers
logit <- function(p) qlogis(pmin(pmax(p, 1e-6), 1 - 1e-6))

fit_model <- function(model, train, new, d, vars, X) {
  y <- d$y60
  if (model == "random_forest") {
    m <- ranger(x = d[train, vars], y = factor(y[train]), probability = TRUE, num.trees = 300,
                min.node.size = 100, respect.unordered.factors = "order", seed = 622)
    return(list(model = m, p = predict(m, d[new, vars])$predictions[, "1"]))
  }
  m <- xgb.train(params = list(objective = "binary:logistic", eta = 0.1, max_depth = 4),
                 data = xgb.DMatrix(X[train, ], label = y[train]), nrounds = 300)
  list(model = m, p = predict(m, X[new, ]))
}

evaluate <- function(y, p) {
  ranked <- y[order(-p)]
  data.frame(loans = length(y), defaults = sum(y), base_rate = mean(y), mean_predicted = mean(p),
             roc_auc = as.numeric(auc(y, p, quiet = TRUE)),
             pr_auc = mean((cumsum(ranked) / seq_along(ranked))[ranked == 1]), brier = mean((p - y)^2))
}

# 4. Fit every specification on FY2010-15, then score FY2016 (validation) and FY2017-19 (test)
runs <- list(full = list(rows = !data$bizage_blank, vars = c(numeric, categorical)),
             no_bizage = list(rows = rep(TRUE, nrow(data)), vars = c(numeric, setdiff(categorical, "bizage_group"))),
             small_set = list(rows = !data$bizage_blank, vars = small_set))
slices <- grep("^slice_", names(data), value = TRUE)
metrics <- list(); test_metrics <- list(); calibration <- list(); by_slice <- list()

for (run in names(runs)) {
  d <- data[runs[[run]]$rows, ]
  vars <- runs[[run]]$vars
  X <- model.matrix(~ ., d[, vars])
  year <- d$ApprovalFY
  scored <- year >= 2016
  y_scored <- d$y60[scored]
  year_scored <- year[scored]

  for (model in c("random_forest", "xgboost")) {
    # Calibration correction fitted on FY2015, from a model trained on FY2010-14
    step1 <- fit_model(model, year <= 2014, year == 2015, d, vars, X)
    calibrator <- glm(y ~ logit(p), family = binomial, data = data.frame(y = d$y60[year == 2015], p = step1$p))

    # Final model on FY2010-15, scored on FY2016-19 and corrected
    final <- fit_model(model, year <= 2015, scored, d, vars, X)
    p_all <- unname(predict(calibrator, newdata = data.frame(p = final$p), type = "response"))
    key <- paste(run, model)

    # Validation (FY2016): where the top candidates were chosen
    is_2016 <- year_scored == 2016
    p <- p_all[is_2016]
    y_2016 <- y_scored[is_2016]
    metrics[[key]] <- cbind(run = run, model = model, evaluate(y_2016, p))
    group <- cut(rank(p, ties.method = "first"), 10, labels = FALSE)
    calibration[[key]] <- data.frame(run = run, model = model, decile = 1:10,
                                     raw = as.vector(tapply(final$p[is_2016], group, mean)),
                                     calibrated = as.vector(tapply(p, group, mean)),
                                     actual = as.vector(tapply(y_2016, group, mean)))
    for (s in slices) {
      in_slice <- d[[s]][year == 2016]
      if (sum(y_2016[in_slice]) >= 30) {  # too few defaults to score otherwise
        by_slice[[paste(key, s)]] <- cbind(run = run, model = model, slice = sub("^slice_", "", s),
                                           evaluate(y_2016[in_slice], p[in_slice]))
      }
    }

    # Test (FY2017-19): each year and pooled, scored once with nothing changed
    for (test_year in c("2017", "2018", "2019", "2017-19")) {
      in_test <- if (test_year == "2017-19") year_scored >= 2017 else year_scored == as.numeric(test_year)
      test_metrics[[paste(key, test_year)]] <- cbind(run = run, model = model, test_year = test_year,
                                                     evaluate(y_scored[in_test], p_all[in_test]))
    }
    pooled <- test_metrics[[paste(key, "2017-19")]]
    cat(sprintf("%-9s %-13s FY2016 ROC-AUC %.3f PR-AUC %.3f | FY2017-19 ROC-AUC %.3f PR-AUC %.3f (%s loans)\n",
                run, model, metrics[[key]]$roc_auc, metrics[[key]]$pr_auc, pooled$roc_auc, pooled$pr_auc,
                format(pooled$loans, big.mark = ",")))

    # Full-set XGBoost: SHAP on FY2016 and the test-year probabilities for the optimizer
    if (run == "full" && model == "xgboost") {
      X_2016 <- X[year == 2016, ]
      contrib <- predict(final$model, X_2016, predcontrib = TRUE)[, colnames(X)]
      variable <- c("(Intercept)", vars)[attr(X, "assign") + 1]  # one-hot columns back to their variable
      shap <- t(rowsum(t(contrib), variable))[, vars]
      shap_overall <- data.frame(variable = vars, mean_abs_shap = colMeans(abs(shap)))
      shap_overall <- shap_overall[order(-shap_overall$mean_abs_shap), ]
      shap_by_slice <- do.call(rbind, lapply(slices, function(s) {
        in_slice <- d[[s]][year == 2016]
        data.frame(slice = sub("^slice_", "", s), variable = vars, mean_abs_shap = colMeans(abs(shap[in_slice, ])))
      }))
      in_test <- year_scored >= 2017
      optimizer_input <- data.frame(loan_row_id = d$loan_row_id[scored][in_test],
                                    ApprovalFY = year_scored[in_test], p = p_all[in_test])
    }
  }
}
metrics <- do.call(rbind, metrics)
test_metrics <- do.call(rbind, test_metrics)

# 5. CP5 evaluation table: one row per specification, FY2016 (validation) and pooled FY2017-19 (test)
method_name <- c(random_forest = "Random forest (ranger)", xgboost = "XGBoost (gradient boosting)")
variables <- c(full = "All approval-time predictors except TermInMonths: loan terms, rate spread over prime, industry, state, business type and age, jobs, collateral, franchise, unemployment, credit spread",
               no_bizage = "Same as full set without business age (all loans kept)",
               small_set = "Six loan-level predictors: loan size, guaranteed share, credit spread, SBA program, business type, fixed/variable rate")
notes <- c(
  "full random_forest" = "Over-predicts on average even after calibration; slower to train; impurity importance only",
  "full xgboost" = "Best on every FY2016 metric; well calibrated from middle to high risk; SHAP drivers available; optimizer input",
  "no_bizage random_forest" = "Same pattern as the full random forest",
  "no_bizage xgboost" = "Almost identical to full XGBoost; safer if business age is dropped (possible fill-in after outcome)",
  "small_set random_forest" = "Shows what industry, state and economy add; weak ranking",
  "small_set xgboost" = "Shows what industry, state and economy add; weak ranking")
top <- c("full xgboost", "no_bizage xgboost")
pooled <- test_metrics[test_metrics$test_year == "2017-19", ]

cp5_table <- data.frame(
  specification = paste(method_name[metrics$model], "-", metrics$run),
  key_variables = variables[metrics$run],
  metrics_used = "PR-AUC (primary: ranks rare defaults, base rate about 4%); ROC-AUC; Brier (probability accuracy for the optimizer)",
  valid_2016_pr_auc = round(metrics$pr_auc, 3), valid_2016_roc_auc = round(metrics$roc_auc, 3),
  valid_2016_brier = round(metrics$brier, 4),
  test_2017_19_pr_auc = round(pooled$pr_auc, 3), test_2017_19_roc_auc = round(pooled$roc_auc, 3),
  test_2017_19_brier = round(pooled$brier, 4), test_2017_19_base_rate = round(pooled$base_rate, 4),
  test_2017_19_mean_predicted = round(pooled$mean_predicted, 4), test_2017_19_loans = pooled$loans,
  top_candidate = ifelse(paste(metrics$run, metrics$model) %in% top, "yes", "no"),
  notes = notes[paste(metrics$run, metrics$model)], row.names = NULL)
print(cp5_table[, c("specification", "valid_2016_pr_auc", "valid_2016_roc_auc", "test_2017_19_pr_auc",
                    "test_2017_19_roc_auc", "test_2017_19_brier", "top_candidate")], row.names = FALSE)
print(test_metrics[, c("run", "model", "test_year", "loans", "base_rate", "mean_predicted", "pr_auc", "roc_auc",
                       "brier")], row.names = FALSE, digits = 4)

# 6. Save
write.csv(cp5_table, file.path(out_dir, "cp5_evaluation_table.csv"), row.names = FALSE)
write.csv(metrics, file.path(out_dir, "cp5_metrics.csv"), row.names = FALSE)
write.csv(test_metrics, file.path(out_dir, "cp5_test_metrics.csv"), row.names = FALSE)
write.csv(do.call(rbind, calibration), file.path(out_dir, "cp5_calibration.csv"), row.names = FALSE)
write.csv(do.call(rbind, by_slice), file.path(out_dir, "cp5_slices.csv"), row.names = FALSE)
write.csv(shap_overall, file.path(out_dir, "cp5_shap_overall.csv"), row.names = FALSE)
write.csv(shap_by_slice, file.path(out_dir, "cp5_shap_by_slice.csv"), row.names = FALSE)
write.csv(optimizer_input, file.path(out_dir, "cp5_xgboost_full_test_predictions.csv"), row.names = FALSE)
