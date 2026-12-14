# CP6 section 2: fairness of the optimizer's decision rule across groups of borrowers
#
# The rule: the CP5 optimizer (central settings, cp5_helpers.R) fed with calibrated full-set XGBoost probabilities.
# The same 300 simulated banks as CP5 (cp5_pools.csv: 100 per test year FY2017-19, 500 loans each), budget = half.
# For each group (business age, business type, loan size, franchise, industry sector, state) we compare:
#   - funding rate: share of the group's offered loans the optimizer funds, vs. random order
#   - ratio to the best-funded group (the "four-fifths rule": below 0.8 is a warning sign)
#   - the Week 11 fairness criteria (demographic parity, equal opportunity, equalized odds, predictive parity)
#   - a counterfactual test: the same banks with every loan at its year's average interest rate
#   - model calibration in the group: mean predicted vs. actual default rate (all FY2017-19 loans)
# The data hold no race, sex or age of owner, so only these business groups can be checked; state and
# industry can act as proxies for protected groups.
# Paths are relative to the repository folder: run with that folder as the working directory

library(arrow)
source("fairness/cp5_helpers.R")  # optimizer and money functions from the team CP5 code

out_dir <- "fairness"
central <- list(budget_share = 0.5, loss_cap = 0.004, sector_cap = 0.15, state_cap = 0.25, cost_of_funds = 0.03,
                balance_factor = 0.65, years_paid_if_default = 2.5, stop_paying_lag_months = 6,
                service_fee = 0.00473, p_scale = 1, loss_view = "bank")

# 1. Test-year loans with their probabilities and groups
loans <- read.csv("data/processed/cp5_opt_loans.csv", colClasses = c(naics3 = "character", ProjectState = "character"))
p <- read.csv("models/cp5/cp5_xgboost_full_test_predictions.csv")
loans$p_xgb <- p$p[match(loans$loan_row_id, p$loan_row_id)]
loans <- loans[!is.na(loans$p_xgb), ]  # blank business age has no full-model probability
groups <- as.data.frame(read_parquet("data/processed/model_table_7a_fy2010_2019.parquet",
                                     col_select = c("loan_row_id", "y60", "bizage_group", "BusinessType", "franchise")))
loans <- merge(loans, groups, by = "loan_row_id")
loans$loan_size <- cut(loans$amount, c(0, 150000, 350000, 1000000, Inf), dig.lab = 7,
                       labels = c("up to $150k", "$150k-350k", "$350k-1M", "over $1M"))
loans$franchise <- ifelse(loans$franchise == 1, "franchise", "not franchise")
loans$sector <- substr(loans$naics3, 1, 2)
money <- with_money(loans, central, "p_xgb")

# 2. The same 300 banks as CP5: who is offered and who is funded, by the optimizer and by random order
pools <- read.csv("data/processed/cp5_pools.csv")
banks <- unique(pools[c("ApprovalFY", "pool")])
fund_banks <- function(money) {
  offered <- list()
  for (j in seq_len(nrow(banks))) {
    pool <- bank_pool(money, pools, banks$ApprovalFY[j], banks$pool[j])
    pool <- pool[!is.na(pool$loan_row_id), ]
    budget <- central$budget_share * sum(pool$amount)
    opt <- optimize_pool(pool, budget, central$loss_cap * budget, central)
    set.seed(10622 + banks$pool[j]); random <- fund_in_order(pool, sample(nrow(pool)), budget)  # seed as in CP5
    offered[[j]] <- data.frame(pool, optimizer = seq_len(nrow(pool)) %in% opt,
                               random = seq_len(nrow(pool)) %in% random)
  }
  do.call(rbind, offered)
}
offered <- fund_banks(money)
cat(sprintf("Optimizer funds %.1f%% of offered loans, random order %.1f%%\n",
            100 * mean(offered$optimizer), 100 * mean(offered$random)))

# Counterfactual test: give every loan its approval year's average interest rate, everything else unchanged.
# If a group's funding rate evens out, the gap was caused by the rates its lenders charged, not by its risk.
same_rate <- loans
same_rate$rate <- ave(same_rate$rate, same_rate$ApprovalFY)
offered$same_rate <- fund_banks(with_money(same_rate, central, "p_xgb"))$optimizer

# 3. Fairness criteria by group (Week 11): funding is a benefit to the borrower, so equal opportunity comes first
#   demographic parity  = share of the group's loans funded (optimizer_rate)
#   equal opportunity   = share of the group's good loans (no default) funded (good_loans_rate)
#   equalized odds      = ... and share of its defaulting loans funded (bad_loans_rate)
#   predictive parity   = share of the group's funded loans that repaid (funded_repaid)
by_group <- function(v, min_offered = 1000) {
  g <- offered[[v]]
  good <- offered$y60 == 0
  out <- data.frame(variable = v, group = sort(unique(g)),
                    offered = as.vector(table(g)),
                    optimizer_rate = as.vector(tapply(offered$optimizer, g, mean)),
                    random_rate = as.vector(tapply(offered$random, g, mean)),
                    same_rate_rate = as.vector(tapply(offered$same_rate, g, mean)),
                    good_loans_rate = as.vector(tapply(offered$optimizer[good], g[good], mean)),
                    bad_loans_rate = as.vector(tapply(offered$optimizer[!good], g[!good], mean)),
                    funded_repaid = as.vector(tapply(good[offered$optimizer], g[offered$optimizer], mean)),
                    actual_default = as.vector(tapply(offered$y60, g, mean)))
  pred <- tapply(loans$p_xgb, loans[[v]], mean); act <- tapply(loans$y60, loans[[v]], mean)
  out$model_predicted <- as.vector(pred[as.character(out$group)])
  out$model_actual <- as.vector(act[as.character(out$group)])
  out <- out[out$offered >= min_offered, ]  # small groups are too noisy to judge
  out$ratio_to_best <- out$optimizer_rate / max(out$optimizer_rate)
  out$good_ratio_to_best <- out$good_loans_rate / max(out$good_loans_rate)
  out$same_rate_ratio_to_best <- out$same_rate_rate / max(out$same_rate_rate)
  out
}
fairness <- do.call(rbind, lapply(c("bizage_group", "BusinessType", "loan_size", "franchise", "sector", "ProjectState"),
                                  by_group))
print(fairness, row.names = FALSE, digits = 3)
write.csv(fairness, file.path(out_dir, "cp6_fairness_by_group.csv"), row.names = FALSE)
