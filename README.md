# Loan Desk: Choosing Which SBA Loans to Fund

A decision-support tool for a bank's credit officer. When a bank has more approved SBA 7(a) loan applications than money to lend, Loan Desk recommends which ones to fund, flags the ones a person should review, and records the officer's decisions.

**[Try the live app](https://franciscorezzonico-loan-desk-team-green.share.connect.posit.cloud/)** | [Executive summary](Executive_Summary.pdf) | [Full report](Project_Report.pdf) | [Slides](Slides.pptx)

![Loan Desk: the list of loans to review, with one application open](officer_review.jpg)

*Screenshot taken with the credit-access floor switched off.*

## The question
Which applications should a bank fund to earn the most over five years, and what does that choice cost the SBA and the borrowers who are passed over?

## How it works
1. **Data:** 478,413 public SBA 7(a) loans approved in 2010-2019, plus unemployment and credit-market data from FRED.
2. **Risk model:** XGBoost estimates each loan's chance of default within five years. It was trained on 2010-2015 loans, chosen on 2016, and tested on 2017-2019.
3. **Optimizer:** an integer program (HiGHS) picks the most profitable set of loans within a budget, a loss limit, and industry and state limits.
4. **Fairness:** a credit-access floor keeps every state and loan-size group that has at least 10 applications in the batch funded at no less than 0.8 of the best group's rate.
5. **Human review:** five flags send unclear or risky applications to a person, who makes the final decision.

## Results
Average per bank over five years, across 300 simulated banks choosing among real 2017-2019 loans:

| Way of choosing | Bank's profit | SBA's losses |
|---|---|---|
| Random order (benchmark) | $8.98M | $1.04M |
| Optimizer, no floor | $10.88M (+21%) | $1.43M |
| **Optimizer with the floor (default)** | **$10.87M (+21%)** | **$1.43M** |
| Optimizer counting the SBA's losses too | $7.86M (-12%) | $0.20M |

- Most of the gain comes from loan pricing, not from the risk model.
- The SBA carries much of the extra risk, so whose losses count should be the bank's deliberate choice.
- The floor raises Michigan from 0.45 to 0.75 of the best state's funding rate, for about 0.1% of profit. It can't reach states with only a few applications in a batch.

| Default model (2017-2019 test loans) | PR-AUC | ROC-AUC | Brier |
|---|---|---|---|
| **XGBoost (chosen)** | **0.102** | **0.736** | **0.0394** |
| Random forest | 0.098 | 0.723 | 0.0398 |
| Logistic regression | 0.076 | 0.691 | 0.0408 |

About 4% of loans default, so a random ranking would score about 0.04 on PR-AUC.

## What's in this repository

| File | What it holds |
|---|---|
| `Executive_Summary.pdf`, `Project_Report.pdf`, `Slides.pptx` | The project write-up |
| `Prototype_Notes.pdf`, `Fairness_Audit.docx` | Notes on the prototype and the fairness audit |
| `cp5_models.R` | The random forest and XGBoost default models |
| `cp6_fairness.R` | The fairness audit of who gets funded |
| `cp7_dashboard.html` | An earlier dashboard prototype: download it and open it in a browser, no R needed |
| `loan-desk-sba_part1_code_and_app.zip` | All code and results, plus the final team app (R Shiny) |
| `loan-desk-sba_part2_model_tables.zip`, `loan-desk-sba_part3_more_data_and_dashboard.zip`, `loan-desk-sba_part4_clean_loans.zip` | The cleaned public SBA data the scripts read, and the prototype dashboard's data |

## Run it
Download the four zip files and unzip them into the same place, so they form one `loan-desk-sba` folder. Use that folder as the working directory.

**The app:** run `loan_desk_app/install_packages.R` once, then in R:
```r
shiny::runApp("loan_desk_app/officer")   # or "loan_desk_app/backtest"
```

**The models and the fairness audit (R):**
```r
install.packages(c("arrow", "ranger", "xgboost", "pROC", "highs", "shiny", "bslib", "DT", "jsonlite"))
source("models/cp5/cp5_models.R")      # default models
source("fairness/cp6_fairness.R")      # fairness audit (slow: solves hundreds of portfolios)
```

**The Python steps:** `pip install -r requirements.txt`, then for example `python analysis/05_model/baseline_logit.py`.

**Not included:** the scripts that download the FRED and FDIC data, the loss-severity and exploratory scripts, and the scripts that build the 300-bank backtest and the app's data files. Their outputs are in `data/processed/` and `loan_desk_app/data/`. `analysis/README.md` describes the team's full pipeline, including steps that aren't in this repository.

## Data sources
- [SBA 7(a) and 504 FOIA data](https://data.sba.gov/dataset/7a-504-foia), as of June 30, 2026
- [FRED, Federal Reserve Bank of St. Louis](https://fred.stlouisfed.org)

The data is public. Borrower names and street addresses were removed.

## Limits
- The data holds approved loans only, with no credit scores or financial statements.
- Outcomes run through 2020-2021, when relief programs delayed some defaults.
- The model learned from 2010-2015 loans and would need yearly recalibration.
- This is a student project, not a tool for real lending decisions.

## Team
Capstone project for KSB-622, American University, Fall 2026, by Team Green: Francisco Rezzonico, Kevin Anneti, Fidan Valizada and Michael Wanjohi.

**My part (Michael):** the random forest and XGBoost default models, the fairness audit, and the earlier dashboard prototype.
