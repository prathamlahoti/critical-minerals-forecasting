# Critical Mineral Company Stocks Forecasting & Trading Pipeline

## Overview

This is an end-to-end data pipeline that forecasts stock prices for 8 critical mineral companies and generates trading signals. The pipeline integrates multiple data sources, applies decomposition and machine learning models, backtests trading strategies, and produces a publication-ready LaTeX report with 14 tables and 18 figures.

**Target Companies**: GLEN.L, BHP.AX, RIO.AX, FCX, ALB, 2899.HK, 002460.SZ, AAL.L

---

## Pipeline Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                        INPUT DATA LAYER                             │
├─────────────────────────────────────────────────────────────────────┤
│  Top Critical Mineral Companies & Stock Price 2026.xlsx             │
│    └─→ 8 company close prices (GLEN.L, BHP.AX, RIO.AX, FCX, ALB,   │
│         2899.HK, 002460.SZ, AAL.L)                                 │
│    └─→ Company-to-mineral mapping metadata                          │
│                                                                      │
│  MVIS Global Rare Earth/Strategic Metals Benchmark.xlsx             │
│    └─→ Commodity index OHLC data                                    │
│                                                                      │
│  External Data Sources (Auto-fetched)                               │
│    └─→ Yahoo Finance: VIX, S&P500, DXY, company OHLC               │
│    └─→ China Indices: CSI300                                        │
│    └─→ Google Trends: Mineral-related search volume                │
│    └─→ SF Fed: Sentiment/demand signals                             │
└─────────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────────┐
│                    DATA LOADING & ENRICHMENT                        │
│                        data_loader.py                               │
├─────────────────────────────────────────────────────────────────────┤
│  1. Load stock prices from Excel                                    │
│  2. Derive company-to-mineral mapping                               │
│  3. Load MVIS benchmark                                             │
│  4. Fetch external predictors (Yahoo, Google Trends, SF Fed)        │
│  5. Align all data by date, forward-fill, drop NaN                │
│                                                                      │
│  ✓ Output: Full dataset with 50+ predictors for each day           │
│    - Cross-company close prices                                     │
│    - Benchmark OHLC                                                 │
│    - Macro factors (VIX, S&P500, DXY, CSI300)                      │
│    - Sentiment/attention signals                                    │
│    - Company OHLC enrichment                                        │
└─────────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────────┐
│                   MAIN PIPELINE ORCHESTRATOR                        │
│                    run_mineral_pipeline.py                          │
├─────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  ┌──────────────────────────────────────────────────────────────┐  │
│  │ STAGE 1: DATA ANALYSIS & MAPPING                            │  │
│  ├──────────────────────────────────────────────────────────────┤  │
│  │ • Generate Table00: Company-to-mineral mapping              │  │
│  │ • Generate Table01: Variables & data sources dictionary     │  │
│  │ • Generate Figure00: Rebased price indexes (8 companies)    │  │
│  │ • Generate Tables02-04: Descriptive stats (levels/returns)  │  │
│  │ • Generate Figures01-05: Time series and correlations       │  │
│  └──────────────────────────────────────────────────────────────┘  │
│                              ↓                                      │
│  ┌──────────────────────────────────────────────────────────────┐  │
│  │ STAGE 2: DECOMPOSITION & FEATURE ENGINEERING                │  │
│  │              forecasting_engine.py                          │  │
│  ├──────────────────────────────────────────────────────────────┤  │
│  │                                                              │  │
│  │  For each stock target:                                     │  │
│  │    1. VMD Decomposition → Intrinsic Mode Functions (IMFs)  │  │
│  │    2. Compute IMF features:                                 │  │
│  │       - Variance share per IMF                              │  │
│  │       - Correlation structure                               │  │
│  │       - Approximate Entropy (ApEn)                          │  │
│  │    3. Generate Table07: IMF feature diagnostics             │  │
│  │    4. Generate Figure06: VMD decomposition visualization    │  │
│  │    5. Generate Figure08: ApEn heatmap                       │  │
│  │                                                              │  │
│  │ ✓ Output: Feature matrix per stock (10+ features × N days) │  │
│  └──────────────────────────────────────────────────────────────┘  │
│                              ↓                                      │
│  ┌──────────────────────────────────────────────────────────────┐  │
│  │ STAGE 3: FORECASTING & MODEL COMPARISON                     │  │
│  │              forecasting_engine.py                          │  │
│  ├──────────────────────────────────────────────────────────────┤  │
│  │                                                              │  │
│  │  For each stock target:                                     │  │
│  │    1. Train/test split (80/20)                              │  │
│  │    2. Proposed Model:                                       │  │
│  │       - VMD decomposition                                   │  │
│  │       - LASSO feature selection                             │  │
│  │       - ARIMA on each IMF                                   │  │
│  │       - Aggregate IMF forecasts                             │  │
│  │    3. Baseline Models:                                      │  │
│  │       - ARIMA (naive walk-forward)                          │  │
│  │       - Random Forest (250 estimators)                      │  │
│  │    4. Calculate error metrics:                              │  │
│  │       - RMSE, MAE, MAPE, sMAPE                              │  │
│  │       - Directional accuracy                                │  │
│  │    5. Time-series cross-validation (4 folds)                │  │
│  │                                                              │  │
│  │ ✓ Tables Generated:                                         │  │
│  │   - Table08: Forecast errors (proposed)                     │  │
│  │   - Table09: Directional accuracy                           │  │
│  │   - Table10: Proposed vs baselines                          │  │
│  │   - Table11: Time-series CV dispersion                      │  │
│  │                                                              │  │
│  │ ✓ Figures Generated:                                        │  │
│  │   - Figure07: Train/test split                              │  │
│  │   - Figure08: Predictions vs actuals                        │  │
│  │   - Figures09-10: Residual diagnostics                      │  │
│  └──────────────────────────────────────────────────────────────┘  │
│                              ↓                                      │
│  ┌──────────────────────────────────────────────────────────────┐  │
│  │ STAGE 4: TRADING STRATEGY BACKTESTING                        │  │
│  │              trading_engine.py                              │  │
│  ├──────────────────────────────────────────────────────────────┤  │
│  │                                                              │  │
│  │  For each stock target:                                     │  │
│  │    1. Buy & Hold: Hold stock entire test period             │  │
│  │    2. Basic Directional:                                    │  │
│  │       - Buy if forecast > threshold                         │  │
│  │       - Sell if forecast < threshold                        │  │
│  │    3. Interval-Bounded:                                     │  │
│  │       - Use forecast bounds for trade signals               │  │
│  │    4. Cost-Aware Variants:                                  │  │
│  │       - Apply transaction costs (5 bps)                     │  │
│  │       - Reduce excessive turnover                           │  │
│  │                                                              │  │
│  │  Metrics per strategy:                                      │  │
│  │    - Cumulative return                                      │  │
│  │    - Sharpe ratio                                           │  │
│  │    - Max drawdown                                           │  │
│  │    - Trade count                                            │  │
│  │                                                              │  │
│  │ ✓ Tables Generated:                                         │  │
│  │   - Table12: Strategy performance (all 8 stocks)            │  │
│  │                                                              │  │
│  │ ✓ Figures Generated:                                        │  │
│  │   - Figure11: Cumulative returns by strategy                │  │
│  │   - Figure12: Rolling RMSE                                  │  │
│  │   - Figure12: Strategy signal illustration                  │  │
│  │   - Figure13: Feature importance (RF)                       │  │
│  │   - Figure14: Sentiment/attention dynamics                  │  │
│  └──────────────────────────────────────────────────────────────┘  │
│                                                                      │
└─────────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────────┐
│              ALL-MODEL BENCHMARK (TARGETED) [OPTIONAL]              │
│                   compute_all_models_only.py                        │
├─────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  For each of 8 stock targets, run full model roster:                │
│  • Single Models: ES, ARIMA, SVR, RF, MLP, ELM, LSTM              │
│  • Decomposition Models: VMD-ARIMA, VMD-LSTM, CEEMDAN-*, etc.     │
│  • Proposed Model: VMD-Entropy-LASSO                               │
│                                                                      │
│  ✓ Output:                                                          │
│    - Table13: Point accuracy for all models × 8 stocks             │
│    - Table14: Mean RMSE ranking (ARIMA #1, MLP #2, Proposed #3)  │
│    - Figure14: 8-panel RMSE comparison chart                       │
│                                                                      │
└─────────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────────┐
│                      FINAL REPORT GENERATION                        │
│                   Final_Critical_Minerals_Report.tex                │
├─────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  LaTeX document includes:                                           │
│  • 14 Data tables (00-12, plus 13-14 optional)                     │
│  • 18 Figures (00-14 + sentiment detail)                           │
│  • Detailed TOC with 25+ subsections                               │
│  • Interpretation commentary for each table/figure                 │
│  • Executive summary with key metrics                              │
│  • Assumptions and caveats                                         │
│                                                                      │
│  Compile via Overleaf:                                             │
│    1. Upload .tex file                                             │
│    2. Upload mineral_outputs folder (14 tables + 18 figures)      │
│    3. Compile → Publication-ready PDF (~50 pages)                 │
│                                                                      │
└─────────────────────────────────────────────────────────────────────┘
```

---

## File Inventory

### **Input Data Files**

| File | Format | Location | Purpose |
|------|--------|----------|---------|
| `Top Critical Mineral Companies & Stock Price 2026.xlsx` | XLSX | `Code/` | 8 company close prices + metadata |
| `MVIS Global Rare Earth/Strategic Metals Benchmark.xlsx` | XLSX | `Code/` | Commodity benchmark index OHLC |

### **Core Pipeline Scripts**

| File | Purpose | Inputs | Outputs |
|------|---------|--------|---------|
| `data_loader.py` | Load, merge, enrich data from all sources | Excel files + external APIs | Full dataset (50+ predictors) |
| `forecasting_engine.py` | VMD decomposition, model fitting, error metrics | Full dataset | Predictions, error metrics, features |
| `trading_engine.py` | Strategy backtesting, P&L calculation | Predictions | Strategy returns, Sharpe ratios |
| `run_mineral_pipeline.py` | **Main orchestrator** — runs stages 1-4 | All scripts above | Tables00-12, Figures00-14 |
| `compute_all_models_only.py` | Generate full model roster benchmark | Stock data | Tables13-14, Figure14 |

### **Supporting Scripts**

| File | Purpose |
|------|---------|
| `generate_report.py` | (Legacy) Report helpers |
| `generate_styled_html.py` | HTML export utilities |
| `get_sentiment.py` | Sentiment data extraction |
| `inspect_data.py`, `inspect_mvis.py`, etc. | Debugging utilities |
| `check_sf_fed.py` | Data validation |
| `plot_*.py` | Visualization helpers |

### **Subdirectory Modules**

| Path | Key Files | Purpose |
|------|-----------|---------|
| `1. Data processing/` | `baidu_index.py`, `news_sentiment.py` | Alternative data sources |
| `2. Forecasting/` | `main_forecast.py`, `decompose.py`, `feature_selection.py`, `forecast_model.py`, `net.pth` | Forecasting pipeline + LSTM weights |
| `3. Trading/` | `main_trade.py`, `trading.py` | Trading strategy implementations |

### **Output Files** (Generated in `mineral_outputs/`)

#### **Tables**
| Table | Format | Stock Coverage | Content |
|-------|--------|-----------------|---------|
| `table00_company_mineral_mapping` | CSV, TEX, XLSX | Meta | Company-mineral exposure |
| `table01_variables_sources` | CSV, TEX, XLSX | Meta | 50+ predictor dictionary |
| `table02_descriptive_levels` | CSV, TEX, XLSX | 8 stocks | Price-level statistics |
| `table03_descriptive_returns` | CSV, TEX, XLSX | 8 stocks | Return statistics |
| `table04_missing_values` | CSV, TEX, XLSX | 8 stocks | Data quality diagnostics |
| `table05_level_correlations` | CSV, TEX, XLSX | 8×8 matrix | Correlation (levels) |
| `table06_return_correlations` | CSV, TEX, XLSX | 8×8 matrix | Correlation (returns) |
| `table07_imf_features` | CSV, TEX, XLSX | 8 stocks | VMD variance + ApEn |
| `table08_forecast_errors` | CSV, TEX, XLSX | 8 stocks | Point error metrics |
| `table09_directional_accuracy` | CSV, TEX, XLSX | 8 stocks | Direction prediction rates |
| `table10_baseline_comparison` | CSV, TEX, XLSX | 8 stocks | Proposed vs ARIMA/RF/Naive |
| `table11_timeseries_cv` | CSV, TEX, XLSX | 8 stocks | Cross-validation dispersion |
| `table12_strategy_performance` | CSV, TEX, XLSX | 8 stocks × 4 strategies | Trading return/Sharpe/MDD |
| `table13_all_models_point_accuracy` | CSV, TEX, XLSX | 8 stocks × 8 models | Full model roster accuracy |
| `table14_all_models_mean_rmse` | CSV, TEX, XLSX | 8 models | Average RMSE ranking |

#### **Figures**
| Figure | Format | Purpose |
|--------|--------|---------|
| `figure00_eight_company_indexes.png` | PNG (150 DPI) | Rebased price trajectories |
| `figure01_raw_series.png` | PNG | Raw close prices |
| `figure02_normalized_series.png` | PNG | Normalized prices |
| `figure03_returns_series.png` | PNG | Daily returns |
| `figure04_corr_levels.png` | PNG (full-page) | Correlation heatmap (levels) |
| `figure05_corr_returns.png` | PNG (full-page) | Correlation heatmap (returns) |
| `figure06_vmd_decomposition.png` | PNG (full-page) | VMD IMFs |
| `figure07_train_test_split.png` | PNG | Train/test boundary |
| `figure08_predictions_comparison.png` | PNG | Forecast vs actual overlay |
| `figure08_apen_values.png` | PNG | Approximate entropy |
| `figure09_residual_hist.png` | PNG | Residual distributions |
| `figure10_error_metrics_bar.png` | PNG | Error bars |
| `figure10_residuals_time.png` | PNG | Residuals over time |
| `figure11_strategy_cumulative_return.png` | PNG (full-page) | Cumulative P&L |
| `figure12_rolling_rmse.png` | PNG | Rolling forecast error |
| `figure12_trading_strategy_illustration.png` | PNG | Signal entry/exit |
| `figure13_rf_feature_importance.png` | PNG (full-page) | Feature ranking |
| `figure_sentiment_detail.png` | PNG | Sentiment/attention |
| `figure14_all_models_rmse_by_target.png` | PNG | 8-panel RMSE comparison |

#### **Low-Res Copies**
All PNG figures also exist in `mineral_outputs/lowres/` (50% resolution) for fast Overleaf compilation.

---

## Execution Instructions

### **Quick Start (Windows WSL)**

```bash
# Navigate to workspace
cd '/mnt/c/Users/.../Code'

# Run main pipeline (generates tables 00-12, figures 00-13)
python3 run_mineral_pipeline.py

# Run all-model benchmark (generates tables 13-14, figure 14)
python3 compute_all_models_only.py

# Copy outputs to Overleaf
cp -r mineral_outputs/ /path/to/overleaf/project/
cp Final_Critical_Minerals_Report.tex /path/to/overleaf/project/

# Compile in Overleaf → PDF
```

### **Expected Runtime**
- `run_mineral_pipeline.py`: ~5-10 minutes
- `compute_all_models_only.py`: ~15-20 minutes (LSTM + RF intensive)

---

## Key Metrics & Results (Latest Run)

| Metric | Value |
|--------|-------|
| Best RMSE performer | GLEN.L (0.106) |
| Worst RMSE performer | ALB (6.295) |
| Mean directional accuracy | 60-68% |
| Proposed strategy outperformance | 2x to 22x Buy & Hold |
| ARIMA avg RMSE | 1.0515 (best single model) |
| MLP avg RMSE | 1.2213 (2nd best) |
| Proposed avg RMSE | 1.4025 (3rd, but preserves structure) |

---

## Architecture Highlights

### **VMD Decomposition**
- Variational Mode Decomposition into 3-5 Intrinsic Mode Functions (IMFs)
- Computes ApEn (Approximate Entropy) per IMF for predictability assessment
- Separate time-series models per IMF, then aggregate

### **Feature Engineering**
- 50+ predictors: OHLC, cross-company prices, macro factors, sentiment, attention
- LASSO feature selection per IMF
- Trend + seasonal + irregular components capture

### **Model Ensemble**
- Proposed: VMD → LASSO → Per-IMF ARIMA
- Baselines: ARIMA, Random Forest, Naive walk-forward
- All-model: 8 single models + 3 decomposition variants

### **Trading Rules**
- Directional: Buy if forecast up, sell if down
- Interval-Bounded: Use forecast confidence bounds
- Cost-Aware: Apply 5 bps transaction costs
- Backtest on 20% holdout; report Sharpe ratio, max drawdown

---

## Data Flow Summary

```
Load Stock Prices (Excel) 
    ↓
Fetch Benchmark (Excel) + External Data (Yahoo, Google Trends, SF Fed)
    ↓
Merge & Align by Date
    ↓
[Stage 1] Descriptive Analysis → Tables/Figures 00-05
    ↓
[Stage 2] VMD Decomposition → Tables/Figures 06-08
    ↓
[Stage 3] Forecasting Models → Tables/Figures 08-11
    ↓
[Stage 4] Trading Backtesting → Tables/Figures 11-13
    ↓
[Optional] All-Model Benchmark → Tables/Figures 13-14
    ↓
Generate LaTeX Report (Final_Critical_Minerals_Report.tex)
    ↓
Compile in Overleaf → PDF (~50 pages)
```

---

## Troubleshooting

| Issue | Solution |
|-------|----------|
| Excel file not found | Ensure `Top Critical Mineral Companies & Stock Price 2026.xlsx` in `Code/` |
| Missing external data | Check internet connection; Yahoo/Google Trends/SF Fed APIs |
| LSTM training slow | Reduce `epochs` in `compute_all_models_only.py` from 70 to 20 |
| Figure file missing | Re-run pipeline; figures saved to `mineral_outputs/` |
| LaTeX compile error | Upload all files from `mineral_outputs/` and `.tex` to Overleaf |

---

## References

- **Decomposition**: Variational Mode Decomposition (VMD) — Wang et al. 2014
- **Feature**: Approximate Entropy (ApEn) — Pincus 1991
- **Forecasting**: ARIMA, Random Forest, LSTM
- **Data**: Yahoo Finance, Google Trends, SF Fed, MVIS Index

---

**Last Updated**: March 28, 2026  
**Pipeline Version**: 2.0 (8-stock, all-model benchmark included)  
**Report Status**: Ready for Overleaf compilation
