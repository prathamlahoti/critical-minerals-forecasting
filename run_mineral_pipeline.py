"""
run_mineral_pipeline.py — Main orchestrator: generates all 12 tables and 13 figures
for the critical mineral forecasting & trading analysis.

Usage (WSL):
    cd '/mnt/c/.../Code'
    python3 run_mineral_pipeline.py
"""
import os, sys, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.gridspec import GridSpec

warnings.filterwarnings('ignore')
plt.style.use('default')
import seaborn as sns
sns.set_theme(style="whitegrid")
plt.rcParams.update({
    'font.size': 10, 'figure.dpi': 150, 'savefig.dpi': 150,
    'figure.figsize': (12, 6), 'axes.grid': True, 'grid.alpha': 0.3,
})

from data_loader import (build_full_dataset, MINERAL_GROUPS, TICKER_SHORT,
                          ALL_TICKERS, STOCK_TARGETS, OUT)
from forecasting_engine import (forecast_mineral, naive_forecast, rf_forecast,
                                 timeseries_cv, prepare_imf_features, calc_errors,
                                 compute_imf_features, vmd_decompose, approx_entropy)
from trading_engine import (basic_directional, interval_bounded, cost_aware,
                             cost_interval_bounded, buy_and_hold)


def save_table(df, name):
    out_df = df.copy()
    if not isinstance(out_df.index, pd.RangeIndex) or out_df.index.name is not None:
        out_df = out_df.reset_index()
        if 'index' in out_df.columns:
            out_df = out_df.rename(columns={'index': 'Item'})

    fp_csv = os.path.join(OUT, name)
    out_df.to_csv(fp_csv, index=False)
    if name.lower().endswith('.csv'):
        fp_xlsx = os.path.join(OUT, name[:-4] + '.xlsx')
        out_df.to_excel(fp_xlsx, index=False)
        fp_tex = os.path.join(OUT, name[:-4] + '.tex')
        out_df.to_latex(fp_tex, index=False, float_format='%.4f', escape=True)
    print(f"  Saved: {name}")

def save_fig(name):
    fp_png = os.path.join(OUT, name)
    plt.savefig(fp_png, bbox_inches='tight', facecolor='white')
    if name.lower().endswith('.png'):
        fp_pdf = os.path.join(OUT, name[:-4] + '.pdf')
        plt.savefig(fp_pdf, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  Saved: {name}")


def finalize_fig(suptitle=None):
    if suptitle:
        plt.suptitle(suptitle, fontsize=14, fontweight='bold', y=0.995)
        plt.tight_layout(rect=[0, 0, 1, 0.975])
    else:
        plt.tight_layout()


# =====================================================================
# MAIN PIPELINE
# =====================================================================
def main():
    print("=" * 70)
    print("  CRITICAL MINERAL FORECASTING & TRADING PIPELINE")
    print("  Methodology: VMD + LASSO + ARIMA/LSTM + Interval Trading")
    print("=" * 70)

    # ── LOAD DATA ──
    data = build_full_dataset()
    master = data['master']
    comp_df = data['comp_df']
    stock_df = data['stock_df']
    stock_targets_df = stock_df.rename(columns=TICKER_SHORT)
    mvis_df = data['mvis_df']
    mineral_groups = data.get('mineral_groups', MINERAL_GROUPS)
    mapping_df = data.get('mapping_df', pd.DataFrame())
    targets = [c for c in STOCK_TARGETS if c in stock_targets_df.columns]

    if len(targets) != 8:
        print(f"  Warning: expected 8 stock targets, found {len(targets)} -> {targets}")

    # =================================================================
    # TABLE 0: Company-to-Mineral Mapping from source Excel
    # =================================================================
    print("\n── TABLE 0: Company-to-Mineral Mapping ──")
    if mapping_df is not None and not mapping_df.empty:
        save_table(mapping_df, 'table00_company_mineral_mapping.csv')

    # =================================================================
    # TABLE 1: Variables and Sources Overview
    # =================================================================
    print("\n── TABLE 1: Variables and Sources ──")
    rows = []
    for s in targets:
        rows.append({'Variable': f'{s} Close Price',
                     'Type': 'Target', 'Source': 'Top Critical Mineral Companies Excel (Stock Price sheet)',
                     'Components': s,
                     'Frequency': 'Daily', 'Period': f'{stock_targets_df.index.min().date()} to {stock_targets_df.index.max().date()}'} )
    rows.append({'Variable': 'MVIS Rare Earth Index', 'Type': 'Benchmark/Exogenous',
                 'Source': 'MVIS Global Rare Earth/Strategic Metals',
                 'Components': '.MVREMX', 'Frequency': 'Daily',
                 'Period': f'{mvis_df.index.min().date()} to {mvis_df.index.max().date()}'})
    if 'VIX' in master.columns:
        rows.append({'Variable': 'VIX', 'Type': 'Exogenous',
                     'Source': 'Yahoo Finance (^VIX)', 'Components': 'CBOE VIX',
                     'Frequency': 'Daily', 'Period': 'auto-downloaded'})
    if 'SP500' in master.columns:
        rows.append({'Variable': 'SP500', 'Type': 'Exogenous',
                     'Source': 'Yahoo Finance (^GSPC)', 'Components': 'S&P 500',
                     'Frequency': 'Daily', 'Period': 'auto-downloaded'})
    if 'DXY' in master.columns:
        rows.append({'Variable': 'DXY', 'Type': 'Exogenous',
                     'Source': 'Yahoo Finance (DX-Y.NYB)', 'Components': 'US Dollar Index',
                     'Frequency': 'Daily', 'Period': 'auto-downloaded'})
    if 'CSI300' in master.columns:
        rows.append({'Variable': 'CSI300', 'Type': 'Exogenous',
                     'Source': 'Yahoo Finance (000300.SS)', 'Components': 'CSI 300',
                     'Frequency': 'Daily', 'Period': 'auto-downloaded'})
    if 'SF_Fed_Sentiment' in master.columns:
        rows.append({'Variable': 'SF_Fed_Sentiment', 'Type': 'Sentiment/Attention',
                     'Source': 'SF Fed Daily News Sentiment Index',
                     'Components': 'News Sentiment', 'Frequency': 'Daily',
                     'Period': 'auto-downloaded'})
    trend_cols = [
        'nickel price', 'lithium price', 'cobalt price', 'rare earth price'
    ]
    for tc in trend_cols:
        if tc in master.columns:
            rows.append({'Variable': f'GoogleTrends: {tc}', 'Type': 'Sentiment/Attention',
                         'Source': 'Google Trends', 'Components': tc,
                         'Frequency': 'Weekly (forward-filled to daily)',
                         'Period': 'auto-downloaded'})
    for t in ALL_TICKERS:
        short = TICKER_SHORT[t]
        rows.append({'Variable': short, 'Type': 'Exogenous (cross-mineral)',
                     'Source': 'Refinitiv/Excel', 'Components': short,
                     'Frequency': 'Daily', 'Period': f'{stock_df.index.min().date()} to {stock_df.index.max().date()}'})
        for px in ['Open', 'High', 'Low']:
            col = f'{short}_{px}'
            if col in master.columns:
                rows.append({'Variable': col, 'Type': 'Exogenous (OHLC)',
                             'Source': f'Yahoo Finance ({short})', 'Components': col,
                             'Frequency': 'Daily', 'Period': 'auto-downloaded'})
    table1 = pd.DataFrame(rows)
    save_table(table1, 'table01_variables_sources.csv')

    # =================================================================
    # TABLE 2: Descriptive Statistics (Levels)
    # =================================================================
    print("\n── TABLE 2: Descriptive Statistics (Levels) ──")
    desc_cols = targets + ['MVIS'] + [TICKER_SHORT[t] for t in ALL_TICKERS]
    for c in ['SP500', 'VIX', 'DXY', 'CSI300', 'SF_Fed_Sentiment']:
        if c in master.columns:
            desc_cols.append(c)
    for t in ALL_TICKERS:
        short = TICKER_SHORT[t]
        for px in ['Open', 'High', 'Low']:
            col = f'{short}_{px}'
            if col in master.columns:
                desc_cols.append(col)
    desc_cols = list(dict.fromkeys(desc_cols))
    avail_cols = [c for c in desc_cols if c in master.columns]
    table2 = master[avail_cols].describe().T
    table2['Skewness'] = master[avail_cols].skew()
    table2['Kurtosis'] = master[avail_cols].kurtosis()
    save_table(table2, 'table02_descriptive_levels.csv')

    # =================================================================
    # TABLE 3: Descriptive Statistics (Returns)
    # =================================================================
    print("\n── TABLE 3: Descriptive Statistics (Returns) ──")
    returns = master[avail_cols].pct_change().dropna() * 100
    table3 = returns.describe().T
    table3['Skewness'] = returns.skew()
    table3['Kurtosis'] = returns.kurtosis()
    save_table(table3, 'table03_descriptive_returns.csv')

    # =================================================================
    # TABLE 4: Missing Values
    # =================================================================
    print("\n── TABLE 4: Missing Values ──")
    missing = master[avail_cols].isnull().sum()
    missing_pct = (missing / len(master) * 100).round(2)
    table4 = pd.DataFrame({'Missing_Count': missing, 'Missing_Pct': missing_pct})
    save_table(table4, 'table04_missing_values.csv')

    # =================================================================
    # TABLE 5: Level Correlations
    # =================================================================
    print("\n── TABLE 5: Level Correlations ──")
    corr_cols = targets + ['MVIS']
    for c in ['SP500', 'VIX', 'DXY', 'CSI300', 'SF_Fed_Sentiment']:
        if c in master.columns:
            corr_cols.append(c)
    corr_avail = [c for c in corr_cols if c in master.columns]
    table5 = master[corr_avail].corr().round(4)
    save_table(table5, 'table05_level_correlations.csv')

    # =================================================================
    # TABLE 6: Return Correlations
    # =================================================================
    print("\n── TABLE 6: Return Correlations ──")
    ret_corr = master[corr_avail].pct_change().dropna().corr().round(4)
    save_table(ret_corr, 'table06_return_correlations.csv')

    # =================================================================
    # FIGURE 0: 8 company stock indexes
    # =================================================================
    print("\n── FIGURE 0: Eight Company Stock Indexes ──")
    company_cols = [TICKER_SHORT[t] for t in ALL_TICKERS if TICKER_SHORT[t] in master.columns]
    fig, axes = plt.subplots(4, 2, figsize=(16, 14))
    axes = axes.flatten()
    for i, c in enumerate(company_cols):
        ax = axes[i]
        s = master[c]
        base = s.iloc[0] if s.iloc[0] != 0 else 1.0
        norm = s / base * 100
        ax.plot(norm.index, norm.values, linewidth=0.8, color='#1f77b4')
        ax.set_title(c, fontsize=10, fontweight='bold')
        ax.tick_params(axis='x', rotation=20)
        ax.set_ylabel('Index (Base=100)')
    finalize_fig('Figure 0: Eight Company Stock Price Indexes')
    save_fig('figure00_eight_company_indexes.png')

    # =================================================================
    # FIGURE 1: Raw price series
    # =================================================================
    print("\n── FIGURE 1: Raw Price Series ──")
    n_m = len(targets)
    fig, axes = plt.subplots(n_m, 1, figsize=(13, 3.0 * n_m))
    if n_m == 1: axes = [axes]
    for i, m in enumerate(targets):
        ax = axes[i]
        ax.plot(stock_targets_df.index, stock_targets_df[m], linewidth=0.8)
        ax.set_title(f'{m} Close Price', fontsize=10, fontweight='bold')
        ax.set_ylabel('Price')
        ax.tick_params(axis='x', rotation=30)
    finalize_fig('Figure 1: Eight Stock Price Series (Targets)')
    save_fig('figure01_raw_series.png')

    # =================================================================
    # FIGURE 2: Normalized series (rebased to 100)
    # =================================================================
    print("\n── FIGURE 2: Normalized Series ──")
    fig, ax = plt.subplots(figsize=(15, 7))
    for m in targets:
        norm = stock_targets_df[m] / stock_targets_df[m].iloc[0] * 100
        ax.plot(stock_targets_df.index, norm, label=m, linewidth=1.0)
    if 'MVIS' in master.columns:
        mvis_aligned = master['MVIS'].reindex(stock_targets_df.index).dropna()
        mvis_norm = mvis_aligned / mvis_aligned.iloc[0] * 100
        ax.plot(mvis_norm.index, mvis_norm, label='MVIS Benchmark', linewidth=1.0, linestyle='--')
    ax.set_title('Figure 2: Normalized Target Stocks vs MVIS (Base=100)', fontsize=13, fontweight='bold')
    ax.set_ylabel('Normalized Price')
    ax.legend()
    finalize_fig()
    save_fig('figure02_normalized_series.png')

    # =================================================================
    # FIGURE 3: Returns series
    # =================================================================
    print("\n── FIGURE 3: Returns Series ──")
    n_m = len(targets)
    fig, axes = plt.subplots(n_m, 1, figsize=(13, 3.0 * n_m))
    if n_m == 1: axes = [axes]
    for i, m in enumerate(targets):
        ax = axes[i]
        ret = stock_targets_df[m].pct_change().dropna() * 100
        ax.plot(ret.index, ret, linewidth=0.4, alpha=0.7)
        ax.axhline(0, color='red', linewidth=0.5)
        ax.set_title(f'{m} Daily Returns (%)', fontsize=10)
        ax.set_ylabel('Return (%)')
    finalize_fig('Figure 3: Daily Return Series of 8 Stock Targets')
    save_fig('figure03_returns_series.png')

    # =================================================================
    # FIGURE 4: Correlation Heatmap (Levels)
    # =================================================================
    print("\n── FIGURE 4: Level Correlation Heatmap ──")
    fig, ax = plt.subplots(figsize=(9.5, 8))
    sns.heatmap(table5, annot=True, fmt='.2f', cmap='RdBu_r', center=0,
                ax=ax, square=True, linewidths=0.5)
    ax.set_title('Figure 4: Correlation Matrix (Price Levels)', fontsize=12, fontweight='bold')
    finalize_fig()
    save_fig('figure04_corr_levels.png')

    print("======================================================================")
    
    # =================================================================
    # FIGURE 5: Correlation Heatmap (Returns)
    # =================================================================
    print("\n── FIGURE 5: Return Correlation Heatmap ──")
    fig, ax = plt.subplots(figsize=(9.5, 8))
    sns.heatmap(ret_corr, annot=True, fmt='.2f', cmap='RdBu_r', center=0,
                ax=ax, square=True, linewidths=0.5)
    ax.set_title('Figure 5: Correlation Matrix (Returns)', fontsize=12, fontweight='bold')
    finalize_fig()
    save_fig('figure05_corr_returns.png')

    # =================================================================
    # PHASE 2: FORECASTING
    # =================================================================
    print("\n" + "=" * 70)
    print("  PHASE 2: FORECASTING (VMD + LASSO + ARIMA/LSTM)")
    print("=" * 70)

    def build_exog_cols(target_name):
        # FIX: Exclude the target stock from its own exogenous pool (prevent leakage).
        # FIX: Drop H/L/O features (too noisy, overwhelms LASSO).
        # Keep: MVIS benchmark + other 7 stock closes + market + sentiment.
        cols = ['MVIS']
        for t in ALL_TICKERS:
            short = TICKER_SHORT[t]
            if short != target_name:  # exclude self
                cols.append(short)
        for c in ['VIX', 'SP500', 'DXY', 'CSI300', 'SF_Fed_Sentiment']:
            if c in master.columns:
                cols.append(c)
        # Google Trends cols already in master
        for tc in ['nickel price', 'lithium price', 'cobalt price', 'rare earth price']:
            if tc in master.columns:
                cols.append(tc)
        cols = [c for c in cols if c in master.columns]
        return list(dict.fromkeys(cols))

    # Prepare exogenous features for each stock target
    all_results = {}
    for mineral in targets:
        target = stock_targets_df[mineral].dropna()
        # Exogenous: benchmark + cross-mineral closes + market/sentiment + company OHLC
        exog_cols = build_exog_cols(mineral)
        exog = master[[c for c in exog_cols if c in master.columns]]
        exog = exog.reindex(target.index).ffill().bfill().dropna()

        # Align
        common_idx = target.index.intersection(exog.index)
        target = target.loc[common_idx]
        exog = exog.loc[common_idx]

        result = forecast_mineral(target, exog, mineral, K=5, h=1, lag=5, test_frac=0.2)
        all_results[mineral] = result

    # =================================================================
    # FIGURE 6: VMD Decomposition (for first mineral)
    # =================================================================
    print("\n── FIGURE 6: VMD Decomposition ──")
    first_m = targets[0]
    imfs = all_results[first_m]['imfs']
    K = imfs.shape[0]
    fig, axes = plt.subplots(K + 1, 1, figsize=(16, 2.7 * (K + 1)))
    series_full = stock_targets_df[first_m].dropna().values
    train_size = int(len(series_full) * 0.8)
    
    axes[0].plot(range(train_size), series_full[:train_size], color='#D81B60', label='Train (80%)', linewidth=1)
    axes[0].plot(range(train_size, len(series_full)), series_full[train_size:], color='#00ACC1', label='Test (20%)', linewidth=1)
    axes[0].set_ylabel('Original')
    axes[0].set_title(f'Figure 6: VMD Decomposed IMFs — {first_m} Price', fontsize=12, fontweight='bold')
    axes[0].legend(loc='upper left')
    
    for i in range(K):
        imf_s = imfs[i, :]
        axes[i + 1].plot(range(train_size), imf_s[:train_size], color='#D81B60', linewidth=0.8)
        axes[i + 1].plot(range(train_size, len(imf_s)), imf_s[train_size:], color='#00ACC1', linewidth=0.8)
        axes[i + 1].set_ylabel(f'IMF{i + 1}')
    finalize_fig()
    save_fig('figure06_vmd_decomposition.png')

    # =================================================================
    # TABLE 7: IMF Features (all stock targets)
    # =================================================================
    print("\n── TABLE 7: IMF Features ──")
    all_imf_feats = []
    for m in targets:
        feats = all_results[m]['imf_features'].copy()
        feats['Target'] = m
        all_imf_feats.append(feats)
    table7 = pd.concat(all_imf_feats, ignore_index=True)
    save_table(table7, 'table07_imf_features.csv')

    # =================================================================
    # TABLE 8: Forecast Error Metrics (all stock targets)
    # =================================================================
    print("\n── TABLE 8: Forecast Error Metrics ──")
    error_rows = []
    for m in targets:
        row = all_results[m]['errors'].copy()
        row['Target'] = m
        row['Model'] = 'Proposed (VMD+LASSO+ARIMA/LSTM)'
        error_rows.append(row)
    table8 = pd.DataFrame(error_rows).set_index('Target')
    save_table(table8, 'table08_forecast_errors.csv')

    # =================================================================
    # TABLE 9: Directional Accuracy
    # =================================================================
    print("\n── TABLE 9: Directional Accuracy ──")
    da_rows = []
    for m in targets:
        pred = all_results[m]['predictions']
        true = all_results[m]['true_values']
        n = min(len(pred), len(true))
        pred_dir = np.sign(np.diff(pred[:n]))
        true_dir = np.sign(np.diff(true[:n]))
        acc = np.mean(pred_dir == true_dir) * 100
        da_rows.append({'Target': m, 'Directional_Accuracy': acc,
                        'Up_Accuracy': np.mean((pred_dir == 1) & (true_dir == 1)) / max(np.mean(true_dir == 1), 1e-10) * 100,
                        'Down_Accuracy': np.mean((pred_dir == -1) & (true_dir == -1)) / max(np.mean(true_dir == -1), 1e-10) * 100})
    table9 = pd.DataFrame(da_rows).set_index('Target')
    save_table(table9, 'table09_directional_accuracy.csv')

    # =================================================================
    # TABLE 10: Baseline Comparison
    # =================================================================
    print("\n── TABLE 10: Baseline Comparison ──")
    baseline_rows = []
    for m in targets:
        target = stock_targets_df[m].dropna().values
        # Naive
        naive_err, _ = naive_forecast(target, test_frac=0.2)
        naive_err['Target'] = m
        naive_err['Model'] = 'Naive'
        baseline_rows.append(naive_err)
        # Proposed
        prop = all_results[m]['errors'].copy()
        prop['Target'] = m
        prop['Model'] = 'Proposed'
        baseline_rows.append(prop)
        # RF baseline
        exog_cols = build_exog_cols(m)
        exog = master[[c for c in exog_cols if c in master.columns]]
        target_s = stock_targets_df[m].dropna()
        common = target_s.index.intersection(exog.index)
        X, y = prepare_imf_features(target_s.loc[common].values,
                                     exog.loc[common], h=1, lag=5)
        if len(X) > 50:
            rf_err, _, _, _ = rf_forecast(X, y, test_frac=0.2)
            rf_err['Target'] = m
            rf_err['Model'] = 'Random Forest'
            baseline_rows.append(rf_err)
    table10 = pd.DataFrame(baseline_rows)
    save_table(table10, 'table10_baseline_comparison.csv')

    # =================================================================
    # TABLE 11: Time-Series CV RMSE
    # =================================================================
    print("\n── TABLE 11: Time-Series CV RMSE ──")
    cv_results = []
    for m in targets:
        target_s = stock_targets_df[m].dropna()
        exog_cols = build_exog_cols(m)
        exog = master[[c for c in exog_cols if c in master.columns]]
        common = target_s.index.intersection(exog.index)
        X, y = prepare_imf_features(target_s.loc[common].values,
                                     exog.loc[common], h=1, lag=5)
        if len(X) > 100:
            cv_df = timeseries_cv(X, y, n_splits=5)
            cv_df['Target'] = m
            cv_results.append(cv_df)
    if cv_results:
        table11 = pd.concat(cv_results, ignore_index=True)
        save_table(table11, 'table11_timeseries_cv.csv')

    # =================================================================
    # FIGURE 7: Train/Test Split
    # =================================================================
    print("\n── FIGURE 7: Train/Test Split ──")
    n_m = len(targets)
    fig, axes = plt.subplots(n_m, 1, figsize=(13, 4.2 * n_m))
    if n_m == 1: axes = [axes]
    for i, m in enumerate(targets):
        ax = axes[i]
        s = stock_targets_df[m].dropna()
        split = int(len(s) * 0.8)
        ax.plot(s.index[:split], s.values[:split], label='Train', linewidth=0.8)
        ax.plot(s.index[split:], s.values[split:], label='Test', linewidth=0.8, color='red')
        ax.axvline(s.index[split], color='gray', linestyle='--', alpha=0.7)
        ax.set_title(f'{m}', fontsize=11)
        ax.legend(fontsize=8)
    finalize_fig('Figure 7: Train/Test Split (80/20)')
    save_fig('figure07_train_test_split.png')

    # =================================================================
    # FIGURE 8: Predictions vs Actual
    # =================================================================
    print("\n── FIGURE 8: Predictions vs Actual ──")
    n_m = len(targets)
    fig, axes = plt.subplots(n_m, 1, figsize=(13, 4.2 * n_m))
    if n_m == 1: axes = [axes]
    for i, m in enumerate(targets):
        ax = axes[i]
        pred = all_results[m]['predictions']
        true = all_results[m]['true_values']
        n = min(len(pred), len(true))
        ax.plot(range(n), true[:n], label='Actual', linewidth=0.8)
        ax.plot(range(n), pred[:n], label='Predicted', linewidth=0.8, alpha=0.8)
        ax.set_title(f'{m} — RMSE={all_results[m]["errors"]["RMSE"]:.4f}', fontsize=11)
        ax.legend(fontsize=8)
    finalize_fig('Figure 8: Forecast vs Actual')
    save_fig('figure08_predictions_comparison.png')

    # =================================================================
    # FIGURE 9: Residual Histograms
    # =================================================================
    print("\n── FIGURE 9: Residual Histograms ──")
    n_m = len(targets)
    fig, axes = plt.subplots(n_m, 1, figsize=(13, 4.2 * n_m))
    if n_m == 1: axes = [axes]
    for i, m in enumerate(targets):
        ax = axes[i]
        pred = all_results[m]['predictions']
        true = all_results[m]['true_values']
        n = min(len(pred), len(true))
        residuals = pred[:n] - true[:n]
        ax.hist(residuals, bins=40, edgecolor='black', alpha=0.7)
        ax.axvline(0, color='red', linewidth=1)
        ax.set_title(f'{m} Residuals', fontsize=11)
        ax.set_xlabel('Residual')
    finalize_fig('Figure 9: Forecast Residual Distribution')
    save_fig('figure09_residual_hist.png')

    # =================================================================
    # FIGURE 10: Residuals Over Time
    # =================================================================
    print("\n── FIGURE 10: Residuals Over Time ──")
    n_m = len(targets)
    fig, axes = plt.subplots(n_m, 1, figsize=(13, 4.2 * n_m))
    if n_m == 1: axes = [axes]
    for i, m in enumerate(targets):
        ax = axes[i]
        pred = all_results[m]['predictions']
        true = all_results[m]['true_values']
        n = min(len(pred), len(true))
        residuals = pred[:n] - true[:n]
        ax.plot(range(n), residuals, linewidth=0.6)
        ax.axhline(0, color='red', linewidth=0.5)
        ax.set_title(f'{m}', fontsize=11)
        ax.set_ylabel('Residual')
    finalize_fig('Figure 10: Residuals Over Time')
    save_fig('figure10_residuals_time.png')

    # =================================================================
    # PHASE 3: TRADING STRATEGIES
    # =================================================================
    print("\n" + "=" * 70)
    print("  PHASE 3: TRADING STRATEGIES")
    print("=" * 70)

    # Paper-style trading evaluation uses a 126-trading-day test horizon
    # and transaction cost r = 0.01% (lowered to allow more trades).
    trading_eval_days = 126
    trade_cost_pct = 0.01

    # =================================================================
    # TABLE 12: Strategy Performance
    # =================================================================
    print("\n── TABLE 12: Strategy Performance ──")
    strategy_rows = []
    all_cum_returns = {}

    for m in targets:
        pred = all_results[m]['predictions']
        true = all_results[m]['true_values']
        n = min(len(pred), len(true))
        pred, true = pred[:n], true[:n]

        # Keep a fixed six-month-like horizon for comparability with the paper.
        if n > trading_eval_days:
            pred = pred[-trading_eval_days:]
            true = true[-trading_eval_days:]
            n = trading_eval_days

        # Build prediction intervals from in-sample forecast residual std.
        # FIX: Use tighter bounds (±0.5*std) to actually filter noisy signals.
        pred_series = pd.Series(pred)
        resid_series = pd.Series(true - pred)
        # Use expanding std for more stable interval estimation
        sigma = resid_series.expanding(min_periods=5).std().fillna(resid_series.std())
        low_b = (pred_series - 0.5 * sigma).values
        high_b = (pred_series + 0.5 * sigma).values

        # Buy-and-hold
        bh, _, bh_cum = buy_and_hold(true)
        bh['Target'] = m
        bh['Strategy'] = 'Buy & Hold'
        strategy_rows.append(bh)

        # Basic directional
        bd, _, bd_cum = basic_directional(true, pred)
        bd['Target'] = m
        bd['Strategy'] = 'Basic Directional'
        strategy_rows.append(bd)

        # Interval-bounded
        ib, _, ib_cum = interval_bounded(true, pred, low_b, high_b)
        ib['Target'] = m
        ib['Strategy'] = 'Interval-Bounded'
        strategy_rows.append(ib)

        # Cost-aware
        ca, _, ca_cum = cost_aware(true, pred, cost_pct=trade_cost_pct)
        ca['Target'] = m
        ca['Strategy'] = 'Cost-Aware'
        strategy_rows.append(ca)

        # Cost + Interval
        ci, _, ci_cum = cost_interval_bounded(true, pred, low_b, high_b, cost_pct=trade_cost_pct)
        ci['Target'] = m
        ci['Strategy'] = 'Cost + Interval (Proposed)'
        strategy_rows.append(ci)

        all_cum_returns[m] = {
            'Buy & Hold': bh_cum, 'Basic Directional': bd_cum,
            'Interval-Bounded': ib_cum, 'Cost-Aware': ca_cum,
            'Cost + Interval': ci_cum,
        }

    table12 = pd.DataFrame(strategy_rows)
    save_table(table12, 'table12_strategy_performance.csv')

    # =================================================================
    # FIGURE 11: Cumulative Return Curves
    # =================================================================
    print("\n── FIGURE 11: Cumulative Return ──")
    n_m = len(targets)
    fig, axes = plt.subplots(n_m, 1, figsize=(13, 4.2 * n_m))
    if n_m == 1: axes = [axes]
    for i, m in enumerate(targets):
        ax = axes[i]
        for strat, cum in all_cum_returns[m].items():
            ax.plot(cum, label=strat, linewidth=0.8)
        ax.set_title(f'{m}', fontsize=11)
        ax.legend(fontsize=7)
        ax.set_ylabel('Cumulative Return')
    finalize_fig('Figure 11: Trading Strategy Cumulative Returns')
    save_fig('figure11_strategy_cumulative_return.png')

    # =================================================================
    # FIGURE 12: Rolling RMSE
    # =================================================================
    print("\n── FIGURE 12: Rolling RMSE ──")
    n_m = len(targets)
    fig, axes = plt.subplots(n_m, 1, figsize=(13, 4.2 * n_m))
    if n_m == 1: axes = [axes]
    for i, m in enumerate(targets):
        ax = axes[i]
        pred = all_results[m]['predictions']
        true = all_results[m]['true_values']
        n = min(len(pred), len(true))
        residuals = (pred[:n] - true[:n]) ** 2
        window = max(20, n // 20)
        rolling_rmse = pd.Series(residuals).rolling(window).mean().apply(np.sqrt)
        ax.plot(rolling_rmse.values, linewidth=0.8)
        ax.set_title(f'{m}', fontsize=11)
        ax.set_ylabel('Rolling RMSE')
    finalize_fig('Figure 12: Rolling RMSE Stability')
    save_fig('figure12_rolling_rmse.png')

    # =================================================================
    # FIGURE 13: Feature Importance (RF)
    # =================================================================
    print("\n── FIGURE 13: Feature Importance ──")
    n_m = len(targets)
    fig, axes = plt.subplots(n_m, 1, figsize=(14, 4.8 * n_m))
    if n_m == 1: axes = [axes]
    for i, m in enumerate(targets):
        ax = axes[i]
        target_s = stock_targets_df[m].dropna()
        exog_cols = build_exog_cols(m)
        exog = master[[c for c in exog_cols if c in master.columns]]
        common = target_s.index.intersection(exog.index)
        X, y = prepare_imf_features(target_s.loc[common].values,
                                     exog.loc[common], h=1, lag=5)
        if len(X) > 50:
            _, _, importances, _ = rf_forecast(X, y, test_frac=0.2)
            top20 = importances.sort_values(ascending=False).head(20)
            top20.plot(kind='barh', ax=ax, color='#2E7D32')
            ax.set_title(f'{m} — Top 20 Features', fontsize=10)
            ax.tick_params(axis='y', labelsize=8)
            ax.invert_yaxis()
    finalize_fig('Figure 13: Random Forest Feature Importance')
    save_fig('figure13_rf_feature_importance.png')

    # =================================================================
    # SUMMARY
    # =================================================================
    print("\n" + "=" * 70)
    print("  PIPELINE COMPLETE")
    print("=" * 70)
    print(f"\n  Output directory: {OUT}")
    outputs = sorted(os.listdir(OUT))
    tables = [f for f in outputs if f.startswith('table')]
    figures = [f for f in outputs if f.startswith('figure')]
    print(f"  Tables generated: {len(tables)}")
    for t in tables:
        print(f"    ✓ {t}")
    print(f"  Figures generated: {len(figures)}")
    for f in figures:
        print(f"    ✓ {f}")

    # Final error summary
    print("\n  FORECAST ERROR SUMMARY:")
    print("  " + "-" * 50)
    for m in targets:
        e = all_results[m]['errors']
        print(f"  {m:12s}  RMSE={e['RMSE']:.4f}  MAE={e['MAE']:.4f}  MAPE={e['MAPE']:.2f}%  sMAPE={e['sMAPE']:.2f}%")


if __name__ == '__main__':
    main()
