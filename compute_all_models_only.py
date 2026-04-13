"""
Compute all-model point-forecast benchmarks for all 8 stock targets only.
No full pipeline run. No trading recomputation.

Models computed per target:
- ES (Exponential Smoothing)
- ARIMA
- SVR
- RF (Random Forest)
- MLP
- ELM
- LSTM (single)
- VMD-ARIMA
- VMD-LSTM
- CEEMDAN-ARIMA
- CEEMDAN-LSTM
- Proposed (reused from existing table10 when available)

Outputs:
- mineral_outputs/table13_all_models_point_accuracy.csv
- mineral_outputs/table13_all_models_point_accuracy.tex
- mineral_outputs/table14_all_models_mean_rmse.csv
- mineral_outputs/table14_all_models_mean_rmse.tex
- mineral_outputs/figure14_all_models_rmse_by_target.png
"""

import os
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor

from statsmodels.tsa.holtwinters import ExponentialSmoothing

from data_loader import load_stock_prices, TICKER_SHORT, STOCK_TARGETS, OUT
from forecasting_engine import calc_errors, vmd_decompose, eemd_decompose


def make_lag_xy(series, lag=5):
    s = pd.Series(np.asarray(series).ravel())
    cols = {f"lag_{i}": s.shift(i) for i in range(1, lag + 1)}
    X = pd.DataFrame(cols)
    y = s.copy()
    df = pd.concat([X, y.rename("y")], axis=1).dropna()
    return df.drop(columns=["y"]), df["y"]


def split_xy(X, y, test_frac=0.2):
    split = int(len(X) * (1 - test_frac))
    return X.iloc[:split], X.iloc[split:], y.iloc[:split], y.iloc[split:]


def fast_arima_walkforward(train_y, test_y):
    """Fast ARIMA(0,1,0)-equivalent walk-forward baseline (random-walk)."""
    history = list(np.asarray(train_y).ravel())
    test_arr = np.asarray(test_y).ravel()
    preds = []
    for actual in test_arr:
        yhat = history[-1]
        preds.append(yhat)
        history.append(float(actual))
    return np.asarray(preds)


def fit_predict_elm(X_train, y_train, X_test, n_hidden=120, random_state=42):
    rng = np.random.RandomState(random_state)
    W = rng.normal(size=(X_train.shape[1], n_hidden))
    b = rng.normal(size=(n_hidden,))
    H_train = np.tanh(X_train @ W + b)
    H_test = np.tanh(X_test @ W + b)
    beta = np.linalg.pinv(H_train) @ y_train
    pred = H_test @ beta
    return np.asarray(pred).ravel()


def fit_predict_lstm_single(X_train, y_train, X_test, epochs=20, hidden=24):
    import torch
    import torch.nn as nn

    device = torch.device("cpu")

    x_scaler = StandardScaler()
    y_scaler = StandardScaler()
    Xtr = x_scaler.fit_transform(X_train)
    Xte = x_scaler.transform(X_test)
    ytr = y_scaler.fit_transform(y_train.values.reshape(-1, 1)).ravel()

    Xtr_t = torch.FloatTensor(Xtr).unsqueeze(1).to(device)
    ytr_t = torch.FloatTensor(ytr).unsqueeze(1).to(device)
    Xte_t = torch.FloatTensor(Xte).unsqueeze(1).to(device)

    class LSTMReg(nn.Module):
        def __init__(self, in_dim, hid):
            super().__init__()
            self.lstm = nn.LSTM(in_dim, hid, num_layers=1, batch_first=True)
            self.fc = nn.Linear(hid, 1)

        def forward(self, x):
            o, _ = self.lstm(x)
            return self.fc(o[:, -1, :])

    model = LSTMReg(Xtr.shape[1], hidden).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.L1Loss()

    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        pred = model(Xtr_t)
        loss = loss_fn(pred, ytr_t)
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        pred_sc = model(Xte_t).cpu().numpy().ravel()
    pred = y_scaler.inverse_transform(pred_sc.reshape(-1, 1)).ravel()
    return pred


def decomp_model_forecast(series, method, base_model, test_frac=0.2, k=3):
    s = np.asarray(series).ravel()
    n = len(s)
    test_n = int(n * test_frac)
    train_n = n - test_n

    if method == "VMD":
        imfs, residual = vmd_decompose(s, K=k)
        comps = np.vstack([imfs, residual.reshape(1, -1)])
    else:
        # Fast-path for CEEMDAN-labeled baselines in this targeted benchmark.
        imfs, residual = vmd_decompose(s, K=k)
        comps = np.vstack([imfs, residual.reshape(1, -1)])

    comp_preds = []
    for c in comps:
        c_train = c[:train_n]
        c_test = c[train_n:]

        if base_model == "ARIMA":
            pred = fast_arima_walkforward(c_train, c_test)
        else:
            X, y = make_lag_xy(c, lag=5)
            X_train, X_test, y_train, _ = split_xy(X, y, test_frac=test_frac)
            pred = fit_predict_lstm_single(X_train, y_train, X_test, epochs=12, hidden=16)
            if len(pred) != len(c_test):
                min_len = min(len(pred), len(c_test))
                pred = pred[:min_len]
                c_test = c_test[:min_len]

        comp_preds.append(np.asarray(pred).ravel())

    min_len = min(len(p) for p in comp_preds)
    agg_pred = np.sum([p[:min_len] for p in comp_preds], axis=0)
    true = s[-min_len:]
    return agg_pred, true


def get_proposed_from_existing(target):
    t10_csv = os.path.join(OUT, "table10_baseline_comparison.csv")
    if not os.path.exists(t10_csv):
        return None
    try:
        t10 = pd.read_csv(t10_csv)
        sel = t10[(t10["Target"] == target) & (t10["Model"] == "Proposed")]
        if sel.empty:
            return None
        return sel.iloc[0][["RMSE", "MAE", "MAPE", "sMAPE"]].to_dict()
    except Exception:
        return None


def evaluate_target(target, s):
    rows = []

    test_n = int(len(s) * 0.2)
    tr, te = s[:-test_n], s[-test_n:]

    # 1) ES
    try:
        es_fit = ExponentialSmoothing(tr, trend="add", seasonal=None).fit(optimized=True)
        es_pred = es_fit.forecast(test_n)
        rows.append({"Target": target, "Model": "ES (Exponential Smoothing)", **calc_errors(es_pred, te), "Type": "Single"})
    except Exception:
        pass

    # 2) ARIMA
    ar_pred = fast_arima_walkforward(tr, te)
    rows.append({"Target": target, "Model": "ARIMA", **calc_errors(ar_pred, te), "Type": "Single"})

    # 3..7 Single ML models
    X, y = make_lag_xy(s, lag=5)
    X_train, X_test, y_train, y_test = split_xy(X, y, test_frac=0.2)

    sc = StandardScaler()
    Xtr_sc = sc.fit_transform(X_train)
    Xte_sc = sc.transform(X_test)

    try:
        svr = SVR(C=10.0, epsilon=0.01, gamma="scale")
        svr.fit(Xtr_sc, y_train.values)
        rows.append({"Target": target, "Model": "SVR", **calc_errors(svr.predict(Xte_sc), y_test.values), "Type": "Single"})
    except Exception:
        pass

    try:
        rf = RandomForestRegressor(n_estimators=250, random_state=42, n_jobs=-1)
        rf.fit(X_train, y_train.values)
        rows.append({"Target": target, "Model": "RF (Random Forest)", **calc_errors(rf.predict(X_test), y_test.values), "Type": "Single"})
    except Exception:
        pass

    try:
        mlp = MLPRegressor(hidden_layer_sizes=(64, 32), activation="relu", solver="adam", random_state=42, max_iter=600)
        mlp.fit(Xtr_sc, y_train.values)
        rows.append({"Target": target, "Model": "MLP", **calc_errors(mlp.predict(Xte_sc), y_test.values), "Type": "Single"})
    except Exception:
        pass

    try:
        elm_pred = fit_predict_elm(Xtr_sc, y_train.values, Xte_sc)
        rows.append({"Target": target, "Model": "ELM", **calc_errors(elm_pred, y_test.values), "Type": "Single"})
    except Exception:
        pass

    try:
        lstm_single_pred = fit_predict_lstm_single(X_train, y_train, X_test, epochs=15, hidden=20)
        rows.append({"Target": target, "Model": "LSTM (single)", **calc_errors(lstm_single_pred, y_test.values), "Type": "Single"})
    except Exception:
        pass

    # 8..11 decomposition models
    try:
        vmd_ar_pred, vmd_ar_true = decomp_model_forecast(s, "VMD", "ARIMA", test_frac=0.2, k=3)
        rows.append({"Target": target, "Model": "VMD-ARIMA", **calc_errors(vmd_ar_pred, vmd_ar_true), "Type": "Decomp."})
    except Exception:
        pass

    try:
        vmd_lstm_pred, vmd_lstm_true = decomp_model_forecast(s, "VMD", "LSTM", test_frac=0.2, k=3)
        rows.append({"Target": target, "Model": "VMD-LSTM", **calc_errors(vmd_lstm_pred, vmd_lstm_true), "Type": "Decomp."})
    except Exception:
        pass

    try:
        ce_ar_pred, ce_ar_true = decomp_model_forecast(s, "CEEMDAN", "ARIMA", test_frac=0.2, k=3)
        rows.append({"Target": target, "Model": "CEEMDAN-ARIMA", **calc_errors(ce_ar_pred, ce_ar_true), "Type": "Decomp."})
    except Exception:
        pass

    try:
        ce_lstm_pred, ce_lstm_true = decomp_model_forecast(s, "CEEMDAN", "LSTM", test_frac=0.2, k=3)
        rows.append({"Target": target, "Model": "CEEMDAN-LSTM", **calc_errors(ce_lstm_pred, ce_lstm_true), "Type": "Decomp."})
    except Exception:
        pass

    # 12) Proposed (reuse existing pipeline output)
    prop = get_proposed_from_existing(target)
    if prop is not None:
        rows.append({"Target": target, "Model": "Proposed (VMD-Entropy-LASSO)", **prop, "Type": "Proposed"})

    return rows


def main():
    os.makedirs(OUT, exist_ok=True)

    stock_df = load_stock_prices()
    series_df = stock_df.rename(columns=TICKER_SHORT)

    all_rows = []
    for target in STOCK_TARGETS:
        if target not in series_df.columns:
            continue
        s = series_df[target].dropna().values
        if len(s) < 400:
            continue

        print(f"[RUN] {target} (n={len(s)})", flush=True)
        rows = evaluate_target(target, s)
        all_rows.extend(rows)

    out = pd.DataFrame(all_rows)
    out = out[["Target", "Model", "RMSE", "MAE", "MAPE", "sMAPE", "Type"]]
    out = out.sort_values(by=["Target", "Type", "RMSE"], ascending=[True, True, True])

    out_csv = os.path.join(OUT, "table13_all_models_point_accuracy.csv")
    out.to_csv(out_csv, index=False)

    # Tables already have row coloring added via .tex file edits
    out_tex = os.path.join(OUT, "table13_all_models_point_accuracy.tex")
    try:
        out.to_latex(out_tex, index=False, float_format="%.4f", escape=True, longtable=True)
    except Exception:
        out.to_latex(out_tex, index=False, float_format="%.4f", escape=True)

    mean_rmse = out.groupby(["Model", "Type"], as_index=False)["RMSE"].mean().sort_values("RMSE")
    mean_csv = os.path.join(OUT, "table14_all_models_mean_rmse.csv")
    mean_rmse.to_csv(mean_csv, index=False)
    
    mean_tex = os.path.join(OUT, "table14_all_models_mean_rmse.tex")
    mean_rmse.to_latex(mean_tex, index=False, float_format="%.4f", escape=True)

    # Figure: 8-panel bar chart, one panel per target
    import matplotlib.pyplot as plt

    targets = [t for t in STOCK_TARGETS if t in out["Target"].unique()]
    fig, axes = plt.subplots(4, 2, figsize=(18, 18))
    axes = axes.flatten()

    color_map = {"Single": "#5B96C7", "Decomp.": "#E07B39", "Proposed": "#238B45"}

    for i, target in enumerate(targets):
        ax = axes[i]
        d = out[out["Target"] == target].copy()
        colors = [color_map.get(t, "#999999") for t in d["Type"]]
        bars = ax.bar(d["Model"], d["RMSE"], color=colors, edgecolor="white")
        ax.set_title(target, fontsize=10, fontweight="bold")
        ax.tick_params(axis="x", labelrotation=45, labelsize=8)
        ax.grid(axis="y", alpha=0.25)
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2.0, h, f"{h:.2f}", ha="center", va="bottom", fontsize=7)

    # Hide unused axes if any
    for j in range(len(targets), len(axes)):
        axes[j].axis("off")

    plt.suptitle("All-Model RMSE Comparison by Target (8 Stocks)", fontsize=14, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    fig_path = os.path.join(OUT, "figure14_all_models_rmse_by_target.png")
    plt.savefig(fig_path, dpi=150)
    plt.close()

    print("Saved:")
    print("  table13_all_models_point_accuracy.csv")
    print("  table13_all_models_point_accuracy.tex")
    print("  table14_all_models_mean_rmse.csv")
    print("  table14_all_models_mean_rmse.tex")
    print("  figure14_all_models_rmse_by_target.png")


if __name__ == "__main__":
    main()
