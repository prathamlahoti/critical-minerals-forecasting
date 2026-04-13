"""
forecasting_engine.py — VMD decomposition, LASSO feature selection,
ARIMA+LSTM forecasting following the paper methodology.

KEY FIXES vs previous version:
  1. Walk-forward (recursive) ARIMA instead of single static forecast
  2. LSTM: hidden=64, epochs=150, L1Loss, LR scheduler
  3. Proper scaling: ARIMA on original-scale IMF; LSTM with inverse-transform
"""
import sys
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Lasso
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.model_selection import train_test_split, TimeSeriesSplit
from sklearn.ensemble import RandomForestRegressor
import scipy.signal
from scipy.stats import pearsonr

# ── VMD Decomposition ──
def vmd_decompose(series, K=5, alpha=3000):
    """Variational Mode Decomposition."""
    from vmdpy import VMD
    u, u_hat, omega = VMD(series, alpha=alpha, tau=0, K=K, DC=0, init=1, tol=1e-6)
    residual = series - np.sum(u, axis=0)
    return u, residual

# ── EEMD Decomposition (alternative) ──
def eemd_decompose(series):
    """Ensemble Empirical Mode Decomposition."""
    from PyEMD import EEMD
    eemd = EEMD(trials=100, noise_width=0.1)
    eIMFs = eemd.eemd(series)
    imfs, residue = eemd.get_imfs_and_residue()
    imfs = np.vstack((imfs, residue))
    return imfs

# ── IMF Feature Computation ──
def compute_imf_features(series, imf_matrix):
    """Compute frequency, avg period, variance ratio, correlation for each IMF."""
    n_imf = imf_matrix.shape[0]
    n_sample = imf_matrix.shape[1]
    results = []
    for i in range(n_imf):
        imf = imf_matrix[i, :]
        peaks, _ = scipy.signal.find_peaks(imf)
        n_peaks = max(len(peaks), 1)
        avg_period = n_sample / n_peaks
        freq = 1.0 / avg_period
        var_ratio = np.var(imf, ddof=1) / max(np.var(series, ddof=1), 1e-10)
        corr = pearsonr(series, imf)[0]
        results.append({
            'IMF': f'IMF{i+1}',
            'Frequency': freq,
            'Avg_Period': avg_period,
            'Variance_Ratio': var_ratio,
            'Correlation': corr,
        })
    return pd.DataFrame(results)

# ── Approximate Entropy ──
def approx_entropy(series, m=2, r_factor=0.2):
    """Simple approximate entropy calculation."""
    arr = np.asarray(series).ravel()
    if len(arr) > 1200:
        stride = int(np.ceil(len(arr) / 1200))
        arr = arr[::stride]

    N = len(arr)
    r = r_factor * np.std(series)
    if r == 0:
        return 0.0
    def phi(m_val):
        patterns = np.array([arr[i:i+m_val] for i in range(N - m_val + 1)])
        C = np.zeros(len(patterns))
        for i in range(len(patterns)):
            dists = np.max(np.abs(patterns - patterns[i]), axis=1)
            C[i] = np.sum(dists <= r) / len(patterns)
        return np.mean(np.log(C + 1e-10))
    return abs(phi(m) - phi(m + 1))

# ── LASSO Feature Selection ──
def lasso_feature_selection(X, y, test_size=0.2):
    """LASSO-based feature selection with optimal alpha search."""
    scaler_x = StandardScaler()
    scaler_y = StandardScaler()
    X_sc = scaler_x.fit_transform(X)
    y_sc = scaler_y.fit_transform(y.values.reshape(-1, 1)).ravel()

    X_train, X_test, y_train, y_test = train_test_split(
        X_sc, y_sc, test_size=test_size, shuffle=False)
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=0.2, shuffle=False)

    best_alpha, best_mse = 0.001, float('inf')
    for alpha in np.logspace(-3, -1, 20):
        lasso = Lasso(alpha=alpha, max_iter=2000)
        lasso.fit(X_tr, y_tr)
        mse = mean_squared_error(y_val, lasso.predict(X_val))
        if mse < best_mse:
            best_mse = mse
            best_alpha = alpha

    lasso = Lasso(alpha=best_alpha, max_iter=2000)
    lasso.fit(X_train, y_train)
    coefs = pd.Series(lasso.coef_, index=X.columns)
    selected = list(coefs[coefs != 0].abs().sort_values(ascending=False).index)
    return selected, coefs, best_alpha

# ── Prepare features for an IMF ──
def prepare_imf_features(imf_series, exog_df, h=1, lag=5):
    """Create feature matrix: lagged IMF values + exogenous variables."""
    df = pd.DataFrame({'target': imf_series}, index=exog_df.index[:len(imf_series)])
    # Add lags
    for i in range(h, lag + h):
        df[f'lag_{i}'] = df['target'].shift(i)
    # Add exogenous (shifted by h for look-ahead prevention)
    for col in exog_df.columns:
        aligned = exog_df[col].reindex(df.index)
        df[col] = aligned.shift(h)
    df = df.dropna()
    y = df['target']
    X = df.drop('target', axis=1)
    return X, y

# ── Walk-Forward ARIMA Forecast ──
def arima_forecast_walkforward(train_y, test_y, refit_every=5):
    """Walk-forward (recursive one-step-ahead) ARIMA forecast.
    
    Refits model every `refit_every` steps for speed, while still
    producing dynamic (non-flat) forecasts. Between refits, uses
    the current model to forecast one step ahead.
    """
    import pmdarima as pm
    from statsmodels.tsa.arima.model import ARIMA
    import warnings as _w

    # Find optimal order on training data
    with _w.catch_warnings():
        _w.simplefilter("ignore")
        model_auto = pm.auto_arima(train_y, seasonal=False, with_intercept=True,
                                    suppress_warnings=True, max_p=5, max_q=5)
    order = model_auto.order
    
    # Walk-forward: expand training window, refit periodically
    history = list(train_y)
    predictions = []
    fitted_model = None
    
    for t in range(len(test_y)):
        # Refit every N steps or on first iteration
        if t % refit_every == 0 or fitted_model is None:
            try:
                with _w.catch_warnings():
                    _w.simplefilter("ignore")
                    fitted_model = ARIMA(history, order=order).fit(
                        method_kwargs={'warn_convergence': False}
                    )
            except Exception:
                pass  # keep using previous model
        
        try:
            if fitted_model is not None:
                yhat = fitted_model.forecast(steps=1)[0]
                predictions.append(yhat)
            else:
                predictions.append(history[-1])
        except Exception:
            predictions.append(history[-1])
        
        # Add actual observation to history for next iteration
        history.append(test_y[t])
    
    return np.array(predictions), order

# ── Static ARIMA (kept for backward compat) ──
def arima_forecast(train_y, test_len):
    """Auto-ARIMA forecast (static, may produce flat lines)."""
    import pmdarima as pm
    from statsmodels.tsa.arima.model import ARIMA
    model_auto = pm.auto_arima(train_y, seasonal=False, with_intercept=True,
                                suppress_warnings=True, max_p=5, max_q=5)
    order = model_auto.order
    model = ARIMA(train_y, order=order).fit()
    forecast = model.forecast(steps=test_len)
    return np.array(forecast), order

# ── LSTM Model (improved) ──
def lstm_forecast(X_train, y_train, X_test, y_test, hidden=64, epochs=150):
    """Train LSTM and predict — improved version with L1Loss, scheduler, more capacity."""
    import torch
    import torch.nn as nn
    device = torch.device('cpu')

    class SimpleLSTM(nn.Module):
        def __init__(self, input_size, hidden_size):
            super().__init__()
            self.lstm = nn.LSTM(input_size, hidden_size, num_layers=2,
                                dropout=0.2, batch_first=True)
            self.fc = nn.Sequential(
                nn.Linear(hidden_size, hidden_size // 2),
                nn.ReLU(),
                nn.Linear(hidden_size // 2, 1)
            )
        def forward(self, x):
            out, _ = self.lstm(x)
            return self.fc(out[:, -1, :])

    scaler_x = StandardScaler()
    scaler_y = StandardScaler()
    Xtr = scaler_x.fit_transform(X_train)
    Xte = scaler_x.transform(X_test)
    ytr = scaler_y.fit_transform(y_train.values.reshape(-1, 1))

    Xtr_t = torch.FloatTensor(Xtr).unsqueeze(1).to(device)
    ytr_t = torch.FloatTensor(ytr).to(device)
    Xte_t = torch.FloatTensor(Xte).unsqueeze(1).to(device)

    model = SimpleLSTM(Xtr.shape[1], hidden).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=50, gamma=0.5)
    loss_fn = nn.L1Loss()  # L1 loss like the paper

    model.train()
    for epoch in range(epochs):
        optimizer.zero_grad()
        out = model(Xtr_t)
        loss = loss_fn(out, ytr_t)
        loss.backward()
        optimizer.step()
        scheduler.step()

    model.eval()
    with torch.no_grad():
        pred = model(Xte_t).cpu().numpy()
    pred_inv = scaler_y.inverse_transform(pred).ravel()
    return pred_inv

# ── Error Metrics ──
def calc_errors(pred, true):
    """RMSE, MAE, MAPE, sMAPE."""
    pred, true = np.array(pred).ravel(), np.array(true).ravel()
    rmse = np.sqrt(mean_squared_error(pred, true))
    mae = mean_absolute_error(pred, true)
    mask = true != 0
    mape = 100 * np.mean(np.abs((pred[mask] - true[mask]) / true[mask]))
    denom = (np.abs(pred) + np.abs(true)) / 2
    denom[denom == 0] = 1
    smape = 100 * np.mean(np.abs(pred - true) / denom)
    return {'RMSE': rmse, 'MAE': mae, 'MAPE': mape, 'sMAPE': smape}

# ── Full Forecasting Pipeline for one mineral ──
def forecast_mineral(mineral_series, exog_df, mineral_name, K=5, h=1, lag=5, test_frac=0.2):
    """Full VMD → LASSO → ARIMA/LSTM pipeline for one mineral.
    
    KEY CHANGES:
      - Walk-forward ARIMA (recursive one-step-ahead) instead of static forecast
      - LSTM: hidden=64, epochs=150, L1Loss, LR scheduler  
      - Proper scaling: ARIMA operates on original-scale IMF values
    """
    series = mineral_series.values
    n = len(series)
    print(f"\n{'='*60}", flush=True)
    print(f"  Forecasting: {mineral_name} (n={n})", flush=True)
    print(f"{'='*60}", flush=True)

    # Ensure even length for VMD
    if n % 2 != 0:
        series = series[1:]
        mineral_series = mineral_series.iloc[1:]

    # VMD decompose
    print(f"  VMD decomposition (K={K})...")
    imfs, residual = vmd_decompose(series, K=K)

    # IMF features
    imf_features = compute_imf_features(series, imfs)
    print(f"  IMF features computed", flush=True)

    # Entropy
    entropies = []
    for i in range(K):
        ae = approx_entropy(imfs[i, :])
        entropies.append(ae)
    imf_features['ApEn'] = entropies

    # Classify IMFs using the paper rule:
    # ApEn(IMF) <= ApEn(original series) -> low-complexity -> ARIMA,
    # otherwise -> high-complexity -> LSTM.
    series_apen = approx_entropy(series)
    imf_features['Model'] = ['LSTM' if ae > series_apen else 'ARIMA' for ae in entropies]
    print(f"  Entropy threshold (original series ApEn)={series_apen:.4f}", flush=True)
    print(f"  Model assignment: {dict(zip(imf_features.IMF, imf_features.Model))}", flush=True)

    # Forecast each IMF
    test_n = int(n * test_frac)
    train_n = n - test_n
    predictions_per_imf = []
    selected_features_dict = {}

    for i in range(K):
        imf_name = f'IMF{i+1}'
        imf = imfs[i, :]
        model_type = imf_features.loc[i, 'Model']
        print(f"  {imf_name}: {model_type}...", flush=True)

        # Prepare features
        X, y = prepare_imf_features(imf, exog_df.iloc[:len(imf)], h=h, lag=lag)
        if len(X) < 50:
            print(f"    Skipping (too few samples: {len(X)})")
            predictions_per_imf.append(np.zeros(test_n))
            continue

        # LASSO feature selection
        try:
            selected, coefs, alpha = lasso_feature_selection(X, y)
            if len(selected) == 0:
                selected = list(X.columns[:5])  # fallback
            selected_features_dict[imf_name] = selected
        except Exception as e:
            print(f"    LASSO failed: {e}, using all features")
            selected = list(X.columns)

        X_sel = X[selected]
        split_idx = len(X_sel) - test_n
        if split_idx < 10:
            split_idx = int(len(X_sel) * 0.8)

        X_train, X_test = X_sel.iloc[:split_idx], X_sel.iloc[split_idx:]
        y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

        if model_type == 'ARIMA':
            try:
                # Walk-forward ARIMA on original-scale IMF values
                pred, order = arima_forecast_walkforward(y_train.values, y_test.values)
                pred = pred[:len(y_test)]
                if len(pred) < len(y_test):
                    pred = np.concatenate([pred, np.full(len(y_test)-len(pred), pred[-1])])
                print(f"    ARIMA order={order} (walk-forward)")
            except Exception as e:
                print(f"    ARIMA failed: {e}, using naive")
                pred = np.full(len(y_test), y_train.values[-1])
        else:  # LSTM
            try:
                pred = lstm_forecast(X_train, y_train, X_test, y_test,
                                     hidden=64, epochs=150)
                if len(pred) < len(y_test):
                    pred = np.concatenate([pred, np.full(len(y_test)-len(pred), pred[-1])])
            except Exception as e:
                print(f"    LSTM failed: {e}, using naive")
                pred = np.full(len(y_test), y_train.values[-1])

        predictions_per_imf.append(pred[:len(y_test)])

    # Aggregate: sum all IMF predictions
    min_len = min(len(p) for p in predictions_per_imf)
    pred_aggregate = sum(p[:min_len] for p in predictions_per_imf)
    true_y = series[-min_len:]

    errors = calc_errors(pred_aggregate, true_y)
    print(f"\n  Results for {mineral_name}:")
    for k, v in errors.items():
        print(f"    {k}: {v:.4f}")

    return {
        'imfs': imfs,
        'imf_features': imf_features,
        'predictions': pred_aggregate,
        'true_values': true_y,
        'errors': errors,
        'predictions_per_imf': predictions_per_imf,
        'selected_features': selected_features_dict,
    }


# ── Baseline models ──
def naive_forecast(series, test_frac=0.2):
    n = len(series)
    test_n = int(n * test_frac)
    true = series[-test_n:]
    pred = np.concatenate([[series[-(test_n+1)]], series[-test_n:-1]])
    return calc_errors(pred, true), pred

def rf_forecast(X, y, test_frac=0.2):
    """Random Forest baseline."""
    split = int(len(X) * (1 - test_frac))
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]
    rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    pred = rf.predict(X_test)
    errors = calc_errors(pred, y_test.values)
    importances = pd.Series(rf.feature_importances_, index=X.columns)
    return errors, pred, importances, y_test.values

def timeseries_cv(X, y, n_splits=5):
    """TimeSeriesSplit cross-validation with RF."""
    tscv = TimeSeriesSplit(n_splits=n_splits)
    fold_errors = []
    for fold, (train_idx, test_idx) in enumerate(tscv.split(X)):
        rf = RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=-1)
        rf.fit(X.iloc[train_idx], y.iloc[train_idx])
        pred = rf.predict(X.iloc[test_idx])
        fold_errors.append(calc_errors(pred, y.iloc[test_idx].values))
    return pd.DataFrame(fold_errors, index=[f'Fold_{i+1}' for i in range(n_splits)])
