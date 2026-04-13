import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt
import pmdarima as pm
from statsmodels.tsa.arima.model import ARIMA as StatsARIMA

# --- ADDED IMPORTS ---
from feature_selection import load_var, lasso_selection_coefs


# --- ADDED MISSING HELPER FUNCTIONS ---

def load_history(y_name, df_y, h, lag):
    """
    Creates lagged features for the target variable (auto-regressive features).
    """
    df = df_y.copy()
    for i in range(h, lag + h):
        col_name = f'{y_name}_{i}'
        df[col_name] = df[y_name].shift(i)

    # Drop NaN rows created by shifting
    df.dropna(inplace=True)
    return df


def pre_process(df, y_name, test_size):
    """
    Splits data into train/test and scales it using StandardScaler.
    """
    # Split into Train and Test (Shuffle=False to preserve time order)
    train, test = train_test_split(df, test_size=test_size, shuffle=False)

    # Separate Features (X) and Target (y)
    train_y = train[[y_name]]
    train_x = train.drop(columns=[y_name])

    test_y = test[[y_name]]
    test_x = test.drop(columns=[y_name])

    # Scale Features (X)
    scaler_x = StandardScaler()
    train_x_sc = scaler_x.fit_transform(train_x)
    test_x_sc = scaler_x.transform(test_x)

    # Scale Target (y)
    scaler_y = StandardScaler()
    train_y_sc = scaler_y.fit_transform(train_y)
    test_y_sc = scaler_y.transform(test_y)

    # Return in the exact order expected by main_forecast.py
    return train_x_sc, train_y_sc, test_x_sc, test_y_sc, scaler_y, scaler_y


# --- ORIGINAL FUNCTIONS (FIXED) ---

def nondecom_gen_feamat(y_name, xls_name, var_name, h, lag, test_size=0.2):  # Added test_size default
    # Fixed: Corrected path logic (assuming xls_name is passed correctly)
    df_y = pd.read_excel(xls_name, sheet_name=y_name, usecols=['date', 'close'])

    # Create auto-regressive features
    hist_df = load_history(y_name, df_y, h, lag)

    # Create exogenous features
    merged_df = load_var(y_name, xls_name, var_name, df_y, h, lag)

    # Feature Selection
    df_coefs, df_opt_coefs, keep_df = lasso_selection_coefs(merged_df, y_name, y_name, test_size)

    return hist_df, merged_df, keep_df, df_coefs


def cal_error(pred, true):
    pred = pred.reshape(-1)
    true = true.reshape(-1)
    rmse = np.sqrt(mean_squared_error(pred, true))
    mae = mean_absolute_error(pred, true)
    # Avoid division by zero
    with np.errstate(divide='ignore', invalid='ignore'):
        mape = 100 * np.mean(np.abs((pred - true) / true))
        smape = 100 * np.mean(np.abs(pred - true) / ((np.abs(pred) + np.abs(true)) / 2))
    return rmse, mae, mape, smape


class RegLSTM(nn.Module):
    def __init__(self, input_size, output_size, hid, num_layers, drop):
        # Handle drop as tuple or single value
        if isinstance(drop, (list, tuple)):
            drop1 = drop[0]
        else:
            drop1 = drop

        super(RegLSTM, self).__init__()
        self.rnn = nn.LSTM(input_size, hid, num_layers, dropout=drop1)
        self.reg = nn.Sequential(
            nn.Linear(hid, output_size),
        )

    def forward(self, x):
        y, _ = self.rnn(x)
        seq_len, batch_size, hidden_size = y.shape
        y = y.view(-1, hidden_size)
        y = self.reg(y)
        y = y.view(seq_len, batch_size, -1)
        return y


def train_lstm(train_input, train_target, device, hidden_size, num_layers, batch_size, num_epoch, drop=0.5):
    input_size = train_input.shape[1]
    output_size = 1

    # Fix list vs int for hidden_size
    if isinstance(hidden_size, list):
        hidden_size = hidden_size[0]

    # Reshape for LSTM: (Sequence Length, Batch, Features)
    # Assuming standard regression input (N, Features), treat N as Batch, Seq=1
    # Or N as Sequence. The code implies batch processing.

    batch_x = train_input[:, np.newaxis, :]  # (N, 1, F)
    batch_y = train_target[:, np.newaxis, :]

    batch_x = torch.tensor(batch_x, dtype=torch.float32, device=device)
    batch_y = torch.tensor(batch_y, dtype=torch.float32, device=device)

    model = RegLSTM(input_size, output_size, hidden_size, num_layers, drop).to(device)
    loss = nn.L1Loss()
    optimizer = torch.optim.Adam(model.parameters())

    print("Training......")
    for e in range(num_epoch):
        # Simple full-batch or mini-batch training loop
        # Given the shape logic above, let's treat the whole series as one sequence or batches
        optimizer.zero_grad()
        out = model(batch_x)
        l = loss(out, batch_y)
        l.backward()
        optimizer.step()

    torch.save(model.state_dict(), './net.pth')
    print("Save in:", './net.pth')
    return model


def predict_lstm(model, train_input, train_target, test_input, test_target, scaler_y_train, scaler_y_test, device):
    # Ensure model is in eval mode
    model.eval()

    test_input_tensor = torch.tensor(test_input, dtype=torch.float32).unsqueeze(1).to(device)

    with torch.no_grad():
        predictions = model(test_input_tensor)

    predictions = predictions.cpu().squeeze().numpy().reshape(-1, 1)

    predictions_inv = scaler_y_test.inverse_transform(predictions)
    test_target_inv = scaler_y_test.inverse_transform(test_target)

    # Calculate error
    test_target_np = test_target_inv.reshape(-1)
    rmse, mae, mape, smape = cal_error(predictions_inv, test_target_np)

    return predictions_inv, (rmse, mae, mape, smape)


# Renamed to avoid conflict with statsmodels
def run_ARIMA(hist_df, y_name, test_size):
    train_input, train_target, test_input, test_target, scaler_y_train, scaler_y_test = pre_process(hist_df, y_name,
                                                                                                    test_size)

    # Use Auto-ARIMA to find order
    model_auto = pm.auto_arima(train_target, train_input, seasonal=False, with_intercept=True)
    order = model_auto.order

    # Fit model
    model = StatsARIMA(train_target, order=order).fit()
    forecast = model.forecast(steps=len(test_target))

    pred_inv = scaler_y_test.inverse_transform(forecast.values.reshape(-1, 1))
    test_target_inv = scaler_y_test.inverse_transform(test_target).reshape(-1)

    rmse, mae, mape, smape = cal_error(pred_inv, test_target_inv)
    error = (rmse, mae, mape, smape)
    return error, pred_inv