import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import cross_val_score, KFold
from sklearn.model_selection import GridSearchCV, train_test_split
import torch

# Ensure these files are in the same directory
from decompose import *
from feature_selection import *
from forecast_model import *
import pmdarima as pm
from statsmodels.tsa.arima.model import ARIMA

# --- CONFIGURATION ---
y_name = 'close'
xls_price = '../../Data/carbon price.xlsx'
xls_indicators = '../../Data/indicators.xlsx'

h = 1           # Forecast horizon (1 day ahead)
lag = 5         # Lag features (using past 5 days)
test_size = 0.2 # 20% test set

var_name = ['Brent','WTI','coal','gas','elec','CSI300','CSI500','SSEC','SP500','USD','EUR','EUA','AQI','sentiment','baidu']

# --- EXECUTION ---

# decompose
df_y, series = load_y(y_name, xls_price)
K = 9
imfs = VMD_decompose(series, K) # Ensure VMD_decompose is available in decompose.py

# entropy calculation
try:
    import EntropyHub as EH
    ae = EH.ApEn(series)
    print(f"ApEn: {ae}\n")
    aes = []
    for i in range(imfs.shape[0]):
        aes.append(EH.ApEn(imfs[i,:])[0][-1])
except ImportError:
    print("Warning: EntropyHub not installed. Skipping entropy stats.")

df_feature = compute_imf_feature(series, imfs)

# variable selection
merged_df_dict = {}
keep_df_dict = {}

print("Starting Feature Selection...")
for i in range(K):
    imf_name = 'imf%d'%(i+1)
    # Prepare IMF dataframe
    df_imf = pd.DataFrame(imfs[i, :], columns=[y_name])
    df_imf['date'] = df_y['date'] # Add date column back

    # Load variables and select features
    merged_df_dict[imf_name] = load_var(y_name, xls_indicators, var_name, df_imf, h, lag)
    df_coefs_imf, _, keep_df_imf = lasso_selection_coefs(merged_df_dict[imf_name], y_name, imf_name, test_size)
    keep_df_dict[imf_name] = keep_df_imf
    print(f"IMF {i+1} features selected.")

# forecasting
batch_size = 128
num_epoch = 100
hid = [40]*2
output_size = 1
hidden_size = 64
num_layers = 1
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

pred_imfs = []
print("Starting Forecasting...")
for i in range(K):
    train_input, train_target, test_input, test_target, scaler_y_train, scaler_y_test = pre_process(keep_df_dict['imf%d'%(i+1)], y_name, test_size)

    if i < 2: # High frequency IMFs -> ARIMA
        print(f"Training ARIMA for IMF {i+1}...")
        # FIXED: Use the order found by auto_arima instead of undefined 'arima_orders'
        model_auto = pm.auto_arima(train_target, train_input, seasonal=False, with_intercept=True)
        print(f'Best order for IMF {i+1}: {model_auto.order}')

        model = ARIMA(train_target, order=model_auto.order).fit()
        # Forecast
        forecast = model.forecast(steps=len(test_target)) # Simplified forecasting
        pred_inv = scaler_y_test.inverse_transform(forecast.reshape(-1,1))
        pred_imfs.append(pred_inv)
    else: # Low frequency IMFs -> LSTM
        print(f"Training LSTM for IMF {i+1}...")
        model = train_lstm(train_input, train_target, device, hid, num_layers, batch_size, num_epoch)
        predictions, df_error = predict_lstm(model, train_input, train_target, test_input, test_target, scaler_y_train, scaler_y_test, device)
        pred_imfs.append(predictions)

# Aggregation and Error Calculation
pred_aggregate = np.sum(np.array(pred_imfs), axis=0)
# Note: You might need to align 'true_y' with the test set length
true_y = df_y[y_name].values[-len(pred_aggregate):]

rmse, mae, mape, smape = cal_error(pred_aggregate, true_y)
error = (rmse, mae, mape, smape)
print(f"\nFinal Results:\nRMSE: {rmse}\nMAE: {mae}\nMAPE: {mape}\nsMAPE: {smape}")