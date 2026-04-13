import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Lasso
from sklearn.linear_model import LassoCV
from sklearn.metrics import mean_squared_error
import math


def load_var(y_name, xls_name, var_name, freq_series, h, lag):
    sheet_name = var_name
    var_df_list = []
    for i in range(len(sheet_name)):
        #print('load ', sheet_name[i])
        df = pd.read_excel(xls_name, sheet_name=sheet_name[i], usecols=['date','close'])
        df['date'] = pd.to_datetime(df['date'].astype(str)) 
        df_no_duplicates = df.drop_duplicates(subset=['date'],inplace=True) 
        df.rename(columns={'close': var_name[i]}, inplace=True)
        var_df_list.append(df)
        #print(len(df))

    for i in range(1,lag+1):
        #print('generate lag ', i)
        lag_df = freq_series.copy()
        lag_df[y_name].iloc[i:] = freq_series[y_name][:len(freq_series)-i]
        lag_df = lag_df.iloc[i:].reset_index(drop=True) 
        lag_df.rename(columns={y_name: y_name+'_'+str(i)}, inplace=True)
        #print(len(lag_df))
        var_df_list.append(lag_df)

    base = var_df_list[-1-h]
    for df in var_df_list[:-1-h]+var_df_list[-1-h+1:]:
        merged_df = pd.merge(base, df, on='date',how='left')
        base = merged_df
    merged_df = pd.merge(merged_df, freq_series, on='date',how='left')

    merged_df.set_index('date', inplace=True, drop=True)

    col_order = [y_name]+var_name+[y_name+'_'+str(ele) for ele in range(1,lag+1)] 
    merged_df = merged_df.reindex(columns=col_order)

    merged_df = merged_df.interpolate(method='ffill')
    for i in range(len(var_name)):
        var = var_name[i]
        merged_df[var][h:] = merged_df[var][:len(merged_df)-h].values
        merged_df[var][:h] = np.nan


    nan_rows = merged_df.isna().any(axis=1)
    last_nan_row_index = nan_rows.idxmin() 
    merged_df = merged_df.loc[last_nan_row_index:]
        
    return merged_df


def lasso_selection_coefs(merged_df, y_name, freq, test_size):
    
    scaler=StandardScaler()
    df_sc= scaler.fit_transform(merged_df) 
    df_sc = pd.DataFrame(df_sc, columns=merged_df.columns)
    y = df_sc[y_name]
    X = df_sc.drop(y_name, axis=1)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
    X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=test_size, shuffle=False)

    alpha_lasso = np.arange(1e-3,1e-1,1e-4) 
    lasso = Lasso() 
    coefs_lasso = [] 
    mses_lasso_val = []
    for i in alpha_lasso:
        lasso.set_params(alpha = i)
        lasso.fit(X_train, y_train)
        coefs_lasso.append(lasso.coef_)
        y_pred_val = lasso.predict(X_val)
        mse_val = mean_squared_error(y_val, y_pred_val)
        mses_lasso_val.append(mse_val)

    min_mse = min(mses_lasso_val)
    min_index = mses_lasso_val.index(min_mse) 
    opt_alpha = alpha_lasso[min_index]
    print('when alpha=', opt_alpha, ', mse reaches the minimum of ', min_mse)
    lasso = Lasso(alpha=opt_alpha) 
    model_lasso = lasso.fit(X_train, y_train)
    coef = pd.Series(model_lasso.coef_,index=X_train.columns)
    print(coef[coef != 0].abs().sort_values(ascending = False))
    df_coefs = pd.DataFrame(coef, columns=[freq])
    
    keep_feature_list = list(coef[coef != 0].abs().sort_values(ascending = False).index)
    keep_merged_df = merged_df[[y_name]+keep_feature_list]

    return df_coefs, None, keep_merged_df
