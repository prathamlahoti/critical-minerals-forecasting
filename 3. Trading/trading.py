import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# the basic directional strategy
def scheme2(df, model):
    Cthat = df[model].values[1:]
    Ct_1 = df['CEA'].values[:-1]
    It = np.where(Cthat > Ct_1, 1, np.where(Cthat < Ct_1, -1, 0))
    status = get_status(It)
    real_It = np.concatenate(([status[0]], status[1:]-status[:-1]))
    y = df['CEA'].values
    daily_return = real_It * (y[1:]-y[:-1])/y[:-1] * 100
    AR = ((1+daily_return/100).cumprod()[-1]-1)*100
    MR = np.mean(daily_return)
    net_return = daily_return-df_merge['rf_daily'].values[1:]
    SR = np.sqrt(252)*np.mean(net_return)/np.std(net_return)
    return [AR, MR, SR, int(np.count_nonzero(real_It))], daily_return, It

# the basic directional strategy with interval constraint
def scheme22(df, model):
    Cthat = df[model].values[1:]
    Ct_1 = df['CEA'].values[:-1]
    left_bound = df['low'].values[1:]
    right_bound = df['high'].values[1:]
    interval_restrain = np.where(((Cthat>=left_bound) & (Cthat<=right_bound))| (left_bound>right_bound) ,1,0) 
    It = np.where(Cthat > Ct_1, 1, np.where(Cthat < Ct_1, -1, 0))*interval_restrain 
    y = df['CEA'].values
    status = get_status(It)
    real_It = np.concatenate(([status[0]], status[1:]-status[:-1]))
    daily_return = real_It * (y[1:]-y[:-1])/y[:-1] * 100
    AR = ((1+daily_return/100).cumprod()[-1]-1)*100
    MR = np.mean(daily_return)
    net_return = daily_return-df_merge['rf_daily'].values[1:]
    SR = np.sqrt(252)*np.mean(net_return)/np.std(net_return)
    return [AR, MR, SR, int(np.count_nonzero(real_It))], daily_return, It

# the strategy considering transaction cost
def scheme3(df, model, cost):
    Cthat = df[model].values[1:]
    Ct_1 = df['CEA'].values[:-1]
    rise = np.where(Cthat > Ct_1, 1, np.where(Cthat < Ct_1, -1, 0)) 
    pred_return = (Cthat-Ct_1)/Ct_1 * 100 * rise 
    It = rise*np.where(pred_return > cost, 1, 0)
    status = get_status(It)
    real_It = np.concatenate(([status[0]], status[1:]-status[:-1]))  
    y = df['CEA'].values
    daily_return = real_It * (y[1:]-(1+cost/100)*y[:-1])/y[:-1] * 100
    AR = ((1+daily_return/100).cumprod()[-1]-1)*100
    MR = np.mean(daily_return)
    net_return = daily_return-df_merge['rf_daily'].values[1:]
    SR = np.sqrt(252)*np.mean(net_return)/np.std(net_return)
    return [AR, MR, SR, int(np.count_nonzero(real_It))], daily_return, It

# the strategy considering transaction cost and interval constraint
def scheme33(df, model, cost):
    Cthat = df[model].values[1:]
    Ct_1 = df['CEA'].values[:-1]
    left_bound = df['low'].values[1:]
    right_bound = df['high'].values[1:]
    interval_restrain = np.where(((Cthat>=left_bound) & (Cthat<=right_bound))| (left_bound>right_bound) ,1,0)
    rise = np.where(Cthat > Ct_1, 1, np.where(Cthat < Ct_1, -1, 0))
    pred_return = (Cthat-Ct_1)/Ct_1 * 100 * rise
    It = rise * np.where(pred_return > cost, 1, 0) * interval_restrain
    y = df['CEA'].values
    status = get_status(It)
    real_It = np.concatenate(([status[0]], status[1:]-status[:-1]))
    daily_return = real_It * (y[1:]-(1+cost/100)*y[:-1])/y[:-1] * 100
    AR = ((1+daily_return/100).cumprod()[-1]-1)*100
    MR = np.mean(daily_return)
    net_return = daily_return-df_merge['rf_daily'].values[1:]
    SR = np.sqrt(252)*np.mean(net_return)/np.std(net_return)
    return [AR, MR, SR, int(np.count_nonzero(real_It))], daily_return, It