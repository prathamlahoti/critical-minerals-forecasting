"""
trading_engine.py — Interval-bounded trading strategies following the paper.
Strategies: basic directional, interval-constrained, transaction-cost-aware.

KEY FIXES vs previous version:
  1. get_status: HOLD previous position when signal=0 (don't liquidate)
  2. cost_aware: lower default cost, compare in consistent units
  3. All strategies: proper position management
"""
import numpy as np
import pandas as pd


def get_status(signals):
    """Convert signal array to position status.
    
    FIX: When signal=0, HOLD previous position instead of going flat.
    This matches the paper's trading logic — a signal of 0 means
    'no new signal', not 'close position'.
    """
    status = np.zeros_like(signals)
    pos = 0
    for i in range(len(signals)):
        if signals[i] == 1:
            pos = 1
        elif signals[i] == -1:
            pos = -1
        # when signal == 0, keep previous position (pos unchanged)
        status[i] = pos
    return status


def basic_directional(actual, predicted, rf_daily=None):
    """Basic directional strategy: buy if predicted > yesterday, sell otherwise."""
    pred_t = predicted[1:]
    actual_t_minus_1 = actual[:-1]
    signals = np.where(pred_t > actual_t_minus_1, 1,
                       np.where(pred_t < actual_t_minus_1, -1, 0))
    status = get_status(signals)
    real_signals = np.concatenate(([status[0]], status[1:] - status[:-1]))
    daily_return = status * (actual[1:] - actual[:-1]) / actual[:-1] * 100

    AR = ((1 + daily_return / 100).cumprod()[-1] - 1) * 100
    MR = np.mean(daily_return)
    if rf_daily is not None:
        rf = rf_daily[1:len(daily_return)+1] if len(rf_daily) > len(daily_return) else np.zeros_like(daily_return)
        net_return = daily_return - rf[:len(daily_return)]
    else:
        net_return = daily_return
    SR = np.sqrt(252) * np.mean(net_return) / (np.std(net_return) + 1e-10)

    # Max drawdown
    cum = (1 + daily_return / 100).cumprod()
    peak = np.maximum.accumulate(cum)
    drawdown = (peak - cum) / peak * 100
    MDD = np.max(drawdown)

    n_trades = int(np.count_nonzero(np.diff(np.concatenate(([0], status)))))
    return {
        'Cumulative_Return': AR,
        'Average_Return': MR,
        'Sharpe_Ratio': SR,
        'Max_Drawdown': MDD,
        'Num_Trades': n_trades,
    }, daily_return, cum


def interval_bounded(actual, predicted, low_bound, high_bound, rf_daily=None):
    """Directional strategy with interval constraint.
    
    Only trade when prediction falls within the confidence interval,
    filtering out uncertain/noisy predictions.
    """
    pred_t = predicted[1:]
    actual_t_minus_1 = actual[:-1]
    lb = low_bound[1:]
    hb = high_bound[1:]
    # Interval restraint: predict must be within bounds
    in_interval = ((pred_t >= lb) & (pred_t <= hb)) | (lb > hb)
    signals = np.where(pred_t > actual_t_minus_1, 1,
                       np.where(pred_t < actual_t_minus_1, -1, 0))
    # Zero out signals where prediction is outside interval
    signals = signals * in_interval.astype(int)

    status = get_status(signals)
    real_signals = np.concatenate(([status[0]], status[1:] - status[:-1]))
    daily_return = status * (actual[1:] - actual[:-1]) / actual[:-1] * 100

    AR = ((1 + daily_return / 100).cumprod()[-1] - 1) * 100
    MR = np.mean(daily_return)
    if rf_daily is not None:
        rf = rf_daily[1:len(daily_return)+1] if len(rf_daily) > len(daily_return) else np.zeros_like(daily_return)
        net_return = daily_return - rf[:len(daily_return)]
    else:
        net_return = daily_return
    SR = np.sqrt(252) * np.mean(net_return) / (np.std(net_return) + 1e-10)

    cum = (1 + daily_return / 100).cumprod()
    peak = np.maximum.accumulate(cum)
    drawdown = (peak - cum) / peak * 100
    MDD = np.max(drawdown)

    return {
        'Cumulative_Return': AR,
        'Average_Return': MR,
        'Sharpe_Ratio': SR,
        'Max_Drawdown': MDD,
        'Num_Trades': int(np.count_nonzero(np.diff(np.concatenate(([0], status))))),
    }, daily_return, cum


def cost_aware(actual, predicted, cost_pct=0.01, rf_daily=None):
    """Strategy considering transaction costs.
    
    Only trade when predicted return exceeds transaction cost.
    FIX: lowered default cost_pct from 0.1 to 0.01.
    """
    pred_t = predicted[1:]
    actual_t_minus_1 = actual[:-1]
    direction = np.where(pred_t > actual_t_minus_1, 1,
                         np.where(pred_t < actual_t_minus_1, -1, 0))
    # Predicted absolute return in percentage
    pred_return = np.abs(pred_t - actual_t_minus_1) / actual_t_minus_1 * 100
    # Only trade when predicted return exceeds cost
    signals = direction * (pred_return > cost_pct).astype(int)

    status = get_status(signals)
    real_signals = np.concatenate(([status[0]], status[1:] - status[:-1]))
    # Deduct cost only on actual position changes
    trade_points = np.abs(np.diff(np.concatenate(([0], status)))) > 0
    cost_deduction = trade_points.astype(float) * cost_pct
    daily_return = status * (actual[1:] - actual[:-1]) / actual[:-1] * 100 - cost_deduction

    AR = ((1 + daily_return / 100).cumprod()[-1] - 1) * 100
    MR = np.mean(daily_return)
    if rf_daily is not None:
        rf = rf_daily[1:len(daily_return)+1] if len(rf_daily) > len(daily_return) else np.zeros_like(daily_return)
        net_return = daily_return - rf[:len(daily_return)]
    else:
        net_return = daily_return
    SR = np.sqrt(252) * np.mean(net_return) / (np.std(net_return) + 1e-10)

    cum = (1 + daily_return / 100).cumprod()
    peak = np.maximum.accumulate(cum)
    MDD = np.max((peak - cum) / peak * 100)

    return {
        'Cumulative_Return': AR,
        'Average_Return': MR,
        'Sharpe_Ratio': SR,
        'Max_Drawdown': MDD,
        'Num_Trades': int(np.count_nonzero(np.diff(np.concatenate(([0], status))))),
    }, daily_return, cum


def cost_interval_bounded(actual, predicted, low_bound, high_bound,
                          cost_pct=0.01, rf_daily=None):
    """Strategy with both transaction cost and interval constraint (Proposed).
    
    FIX: lowered default cost_pct, proper cost deduction, hold positions.
    """
    pred_t = predicted[1:]
    actual_t_minus_1 = actual[:-1]
    lb = low_bound[1:]
    hb = high_bound[1:]
    in_interval = ((pred_t >= lb) & (pred_t <= hb)) | (lb > hb)

    direction = np.where(pred_t > actual_t_minus_1, 1,
                         np.where(pred_t < actual_t_minus_1, -1, 0))
    pred_return = np.abs(pred_t - actual_t_minus_1) / actual_t_minus_1 * 100
    signals = direction * (pred_return > cost_pct).astype(int) * in_interval.astype(int)

    status = get_status(signals)
    real_signals = np.concatenate(([status[0]], status[1:] - status[:-1]))
    trade_points = np.abs(np.diff(np.concatenate(([0], status)))) > 0
    cost_deduction = trade_points.astype(float) * cost_pct
    daily_return = status * (actual[1:] - actual[:-1]) / actual[:-1] * 100 - cost_deduction

    AR = ((1 + daily_return / 100).cumprod()[-1] - 1) * 100
    MR = np.mean(daily_return)
    if rf_daily is not None:
        rf = rf_daily[1:len(daily_return)+1] if len(rf_daily) > len(daily_return) else np.zeros_like(daily_return)
        net_return = daily_return - rf[:len(daily_return)]
    else:
        net_return = daily_return
    SR = np.sqrt(252) * np.mean(net_return) / (np.std(net_return) + 1e-10)

    cum = (1 + daily_return / 100).cumprod()
    peak = np.maximum.accumulate(cum)
    MDD = np.max((peak - cum) / peak * 100)

    return {
        'Cumulative_Return': AR,
        'Average_Return': MR,
        'Sharpe_Ratio': SR,
        'Max_Drawdown': MDD,
        'Num_Trades': int(np.count_nonzero(np.diff(np.concatenate(([0], status))))),
    }, daily_return, cum


def buy_and_hold(actual):
    """Simple buy-and-hold benchmark."""
    daily_return = (actual[1:] - actual[:-1]) / actual[:-1] * 100
    AR = ((1 + daily_return / 100).cumprod()[-1] - 1) * 100
    MR = np.mean(daily_return)
    SR = np.sqrt(252) * MR / (np.std(daily_return) + 1e-10)
    cum = (1 + daily_return / 100).cumprod()
    peak = np.maximum.accumulate(cum)
    MDD = np.max((peak - cum) / peak * 100)
    return {
        'Cumulative_Return': AR,
        'Average_Return': MR,
        'Sharpe_Ratio': SR,
        'Max_Drawdown': MDD,
        'Num_Trades': 1,
    }, daily_return, cum
