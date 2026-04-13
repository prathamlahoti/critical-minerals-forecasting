"""
data_loader.py — Load, clean, and prepare all data for the critical mineral pipeline.
Sources: 8 company stock prices (Excel), MVIS benchmark (Excel),
DXY/SP500/VIX/CSI300 (Yahoo), Google Trends, SF Fed sentiment.
"""
import os
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "mineral_outputs")
os.makedirs(OUT, exist_ok=True)

# Canonical 8-company price columns present in the Excel stock sheet.
TICKER_SHORT = {
    "GLEN.L (TRDPRC_1)": "GLEN.L",
    "BHP.AX (TRDPRC_1)": "BHP.AX",
    "RIO.AX (TRDPRC_1)": "RIO.AX",
    "FCX (TRDPRC_1)": "FCX",
    "ALB (TRDPRC_1)": "ALB",
    "2899.HK (TRDPRC_1)": "2899.HK",
    "002460.SZ (TRDPRC_1)": "002460.SZ",
    "AAL.L (TRDPRC_1)": "AAL.L",
}
ALL_TICKERS = list(TICKER_SHORT.keys())
STOCK_TARGETS = [TICKER_SHORT[t] for t in ALL_TICKERS]

# Conservative defaults (used only if Excel mapping cannot be derived).
MINERAL_GROUPS = {
    "Nickel": ["GLEN.L (TRDPRC_1)", "BHP.AX (TRDPRC_1)"],
    "Lithium": ["ALB (TRDPRC_1)", "002460.SZ (TRDPRC_1)", "RIO.AX (TRDPRC_1)", "2899.HK (TRDPRC_1)"],
    "Cobalt": ["GLEN.L (TRDPRC_1)"],
    "Rare_Earth": [],
}


def load_stock_prices():
    """Load and clean the 8-company stock price Excel (close prices only)."""
    fp = os.path.join(BASE, "Top Critical Mineral Companies & Stock Price 2026.xlsx")
    df = pd.read_excel(fp, sheet_name="Stock Price")
    # Row 0 repeats the string 'Close' under ticker columns.
    df = df.iloc[1:].reset_index(drop=True)
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    for c in ALL_TICKERS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["Date"]).sort_values("Date").set_index("Date")
    df = df.ffill().bfill().dropna()
    return df


def derive_mineral_groups_from_excel():
    """Derive ticker-to-mineral mapping from the company metadata sheet by keyword matching."""
    fp = os.path.join(BASE, "Top Critical Mineral Companies & Stock Price 2026.xlsx")
    try:
        df = pd.read_excel(fp, sheet_name="Top Critical Mineral Companies ")
    except Exception:
        return MINERAL_GROUPS.copy(), pd.DataFrame()

    cols_lower = {c: str(c).strip().lower() for c in df.columns}
    ticker_col = None
    minerals_col = None
    company_col = None
    for c, lc in cols_lower.items():
        if "ticker" in lc:
            ticker_col = c
        elif "critical minerals" in lc:
            minerals_col = c
        elif "company" in lc:
            company_col = c

    if ticker_col is None or minerals_col is None:
        return MINERAL_GROUPS.copy(), pd.DataFrame()

    ticker_to_full = {v: k for k, v in TICKER_SHORT.items()}
    groups = {k: [] for k in ["Nickel", "Lithium", "Cobalt", "Rare_Earth"]}
    rows = []

    for _, r in df.iterrows():
        short_ticker = str(r.get(ticker_col, "")).strip()
        if short_ticker not in ticker_to_full:
            continue

        full_ticker = ticker_to_full[short_ticker]
        desc = str(r.get(minerals_col, "")).lower()
        company = str(r.get(company_col, short_ticker)).strip()

        if "nickel" in desc:
            groups["Nickel"].append(full_ticker)
        if "lithium" in desc:
            groups["Lithium"].append(full_ticker)
        if "cobalt" in desc:
            groups["Cobalt"].append(full_ticker)
        if "rare earth" in desc or "rare-earth" in desc:
            groups["Rare_Earth"].append(full_ticker)

        rows.append(
            {
                "Company": company,
                "Ticker": short_ticker,
                "Mapped_Ticker_Column": full_ticker,
                "Minerals_Text": str(r.get(minerals_col, "")),
                "Maps_To_Nickel": int(full_ticker in groups["Nickel"]),
                "Maps_To_Lithium": int(full_ticker in groups["Lithium"]),
                "Maps_To_Cobalt": int(full_ticker in groups["Cobalt"]),
                "Maps_To_Rare_Earth": int(full_ticker in groups["Rare_Earth"]),
            }
        )

    # Stable deduped ordering using ALL_TICKERS.
    for mineral in groups:
        ordered = []
        seen = set()
        for ticker in ALL_TICKERS:
            if ticker in groups[mineral] and ticker not in seen:
                seen.add(ticker)
                ordered.append(ticker)
        groups[mineral] = ordered

    # Keep default fallback for key groups if sheet parsing is too sparse.
    for mineral in ["Nickel", "Lithium", "Cobalt"]:
        if not groups[mineral]:
            groups[mineral] = MINERAL_GROUPS[mineral]

    mapping_df = pd.DataFrame(rows)
    return groups, mapping_df


def load_mvis_benchmark():
    """Load and clean MVIS Global Rare Earth/Strategic Metals benchmark."""
    fp = os.path.join(BASE, "MVIS Global Rare Earth OR Strategic Metals (Pr) Index_Benchmark Index.xlsx")
    df_raw = pd.read_excel(fp, sheet_name="Sheet 1", header=None)

    header_row = None
    for i in range(len(df_raw)):
        if "Exchange Date" in str(df_raw.iloc[i, 0]).strip():
            header_row = i
            break
    if header_row is None:
        header_row = 17

    df = df_raw.iloc[header_row + 1 :, :7].reset_index(drop=True)
    df.columns = ["Date", "Net", "PctChg", "Open", "Close", "Low", "High"]
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    for c in ["Open", "Close", "Low", "High", "Net", "PctChg"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["Date", "Close"]).sort_values("Date").set_index("Date")
    return df


def _download_close_series(ticker, col_name):
    try:
        import yfinance as yf

        df = yf.download(ticker, start="2010-01-01", end="2026-12-31", progress=False, auto_adjust=True)
        if df.empty:
            return None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        if "Close" not in df.columns:
            return None
        out = df[["Close"]].rename(columns={"Close": col_name})
        out.index = pd.to_datetime(out.index)
        if isinstance(out.index, pd.MultiIndex):
            out.index = out.index.get_level_values(0)
        out.index.name = "Date"
        return out
    except Exception:
        return None


def load_dxy_spx_vix_from_excel():
    """Load DXY/SP500/VIX from the provided Excel file when present."""
    fp = os.path.join(BASE, "U.S. Dollar Index (DXY).xlsx")
    if not os.path.exists(fp):
        return None

    try:
        df = pd.read_excel(fp)
    except Exception:
        return None

    if "Date" not in df.columns:
        return None

    df = df.iloc[1:].copy()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    rename_map = {
        ".DXY (TRDPRC_1)": "DXY",
        ".SPX (TRDPRC_1)": "SP500",
        ".VIX (TRDPRC_1)": "VIX",
    }
    keep = ["Date"] + [c for c in rename_map if c in df.columns]
    if len(keep) <= 1:
        return None

    out = df[keep].rename(columns=rename_map)
    for c in ["DXY", "SP500", "VIX"]:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")
    out = out.dropna(subset=["Date"]).sort_values("Date").set_index("Date")
    out = out.ffill().bfill()

    # Keep only columns with at least one valid numeric value.
    valid_cols = [c for c in ["DXY", "SP500", "VIX"] if c in out.columns and out[c].notna().any()]
    if not valid_cols:
        return None

    out = out[valid_cols]
    print(f"  DXY/SP500/VIX from Excel loaded: {out.shape}")
    return out


def load_company_ohlc():
    """Download Open/High/Low for all 8 companies from Yahoo Finance."""
    try:
        import yfinance as yf
    except Exception:
        return None

    all_series = []
    for full_ticker, short in TICKER_SHORT.items():
        try:
            df = yf.download(short, start="2010-01-01", end="2026-12-31", progress=False, auto_adjust=True)
            if df.empty:
                continue
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)

            keep = [c for c in ["Open", "High", "Low"] if c in df.columns]
            if not keep:
                continue

            out = df[keep].copy()
            out = out.rename(columns={c: f"{short}_{c}" for c in keep})
            out.index = pd.to_datetime(out.index)
            if isinstance(out.index, pd.MultiIndex):
                out.index = out.index.get_level_values(0)
            out.index.name = "Date"
            all_series.append(out)
        except Exception:
            continue

    if not all_series:
        return None

    merged = all_series[0]
    for s in all_series[1:]:
        merged = merged.join(s, how="outer")
    print(f"  Company OHLC (Open/High/Low) loaded: {merged.shape}")
    return merged


def load_market_indices():
    """Load market predictors with Excel-first policy and Yahoo fallback."""
    series = {}

    excel_df = load_dxy_spx_vix_from_excel()
    if excel_df is not None:
        for col in excel_df.columns:
            series[col] = excel_df[[col]]

    if "VIX" not in series:
        vix = _download_close_series("^VIX", "VIX")
        if vix is not None:
            print(f"  VIX loaded from Yahoo: {len(vix)} rows")
            series["VIX"] = vix

    if "SP500" not in series:
        sp500 = _download_close_series("^GSPC", "SP500")
        if sp500 is not None:
            print(f"  SP500 loaded from Yahoo: {len(sp500)} rows")
            series["SP500"] = sp500

    if "DXY" not in series:
        dxy = _download_close_series("DX-Y.NYB", "DXY")
        if dxy is None:
            dxy = _download_close_series("DXY", "DXY")
        if dxy is not None:
            print(f"  DXY loaded from Yahoo: {len(dxy)} rows")
            series["DXY"] = dxy

    csi300 = _download_close_series("000300.SS", "CSI300")
    if csi300 is not None:
        print(f"  CSI300 loaded: {len(csi300)} rows")
        series["CSI300"] = csi300

    if not series:
        return None

    merged = None
    for _, s in series.items():
        merged = s if merged is None else merged.join(s, how="outer")
    return merged


def load_google_trends():
    """Google Trends for mineral public-attention proxies."""
    try:
        from pytrends.request import TrendReq

        pytrends = TrendReq(hl="en-US", tz=330)
        keywords = ["nickel price", "lithium price", "cobalt price", "rare earth price"]
        pytrends.build_payload(keywords, timeframe="2011-01-01 2026-03-20", geo="")
        df = pytrends.interest_over_time()
        if "isPartial" in df.columns:
            df = df.drop("isPartial", axis=1)
        df.index.name = "Date"
        print(f"  Google Trends loaded: {len(df)} rows")
        return df
    except Exception as e:
        print(f"  Warning: Could not load Google Trends: {e}")
        return None


def load_sf_fed_sentiment():
    """Daily News Sentiment Index (SF Fed)."""
    try:
        url = "https://www.frbsf.org/wp-content/uploads/news_sentiment_data.xlsx"
        df = pd.read_excel(url, sheet_name="Data")
        df["Date"] = pd.to_datetime(df["date"], errors="coerce")
        df = df.dropna(subset=["Date"]).set_index("Date")
        sentiment = df[["News Sentiment"]].rename(columns={"News Sentiment": "SF_Fed_Sentiment"})
        print(f"  SF Fed Sentiment loaded: {len(sentiment)} rows")
        return sentiment
    except Exception as e:
        print(f"  Warning: Could not load SF Fed Sentiment: {e}")
        return None


def build_composite_indices(stock_df, groups, mvis_df=None):
    """Build composite indices; use MVIS fallback for Rare_Earth if no dedicated stock mapping exists."""
    composites = {}
    for mineral, tickers in groups.items():
        if tickers:
            sub = stock_df[tickers].copy()
            normalized = sub / sub.iloc[0] * 100
            composites[mineral] = normalized.mean(axis=1)
        elif mineral == "Rare_Earth" and mvis_df is not None and not mvis_df.empty:
            aligned = mvis_df[["Close"]].reindex(stock_df.index).ffill().bfill()["Close"]
            composites[mineral] = aligned / aligned.iloc[0] * 100
        else:
            composites[mineral] = np.nan
    return pd.DataFrame(composites, index=stock_df.index)


def build_full_dataset():
    """Load all sources and return prepared dataset dictionary."""
    print("Loading stock prices...")
    stock_df = load_stock_prices()
    print(f"  Stocks: {stock_df.shape}")

    print("Loading MVIS benchmark...")
    mvis_df = load_mvis_benchmark()
    print(f"  MVIS: {mvis_df.shape}")

    print("Deriving mineral-company mapping from Excel...")
    mineral_groups, mapping_df = derive_mineral_groups_from_excel()
    for mineral, tickers in mineral_groups.items():
        print(f"  {mineral}: {[TICKER_SHORT.get(t, t) for t in tickers]}")

    print("Building composite indices...")
    comp_df = build_composite_indices(stock_df, mineral_groups, mvis_df=mvis_df)
    print(f"  Composites: {comp_df.shape}")

    print("Loading market indices (VIX/SP500/DXY/CSI300)...")
    market_df = load_market_indices()
    vix_df = market_df[["VIX"]] if market_df is not None and "VIX" in market_df.columns else None

    print("Loading company OHLC predictors...")
    ohlc_df = load_company_ohlc()

    print("Loading Google Trends...")
    gtrends_df = load_google_trends()

    print("Loading SF Fed Sentiment...")
    sf_fed_df = load_sf_fed_sentiment()

    master = comp_df.copy()
    master = master.join(mvis_df[["Close"]].rename(columns={"Close": "MVIS"}), how="left")

    for t in ALL_TICKERS:
        master = master.join(stock_df[[t]].rename(columns={t: TICKER_SHORT[t]}), how="left")

    if market_df is not None:
        master = master.join(market_df, how="left")
    if ohlc_df is not None:
        master = master.join(ohlc_df, how="left")
    if gtrends_df is not None:
        master = master.join(gtrends_df, how="left")
    if sf_fed_df is not None:
        master = master.join(sf_fed_df, how="left")

    master = master.join(
        mvis_df[["High", "Low"]].rename(columns={"High": "MVIS_High", "Low": "MVIS_Low"}),
        how="left",
    )

    master = master.ffill().bfill().dropna()
    print(f"  Master dataset: {master.shape}")

    return {
        "stock_df": stock_df,
        "mvis_df": mvis_df,
        "comp_df": comp_df,
        "master": master,
        "vix_df": vix_df,
        "market_df": market_df,
        "ohlc_df": ohlc_df,
        "gtrends_df": gtrends_df,
        "sf_fed_df": sf_fed_df,
        "mineral_groups": mineral_groups,
        "mapping_df": mapping_df,
    }


if __name__ == "__main__":
    data = build_full_dataset()
    print("\nMaster columns:", list(data["master"].columns))
    print("Master date range:", data["master"].index.min(), "to", data["master"].index.max())
    print("Master shape:", data["master"].shape)
