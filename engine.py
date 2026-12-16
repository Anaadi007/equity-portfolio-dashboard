"""
Analytics engine for the Equity Analysis & Portfolio Management dashboard.

Everything here is plain pandas / numpy / scipy so every number shown in the
dashboard can be traced and reproduced. Data comes from Yahoo Finance
(yfinance, dividend-adjusted prices) and FRED (public CSV endpoint).
"""
from __future__ import annotations

import io
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize

TD = 252  # trading days per year

# --------------------------------------------------------------------------
# Investment universe (60+ US large caps, GICS sector)
# --------------------------------------------------------------------------
UNIVERSE = {
    # Information Technology
    "AAPL": "Information Technology", "MSFT": "Information Technology",
    "NVDA": "Information Technology", "AVGO": "Information Technology",
    "ORCL": "Information Technology", "CRM": "Information Technology",
    "ADBE": "Information Technology", "AMD": "Information Technology",
    "CSCO": "Information Technology", "ACN": "Information Technology",
    "TXN": "Information Technology", "INTC": "Information Technology",
    # Communication Services
    "GOOGL": "Communication Services", "META": "Communication Services",
    "NFLX": "Communication Services", "DIS": "Communication Services",
    "TMUS": "Communication Services", "VZ": "Communication Services",
    "T": "Communication Services",
    # Financials
    "JPM": "Financials", "BAC": "Financials", "GS": "Financials",
    "MS": "Financials", "V": "Financials", "MA": "Financials",
    "BRK-B": "Financials", "AXP": "Financials", "BLK": "Financials",
    # Health Care
    "LLY": "Health Care", "JNJ": "Health Care", "UNH": "Health Care",
    "ABBV": "Health Care", "MRK": "Health Care", "PFE": "Health Care",
    "TMO": "Health Care", "ISRG": "Health Care", "AMGN": "Health Care",
    # Consumer Discretionary
    "AMZN": "Consumer Discretionary", "TSLA": "Consumer Discretionary",
    "HD": "Consumer Discretionary", "MCD": "Consumer Discretionary",
    "NKE": "Consumer Discretionary", "LOW": "Consumer Discretionary",
    "BKNG": "Consumer Discretionary", "SBUX": "Consumer Discretionary",
    # Consumer Staples
    "PG": "Consumer Staples", "KO": "Consumer Staples", "PEP": "Consumer Staples",
    "COST": "Consumer Staples", "WMT": "Consumer Staples", "PM": "Consumer Staples",
    "MDLZ": "Consumer Staples",
    # Energy
    "XOM": "Energy", "CVX": "Energy", "COP": "Energy", "EOG": "Energy", "SLB": "Energy",
    # Industrials
    "CAT": "Industrials", "GE": "Industrials", "HON": "Industrials",
    "UNP": "Industrials", "RTX": "Industrials", "DE": "Industrials",
    "ETN": "Industrials", "LMT": "Industrials",
    # Utilities
    "NEE": "Utilities", "DUK": "Utilities", "SO": "Utilities", "AEP": "Utilities",
    # Materials
    "LIN": "Materials", "SHW": "Materials", "APD": "Materials", "FCX": "Materials",
    # Real Estate
    "PLD": "Real Estate", "AMT": "Real Estate",
}

SECTOR_ETF = {
    "Information Technology": "XLK", "Communication Services": "XLC",
    "Financials": "XLF", "Health Care": "XLV", "Consumer Discretionary": "XLY",
    "Consumer Staples": "XLP", "Energy": "XLE", "Industrials": "XLI",
    "Utilities": "XLU", "Materials": "XLB", "Real Estate": "XLRE",
}

FACTOR_TICKERS = {"rates": "^TNX", "oil": "USO", "tips": "TIP", "treas": "IEF"}

DEFAULT_HOLDINGS = ["MSFT", "NVDA", "AVGO", "GOOGL", "META", "JPM", "V",
                    "LLY", "JNJ", "COST", "PG", "CAT", "XOM", "NEE"]

FINANCIAL_SECTORS = {"Financials"}

# --------------------------------------------------------------------------
# Data loading
# --------------------------------------------------------------------------
def load_prices(tickers, start, end=None):
    """Dividend-adjusted closes and volumes from Yahoo Finance."""
    import yfinance as yf
    tickers = sorted(set(tickers))
    raw = yf.download(tickers, start=start, end=end, auto_adjust=True,
                      progress=False, threads=True, group_by="column")
    if raw is None or raw.empty:
        raise RuntimeError("No price data returned from Yahoo Finance.")
    if isinstance(raw.columns, pd.MultiIndex):
        close = raw["Close"].copy()
        vol = raw["Volume"].copy() if "Volume" in raw.columns.get_level_values(0) else None
    else:  # single ticker
        close = raw[["Close"]].rename(columns={"Close": tickers[0]})
        vol = raw[["Volume"]].rename(columns={"Volume": tickers[0]})
    close.index = pd.to_datetime(close.index).tz_localize(None)
    if vol is not None:
        vol.index = pd.to_datetime(vol.index).tz_localize(None)
    return close.sort_index(), vol


INFO_FIELDS = [
    "shortName", "sector", "industry", "marketCap", "currentPrice", "trailingPE",
    "forwardPE", "priceToBook", "enterpriseToEbitda", "returnOnEquity",
    "returnOnAssets", "revenueGrowth", "earningsGrowth", "debtToEquity",
    "currentRatio", "freeCashflow", "operatingCashflow", "trailingAnnualDividendYield",
    "dividendRate", "payoutRatio", "beta", "averageVolume", "sharesOutstanding",
    "totalDebt", "totalCash", "ebitda", "trailingEps", "forwardEps",
    "trailingPegRatio", "bookValue", "profitMargins", "operatingMargins",
    "grossMargins", "totalRevenue", "longBusinessSummary", "enterpriseValue",
    "targetMeanPrice", "fiftyTwoWeekHigh", "fiftyTwoWeekLow",
]


def _one_info(t):
    import yfinance as yf
    try:
        info = yf.Ticker(t).info or {}
    except Exception:
        info = {}
    row = {k: info.get(k) for k in INFO_FIELDS}
    row["ticker"] = t
    return row


def load_info(tickers):
    """Snapshot fundamentals for many tickers (threaded)."""
    with ThreadPoolExecutor(max_workers=8) as ex:
        rows = list(ex.map(_one_info, tickers))
    df = pd.DataFrame(rows).set_index("ticker")
    num_cols = [c for c in df.columns if c not in
                ("shortName", "sector", "industry", "longBusinessSummary")]
    df[num_cols] = df[num_cols].apply(pd.to_numeric, errors="coerce")
    # yfinance reports debtToEquity in percent (e.g. 150 = 1.5x)
    df["debtToEquity"] = df["debtToEquity"] / 100.0
    df["gics_sector"] = [UNIVERSE.get(t, s) for t, s in zip(df.index, df["sector"])]
    return df


def load_statements(ticker):
    """Annual income statement, balance sheet and cash flow (up to 4-5 years)."""
    import yfinance as yf
    tk = yf.Ticker(ticker)
    out = {}
    for name, attr in [("income", "income_stmt"), ("balance", "balance_sheet"),
                       ("cashflow", "cashflow")]:
        try:
            df = getattr(tk, attr)
            df = df if isinstance(df, pd.DataFrame) else pd.DataFrame()
        except Exception:
            df = pd.DataFrame()
        if not df.empty:
            df = df.loc[:, sorted(df.columns)]  # oldest -> newest
            df.columns = [pd.to_datetime(c).year for c in df.columns]
        out[name] = df
    return out


FRED_SERIES = {
    "Real GDP growth (q/q SAAR, %)": "A191RL1Q225SBEA",
    "CPI (index)": "CPIAUCSL",
    "Core PCE (index)": "PCEPILFE",
    "Fed funds rate (%)": "FEDFUNDS",
    "Unemployment rate (%)": "UNRATE",
    "Nonfarm payrolls (000s)": "PAYEMS",
    "Avg hourly earnings ($)": "CES0500000003",
    "10Y-2Y Treasury spread (pp)": "T10Y2Y",
    "10Y Treasury yield (%)": "DGS10",
    "3M T-bill (%)": "DTB3",
    "HY credit spread (pp)": "BAMLH0A0HYM2",
    "5Y breakeven inflation (%)": "T5YIE",
    "VIX": "VIXCLS",
    "Recession probability (%)": "RECPROUSM156N",
    "UMich consumer sentiment": "UMCSENT",
}


def load_fred(series_id, start="2015-01-01"):
    import requests
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}&cosd={start}"
    r = requests.get(url, timeout=20, headers={"User-Agent": "Mozilla/5.0"})
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text))
    df.columns = ["date", "value"]
    df["date"] = pd.to_datetime(df["date"])
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    return df.dropna().set_index("date")["value"]


# --------------------------------------------------------------------------
# Return & risk analytics
# --------------------------------------------------------------------------
def to_returns(prices):
    return prices.pct_change().dropna(how="all")


def wealth(r):
    return (1 + r.fillna(0)).cumprod()


def drawdown(r):
    w = wealth(r)
    return w / w.cummax() - 1


def recovery_days(r):
    """Trading days from the max-drawdown trough back to the prior peak."""
    w = wealth(r)
    dd = w / w.cummax() - 1
    if dd.min() >= 0:
        return 0, True
    trough = dd.idxmin()
    peak_val = w.loc[:trough].max()
    after = w.loc[trough:]
    rec = after[after >= peak_val]
    if rec.empty:
        return int(len(after)), False
    return int(len(w.loc[trough:rec.index[0]]) - 1), True


def perf_metrics(r, b, rf=0.04, capital=10_000_000):
    """Full metric set required by the assignment (Phase 7)."""
    r, b = r.dropna(), b.dropna()
    idx = r.index.intersection(b.index)
    r, b = r.loc[idx], b.loc[idx]
    n = len(r)
    rf_d = rf / TD
    ann = r.mean() * TD
    cum = (1 + r).prod() - 1
    cagr = (1 + cum) ** (TD / n) - 1 if n > 0 else np.nan
    sd = r.std() * np.sqrt(TD)
    beta = np.cov(r, b)[0, 1] / np.var(b, ddof=1) if n > 2 else np.nan
    down = np.minimum(r - rf_d, 0)
    dd_dev = np.sqrt((down ** 2).mean()) * np.sqrt(TD)
    mdd = drawdown(r).min()
    b_ann = b.mean() * TD
    active = r - b
    te = active.std() * np.sqrt(TD)
    q05 = r.quantile(0.05)
    var95 = -q05
    es95 = -r[r <= q05].mean()
    rec, recovered = recovery_days(r)
    return {
        "Annualized return": ann,
        "CAGR": cagr,
        "Cumulative return": cum,
        "Std deviation": sd,
        "Variance": sd ** 2,
        "Beta": beta,
        "Downside deviation": dd_dev,
        "Max drawdown": mdd,
        "Sharpe ratio": (ann - rf) / sd if sd else np.nan,
        "Sortino ratio": (ann - rf) / dd_dev if dd_dev else np.nan,
        "Treynor ratio": (ann - rf) / beta if beta else np.nan,
        "Jensen's alpha": ann - (rf + beta * (b_ann - rf)),
        "Information ratio": active.mean() * TD / te if te else np.nan,
        "Tracking error": te,
        "Skewness": stats.skew(r),
        "Excess kurtosis": stats.kurtosis(r),
        "VaR 95% (1-day)": var95,
        "ES 95% (1-day)": es95,
        "VaR 95% (1-day, $)": var95 * capital,
        "ES 95% (1-day, $)": es95 * capital,
        "Recovery period (days)": rec if recovered else f"{rec}+ (not yet)",
    }


PCT_METRICS = {"Annualized return", "CAGR", "Cumulative return", "Std deviation",
               "Downside deviation", "Max drawdown", "Jensen's alpha",
               "Tracking error", "VaR 95% (1-day)", "ES 95% (1-day)", "Variance"}


# --------------------------------------------------------------------------
# Expected returns & covariance
# --------------------------------------------------------------------------
def shrink_cov(R, delta=0.3):
    """Shrink sample covariance toward a constant-correlation target."""
    S = R.cov().values * TD
    sd = np.sqrt(np.diag(S))
    corr = S / np.outer(sd, sd)
    n = len(sd)
    rbar = (corr.sum() - n) / (n * (n - 1)) if n > 1 else 0
    F = rbar * np.outer(sd, sd)
    np.fill_diagonal(F, sd ** 2)
    return pd.DataFrame(delta * F + (1 - delta) * S, index=R.columns, columns=R.columns)


def betas_vs(R, b):
    idx = R.index.intersection(b.index)
    bb = b.loc[idx]
    return R.loc[idx].apply(lambda s: np.cov(s, bb)[0, 1] / np.var(bb, ddof=1))


def expected_returns(R, b, rf, erp, method="Blend"):
    hist = R.mean() * TD
    capm = rf + betas_vs(R, b) * erp
    if method == "Historical mean":
        return hist
    if method == "CAPM (beta x ERP)":
        return capm
    return 0.5 * hist + 0.5 * capm


# --------------------------------------------------------------------------
# Constrained optimisation (long-only, stock cap, sector cap)
# --------------------------------------------------------------------------
def _cons(sectors, max_sector):
    sectors = list(sectors)
    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1}]
    for s in sorted(set(sectors)):
        idx = np.array([i for i, x in enumerate(sectors) if x == s])
        cons.append({"type": "ineq", "fun": lambda w, idx=idx: max_sector - w[idx].sum()})
    return cons


def feasible(sectors, max_w, max_sector):
    sectors = pd.Series(list(sectors))
    cap = sum(min(c * max_w, max_sector) for c in sectors.value_counts())
    return cap >= 1 - 1e-9


def project(target, sectors, max_w, max_sector):
    """Closest weights to `target` that satisfy the mandate."""
    n = len(target)
    target = np.asarray(target, float)
    res = minimize(lambda w: ((w - target) ** 2).sum(), np.full(n, 1 / n),
                   bounds=[(0, max_w)] * n, constraints=_cons(sectors, max_sector),
                   method="SLSQP", options={"maxiter": 500, "ftol": 1e-12})
    w = np.clip(res.x, 0, None)
    return w / w.sum()


def min_variance(cov, sectors, max_w, max_sector):
    n = len(cov)
    C = np.asarray(cov)
    x0 = project(np.full(n, 1 / n), sectors, max_w, max_sector)
    res = minimize(lambda w: w @ C @ w, x0, bounds=[(0, max_w)] * n,
                   constraints=_cons(sectors, max_sector), method="SLSQP",
                   options={"maxiter": 1000, "ftol": 1e-12})
    w = np.clip(res.x, 0, None)
    return w / w.sum()


def max_sharpe(mu, cov, rf, sectors, max_w, max_sector):
    n = len(cov)
    C, m = np.asarray(cov), np.asarray(mu)
    x0 = project(np.full(n, 1 / n), sectors, max_w, max_sector)

    def neg(w):
        v = np.sqrt(w @ C @ w)
        return -(w @ m - rf) / v
    best = None
    for start in [x0, project(np.maximum(m, 0) + 1e-6, sectors, max_w, max_sector)]:
        res = minimize(neg, start, bounds=[(0, max_w)] * n,
                       constraints=_cons(sectors, max_sector), method="SLSQP",
                       options={"maxiter": 1000, "ftol": 1e-12})
        if best is None or res.fun < best.fun:
            best = res
    w = np.clip(best.x, 0, None)
    return w / w.sum()


def max_return(mu, sectors, max_w, max_sector):
    n = len(mu)
    m = np.asarray(mu)
    res = minimize(lambda w: -(w @ m), np.full(n, 1 / n), bounds=[(0, max_w)] * n,
                   constraints=_cons(sectors, max_sector), method="SLSQP")
    return np.clip(res.x, 0, None)


def efficient_frontier(mu, cov, sectors, max_w, max_sector, points=30):
    C, m = np.asarray(cov), np.asarray(mu)
    w_min = min_variance(cov, sectors, max_w, max_sector)
    r_lo, r_hi = w_min @ m, max_return(mu, sectors, max_w, max_sector) @ m
    out = []
    x0 = w_min
    for tgt in np.linspace(r_lo, r_hi, points):
        cons = _cons(sectors, max_sector) + [{"type": "eq", "fun": lambda w, t=tgt: w @ m - t}]
        res = minimize(lambda w: w @ C @ w, x0, bounds=[(0, max_w)] * len(m),
                       constraints=cons, method="SLSQP", options={"maxiter": 500})
        if res.success:
            x0 = res.x
            out.append((np.sqrt(res.x @ C @ res.x), res.x @ m))
    return pd.DataFrame(out, columns=["vol", "ret"])


def random_portfolios(mu, cov, sectors, max_w, max_sector, n=3000, seed=7):
    rng = np.random.default_rng(seed)
    k = len(mu)
    W = rng.dirichlet(np.ones(k) * 0.7, n)
    sec = np.array(list(sectors))
    ok = (W <= max_w + 1e-9).all(1)
    for s in set(sec):
        ok &= W[:, sec == s].sum(1) <= max_sector + 1e-9
    W = W[ok]
    C, m = np.asarray(cov), np.asarray(mu)
    vol = np.sqrt(np.einsum("ij,jk,ik->i", W, C, W))
    ret = W @ m
    return pd.DataFrame({"vol": vol, "ret": ret})


def research_weights(scores, sectors, max_w, max_sector):
    s = np.maximum(np.asarray(scores, float), 0) + 1e-9
    return project(s / s.sum(), sectors, max_w, max_sector)


# --------------------------------------------------------------------------
# Technical analysis
# --------------------------------------------------------------------------
def rsi(p, n=14):
    d = p.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)


def macd(p, fast=12, slow=26, sig=9):
    line = p.ewm(span=fast, adjust=False).mean() - p.ewm(span=slow, adjust=False).mean()
    signal = line.ewm(span=sig, adjust=False).mean()
    return line, signal, line - signal


def technical_summary(p, bench):
    p = p.dropna()
    last = p.iloc[-1]
    sma50, sma200 = p.rolling(50).mean().iloc[-1], p.rolling(200).mean().iloc[-1]
    r = rsi(p).iloc[-1]
    _, _, hist = macd(p)
    b = bench.reindex(p.index).ffill()
    rs = (p / p.iloc[-min(len(p), 126)]) / (b / b.iloc[-min(len(b), 126)])
    win = p.iloc[-63:]
    support, resistance = win.min(), win.max()
    score = 0
    score += 1 if last > sma200 else -1
    score += 1 if sma50 > sma200 else -1
    score += 1 if hist.iloc[-1] > 0 else -1
    score += 1 if rs.iloc[-1] > 1 else -1
    stance = "Supportive" if score >= 2 else ("Weak" if score <= -2 else "Neutral")
    stretched = (r > 70) or (last / sma200 - 1 > 0.20)
    return {
        "Last price": last, "50-day MA": sma50, "200-day MA": sma200,
        "Price vs 200-day MA": last / sma200 - 1, "RSI(14)": r,
        "MACD histogram": hist.iloc[-1], "6M relative strength vs benchmark": rs.iloc[-1] - 1,
        "Support (3M low)": support, "Resistance (3M high)": resistance,
        "Drawdown from peak": last / p.max() - 1, "Technical stance": stance,
        "Entry": "Stretched - consider staging entry" if stretched else
                 ("Oversold / potential entry" if r < 30 else "Reasonable"),
    }


# --------------------------------------------------------------------------
# Valuation
# --------------------------------------------------------------------------
def gordon_value(fcf0, wacc, g):
    """Illustrative perpetual FCF model from the brief: V = FCF0(1+g)/(WACC-g)."""
    return fcf0 * (1 + g) / (wacc - g) if wacc > g else np.nan


def wacc_from(info_row, rf, erp, beta=None, kd_spread=0.015, tax=0.21):
    beta = beta if beta is not None and np.isfinite(beta) else (info_row.get("beta") or 1.0)
    ke = rf + beta * erp
    E = info_row.get("marketCap") or np.nan
    D = info_row.get("totalDebt") or 0.0
    if not np.isfinite(E) or E <= 0:
        return ke, ke
    wacc = E / (E + D) * ke + D / (E + D) * (rf + kd_spread) * (1 - tax)
    return wacc, ke


def dcf_two_stage(fcf0_ps, g1, years, g_term, wacc, net_debt_ps=0.0):
    """Two-stage FCF DCF per share. Explicit-growth stage then Gordon terminal."""
    if not np.isfinite(fcf0_ps) or wacc <= g_term:
        return np.nan
    pv, f = 0.0, fcf0_ps
    for t in range(1, years + 1):
        f *= 1 + g1
        pv += f / (1 + wacc) ** t
    tv = f * (1 + g_term) / (wacc - g_term)
    pv += tv / (1 + wacc) ** years
    return pv - net_debt_ps


def default_assumptions(t, info, rf, erp, sector_pe, sector_ev):
    row = info.loc[t].to_dict()
    wacc, ke = wacc_from(row, rf, erp)
    g_raw = np.nanmean([row.get("revenueGrowth") or np.nan, row.get("earningsGrowth") or np.nan])
    g1 = float(np.clip(g_raw if np.isfinite(g_raw) else 0.06, 0.02, 0.20))
    return {
        "wacc": round(float(wacc), 4), "ke": round(float(ke), 4), "g1": round(g1, 3),
        "years": 5, "g_term": 0.03,
        "pe_mult": float(sector_pe.get(row.get("gics_sector"), np.nan)),
        "ev_mult": float(sector_ev.get(row.get("gics_sector"), np.nan)),
    }


def value_stock(t, info, a):
    """Apply every relevant method; return per-method values and the blended fair value."""
    row = info.loc[t]
    sh = row.get("sharesOutstanding")
    price = row.get("currentPrice")
    sector = row.get("gics_sector")
    out = {}
    net_debt_ps = ((row.get("totalDebt") or 0) - (row.get("totalCash") or 0)) / sh if sh else 0
    if sector not in FINANCIAL_SECTORS and sh and np.isfinite(row.get("freeCashflow") or np.nan):
        fcf_ps = row["freeCashflow"] / sh
        if fcf_ps > 0:
            out["DCF (2-stage FCF)"] = dcf_two_stage(fcf_ps, a["g1"], a["years"], a["g_term"],
                                                     a["wacc"], net_debt_ps)
    eps = row.get("forwardEps") if np.isfinite(row.get("forwardEps") or np.nan) else row.get("trailingEps")
    if np.isfinite(eps or np.nan) and eps > 0 and np.isfinite(a["pe_mult"]):
        out["Relative P/E (sector median)"] = eps * a["pe_mult"]
    if sector not in FINANCIAL_SECTORS and sh and np.isfinite(row.get("ebitda") or np.nan) \
            and row["ebitda"] > 0 and np.isfinite(a["ev_mult"]):
        out["EV/EBITDA (sector median)"] = (row["ebitda"] * a["ev_mult"]) / sh - net_debt_ps
    dps = row.get("dividendRate")
    if np.isfinite(dps or np.nan) and dps > 0:
        roe = row.get("returnOnEquity") or 0.10
        payout = row.get("payoutRatio") if np.isfinite(row.get("payoutRatio") or np.nan) else 0.5
        g_d = float(np.clip(roe * (1 - min(payout, 1)), 0.0, min(0.06, a["ke"] - 0.01)))
        if a["ke"] > g_d:
            out["DDM (Gordon)"] = dps * (1 + g_d) / (a["ke"] - g_d)
    bv = row.get("bookValue")
    if sector in FINANCIAL_SECTORS and np.isfinite(bv or np.nan) and bv > 0:
        roe = row.get("returnOnEquity") or 0.10
        g = a["g_term"]
        if a["ke"] > g:
            out["Justified P/B (ROE-g)/(ke-g)"] = bv * max(roe - g, 0) / (a["ke"] - g)
    vals = {k: v for k, v in out.items() if np.isfinite(v) and v > 0}
    # trim extreme model outputs (> 3x or < 0.25x price) from the blend, but report them
    blend_vals = [v for v in vals.values() if price and 0.25 * price <= v <= 3 * price]
    fair = float(np.median(blend_vals)) if blend_vals else np.nan
    up = fair / price - 1 if price and np.isfinite(fair) else np.nan
    concl = ("Undervalued" if up > 0.15 else "Overvalued" if up < -0.15 else "Fairly valued") \
        if np.isfinite(up) else "n/a"
    return {"methods": vals, "fair": fair, "price": price, "upside": up, "conclusion": concl,
            "n_methods": len(vals)}


# --------------------------------------------------------------------------
# Stress testing
# --------------------------------------------------------------------------
def weekly(prices):
    return prices.resample("W-FRI").last()


def factor_sensitivities(stock_px, bench_px, factor_px):
    """Univariate weekly OLS betas of each stock to each risk factor.

    factor_px: DataFrame of levels: 'Market', 'XLK', 'XLF', 'Oil', '10Y yield'.
    Yields enter as weekly change in percentage points; everything else as return.
    """
    sw = weekly(stock_px).pct_change()
    fw = pd.DataFrame(index=sw.index)
    fw["Market"] = weekly(bench_px).pct_change()
    for c in factor_px.columns:
        lvl = weekly(factor_px[c])
        fw[c] = lvl.diff() if "yield" in c.lower() else lvl.pct_change()
    out = {}
    for t in sw.columns:
        row = {}
        for f in fw.columns:
            d = pd.concat([sw[t], fw[f]], axis=1).dropna()
            if len(d) > 30 and d.iloc[:, 1].var() > 0:
                row[f] = np.cov(d.iloc[:, 0], d.iloc[:, 1])[0, 1] / d.iloc[:, 1].var()
            else:
                row[f] = np.nan
        out[t] = row
    return pd.DataFrame(out).T


def scenario_impacts(sens, pe, shocks, combo):
    """Stock-level price impacts (fractions) for each mandatory scenario."""
    s = sens.fillna(0)
    pe = pe.reindex(s.index)
    pe_rel = (pe / pe.median()).clip(0.5, 1.75).fillna(1.0)
    imp = pd.DataFrame(index=s.index)
    imp["Global recession"] = s["Market"] * shocks["mkt"]
    imp["Interest rate shock"] = s["10Y yield"] * shocks["rate_pp"]
    imp["Technology correction"] = s["XLK"] * shocks["tech"]
    imp["Financial crisis"] = s["XLF"] * shocks["fin"]
    imp["Inflation shock"] = (s["10Y yield"] * shocks["infl_pp"] * shocks["infl_pass"]
                              + s["Oil"] * shocks["infl_oil"] + s["Market"] * shocks["infl_mkt"])
    imp["Energy crisis"] = s["Oil"] * shocks["oil"]
    imp["Earnings recession"] = s["Market"].clip(lower=0.3) * shocks["eps"]
    imp["Valuation compression"] = pe_rel * shocks["pe"]
    imp = imp.clip(-0.95, 1.0)
    if combo:
        imp["Combined crisis"] = (1 + imp[combo]).prod(axis=1) - 1
    return imp.clip(-0.95, 1.0)


def stressed_var(cov_d, w, rho=0.85, vol_mult=1.5, horizon=21, z=1.645):
    C = np.asarray(cov_d)
    sd = np.sqrt(np.diag(C))
    base = z * np.sqrt(w @ C @ w * horizon)
    corr = np.full_like(C, rho)
    np.fill_diagonal(corr, 1)
    sd2 = sd * vol_mult
    C2 = corr * np.outer(sd2, sd2)
    stressed = z * np.sqrt(w @ C2 @ w * horizon)
    corr_only = z * np.sqrt(w @ (corr * np.outer(sd, sd)) @ w * horizon)
    return base, corr_only, stressed


HIST_EPISODES = {
    "2008 Global Financial Crisis": ("2007-10-09", "2009-03-09"),
    "2018 Q4 sell-off": ("2018-09-20", "2018-12-24"),
    "2020 COVID-19 crash": ("2020-02-19", "2020-03-23"),
    "2022 inflation & tightening": ("2022-01-03", "2022-10-12"),
}


def proxied_returns(long_px, holdings, sectors, bench_col):
    """Daily returns where each stock's missing history is filled by its sector ETF
    (then the benchmark). Returns (returns, proxy_flags)."""
    R = long_px.pct_change()
    out, flags = pd.DataFrame(index=R.index), {}
    for t, sec in zip(holdings, sectors):
        etf = SECTOR_ETF.get(sec)
        s = R[t] if t in R else pd.Series(np.nan, index=R.index)
        first = s.first_valid_index()
        proxy = R[etf] if etf in R else R[bench_col]
        proxy = proxy.fillna(R[bench_col])
        filled = s.copy()
        filled[filled.isna()] = proxy[filled.isna()]
        if first is not None:
            filled.loc[first:] = s.loc[first:]
        out[t] = filled
        flags[t] = first
    return out, flags


def episode_table(Rp, holdings, weights, bench_r, flags):
    rows = []
    for name, (a, b) in HIST_EPISODES.items():
        seg = Rp.loc[a:b]
        bseg = bench_r.loc[a:b]
        if len(seg) < 5:
            continue
        pr = seg[holdings].fillna(0) @ weights
        proxied = [t for t in holdings if flags.get(t) is None or flags[t] > pd.Timestamp(a)]
        rows.append({
            "Episode": name, "Window": f"{a} to {b}",
            "Portfolio return": (1 + pr).prod() - 1,
            "Benchmark return": (1 + bseg).prod() - 1,
            "Portfolio max drawdown": drawdown(pr).min(),
            "Loss on $10m": ((1 + pr).prod() - 1) * 10_000_000,
            "Sector proxies used": ", ".join(proxied) if proxied else "none",
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Backtesting with drift, rebalancing and costs
# --------------------------------------------------------------------------
REB_RULE = {"Monthly": "ME", "Quarterly": "QE", "Semi-annual": "6ME",
            "Annual": "YE", "Buy & hold": None}


def simulate(R, w_target, freq="Quarterly", cost_bps=10, capital=10_000_000):
    R = R.fillna(0)
    c = cost_bps / 1e4
    rule = REB_RULE.get(freq)
    if rule:
        # last trading day of each calendar period
        reb_days = set(R.groupby(pd.Grouper(freq=rule)).tail(1).index)
    else:
        reb_days = set()
    w = np.asarray(w_target, float).copy()
    val = capital * (1 - c)  # initial purchase cost
    vals, turnover_total, costs = [], 0.0, capital * c
    for d, row in zip(R.index, R.values):
        gross = w * (1 + row)
        port = gross.sum()
        val *= port
        w = gross / port
        if d in reb_days:
            to = np.abs(w - w_target).sum()
            turnover_total += to
            costs += val * to * c
            val *= 1 - to * c
            w = np.asarray(w_target, float).copy()
        vals.append(val)
    v = pd.Series(vals, index=R.index)
    r = v.pct_change()
    r.iloc[0] = v.iloc[0] / capital - 1
    return r, {"Turnover (sum)": turnover_total, "Transaction costs ($)": costs,
               "Ending value ($)": v.iloc[-1]}
