"""
Institutional Equity Portfolio Dashboard
Group Assignment - Equity Analysis & Portfolio Management (USD 10m mandate)

Run:  streamlit run app.py
"""
from __future__ import annotations

import io
from datetime import date, timedelta

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import content as C
import engine as E

st.set_page_config(page_title="Equity Portfolio Dashboard", page_icon="📈", layout="wide")

CAPITAL = 10_000_000
NAVY, TEAL, GOLD, SLATE, RED, GREEN = "#0B2545", "#13A89E", "#D4A017", "#8DA9C4", "#C0392B", "#2E8B57"
PCOL = {"A - Equal weight": "#7F8C8D", "B - Research-driven": "#1F4E79",
        "C - Min variance": TEAL, "D - Max Sharpe": GOLD, "Benchmark": "#222222"}
PORTS = list(PCOL)[:4]

st.markdown(f"""
<style>
.block-container {{padding-top: 1.6rem; padding-bottom: 2rem; max-width: 1400px;}}
h1, h2, h3 {{color: {NAVY}; font-weight: 650;}}
[data-testid="stMetric"] {{background: #F5F8FB; border: 1px solid #E1E8EF;
    border-left: 4px solid {TEAL}; padding: 10px 14px; border-radius: 6px;}}
[data-testid="stMetricLabel"] p {{font-size: 0.8rem; color: #5A6B7B;}}
.phase {{color:{TEAL}; font-size:0.8rem; font-weight:700; letter-spacing:.08em; text-transform:uppercase;}}
.critical {{background:#FFF8E6; border-left:4px solid {GOLD}; padding:10px 14px; border-radius:4px; margin:8px 0 14px;}}
.note {{color:#5A6B7B; font-size:0.85rem;}}
section[data-testid="stSidebar"] {{background:#F3F6F9;}}
</style>""", unsafe_allow_html=True)

TEMPLATE = go.layout.Template(layout=dict(
    font=dict(family="Inter, Segoe UI, Arial", size=12, color="#1F2D3D"),
    colorway=[NAVY, TEAL, GOLD, SLATE, RED, "#6C5B7B", GREEN, "#E67E22", "#34495E", "#16A085"],
    plot_bgcolor="white", paper_bgcolor="white",
    xaxis=dict(gridcolor="#EEF2F6", zeroline=False), yaxis=dict(gridcolor="#EEF2F6", zeroline=False),
    margin=dict(l=40, r=20, t=50, b=40), legend=dict(orientation="h", y=-0.18),
))


def chart(fig, h=420):
    fig.update_layout(template=TEMPLATE, height=h)
    st.plotly_chart(fig, width="stretch")


def header(num, title, marks, question=None):
    st.markdown(f'<div class="phase">Phase {num} · {marks} marks</div>' if num else "",
                unsafe_allow_html=True)
    st.title(title)
    if question:
        st.markdown(f'<div class="critical"><b>Critical question:</b> {question}</div>',
                    unsafe_allow_html=True)


def table(df, pct=(), money=(), num=(), dec=2, height=None):
    fmt = {}
    for c in df.columns:
        if c in pct:
            fmt[c] = "{:.1%}"
        elif c in money:
            fmt[c] = "${:,.0f}"
        elif c in num:
            fmt[c] = "{:,.%df}" % dec
    sty = df.style.format(fmt, na_rep="–")
    kw = {"height": height} if height else {}
    st.dataframe(sty, width="stretch", **kw)


def _cl(v, lo, hi):
    return float(min(max(v, lo), hi))


def pct(x, d=1):
    return "–" if x is None or not np.isfinite(x) else f"{x:.{d}%}"


# ==========================================================================
# Cached data access
# ==========================================================================
@st.cache_data(ttl=6 * 3600, show_spinner="Downloading dividend-adjusted prices from Yahoo Finance…")
def c_prices(tickers: tuple, start: str):
    return E.load_prices(list(tickers), start)


@st.cache_data(ttl=24 * 3600, show_spinner="Downloading company fundamentals (first run takes ~1 min)…")
def c_info(tickers: tuple):
    return E.load_info(list(tickers))


@st.cache_data(ttl=24 * 3600, show_spinner="Loading financial statements…")
def c_statements(t):
    return E.load_statements(t)


@st.cache_data(ttl=12 * 3600, show_spinner=False)
def c_fred(sid, start="2015-01-01"):
    try:
        return E.load_fred(sid, start)
    except Exception:
        return pd.Series(dtype=float)


@st.cache_data(show_spinner=False)
def c_frontier(mu, cov, sectors, max_w, max_s):
    mu, cov = np.array(mu), np.array(cov)
    return (E.efficient_frontier(mu, cov, sectors, max_w, max_s),
            E.random_portfolios(mu, cov, sectors, max_w, max_s))


# ==========================================================================
# Sidebar - global settings
# ==========================================================================
ss = st.session_state
ss.setdefault("conviction", dict(C.CONVICTION))
ss.setdefault("theses", {k: list(v) for k, v in C.THESES.items()})
ss.setdefault("val_over", {})
ss.setdefault("sector_scores", C.SECTOR_SCORES.copy())
ss.setdefault("scenarios", C.MACRO_SCENARIOS.copy())

PAGES = ["Overview", "1 · Mandate & IPS", "2 · Macro outlook", "3 · Sector analysis",
         "4 · Stock screening", "5 · Company research", "6 · Valuation",
         "7 · Portfolio construction", "8 · Risk & stress testing", "9 · Backtesting",
         "10 · Investment committee", "Data, methods & export"]

with st.sidebar:
    st.markdown(f"<h3 style='margin-bottom:0'>USD 10m Equity Mandate</h3>"
                f"<span class='note'>Institutional portfolio dashboard</span>", unsafe_allow_html=True)
    page = st.radio("Navigate", PAGES, label_visibility="collapsed")
    st.divider()
    st.markdown("**Portfolio settings**")
    custom = st.text_input("Add custom US tickers (comma-separated)", "")
    custom_t = tuple(sorted({x.strip().upper() for x in custom.split(",") if x.strip()}))
    options = sorted(set(E.UNIVERSE) | set(custom_t))
    holdings = st.multiselect("Final holdings (10–15)", options, default=E.DEFAULT_HOLDINGS)
    years = st.select_slider("Price history (years)", [3, 5, 7, 10], value=5)
    rf_live = c_fred("DTB3", "2024-01-01")
    rf_default = float(rf_live.iloc[-1]) if len(rf_live) else 4.0
    rf = st.number_input("Risk-free rate % (3M T-bill)", 0.0, 10.0, round(rf_default, 2), 0.05,
                         help="Defaults to the latest FRED 3-month T-bill (DTB3) when reachable.") / 100
    erp = st.number_input("Equity risk premium %", 2.0, 9.0, 5.0, 0.25) / 100
    mu_method = st.selectbox("Expected-return estimate", ["Blend", "Historical mean", "CAPM (beta x ERP)"],
                             help="Blend = 50% historical mean + 50% CAPM. Reduces estimation error.")
    shrink = st.slider("Covariance shrinkage", 0.0, 1.0, 0.3, 0.05,
                       help="Shrink sample covariance toward constant correlation (stabilises optimisers).")
    max_w = st.slider("Max single-stock weight", 0.05, 0.30, 0.15, 0.01)
    max_s = st.slider("Max sector weight", 0.15, 0.50, 0.30, 0.01)
    st.caption("Mandate limits: 15% per stock, 30% per sector, long-only, no leverage.")

if not (10 <= len(holdings) <= 15):
    st.warning(f"The mandate requires 10–15 stocks — you have selected {len(holdings)}.")
    if len(holdings) < 2:
        st.stop()

START = (date.today() - timedelta(days=int(365.25 * years) + 10)).isoformat()
EXTRA = ["^SP500TR", "SPY", *E.SECTOR_ETF.values(), *E.FACTOR_TICKERS.values()]
ALL_T = tuple(sorted(set(E.UNIVERSE) | set(custom_t) | set(holdings) | set(EXTRA)))

try:
    PX, VOL = c_prices(ALL_T, START)
except Exception as ex:  # network failure
    st.error(f"Could not download prices from Yahoo Finance: {ex}. Check your internet connection and refresh.")
    st.stop()

BENCH = "^SP500TR" if "^SP500TR" in PX and PX["^SP500TR"].notna().sum() > 200 else "SPY"
bench_px = PX[BENCH].dropna()
missing = [t for t in holdings if t not in PX or PX[t].notna().sum() < 250]
if missing:
    st.warning(f"Insufficient price history for: {', '.join(missing)} — excluded from analytics.")
H = [t for t in holdings if t not in missing]
INFO = c_info(tuple(sorted(set(E.UNIVERSE) | set(custom_t) | set(H))))
SECT = [INFO.loc[t, "gics_sector"] if t in INFO.index and isinstance(INFO.loc[t, "gics_sector"], str)
        else E.UNIVERSE.get(t, "Other") for t in H]
SECMAP = dict(zip(H, SECT))

hpx = PX[H].loc[bench_px.index[0]:].dropna()
R = E.to_returns(hpx)
b = E.to_returns(bench_px).reindex(R.index).fillna(0)


# ==========================================================================
# Core computations (shared across pages)
# ==========================================================================
def sector_medians():
    df = INFO.copy()
    pe = df["forwardPE"].where(df["forwardPE"].between(1, 120)).fillna(
        df["trailingPE"].where(df["trailingPE"].between(1, 120)))
    ev = df["enterpriseToEbitda"].where(df["enterpriseToEbitda"].between(1, 80))
    return pe.groupby(df["gics_sector"]).median().to_dict(), ev.groupby(df["gics_sector"]).median().to_dict()


SEC_PE, SEC_EV = sector_medians()


def assumptions(t):
    base = E.default_assumptions(t, INFO, rf, erp, SEC_PE, SEC_EV)
    base.update(ss.val_over.get(t, {}))
    return base


def valuations():
    rows, detail = [], {}
    for t in H:
        if t not in INFO.index:
            continue
        v = E.value_stock(t, INFO, assumptions(t))
        detail[t] = v
        rows.append({"Ticker": t, "Sector": SECMAP[t], "Price": v["price"],
                     **{k: v["methods"].get(k) for k in [
                         "DCF (2-stage FCF)", "Relative P/E (sector median)", "EV/EBITDA (sector median)",
                         "DDM (Gordon)", "Justified P/B (ROE-g)/(ke-g)"]},
                     "Fair value (median)": v["fair"], "Upside": v["upside"],
                     "Methods used": v["n_methods"], "Conclusion": v["conclusion"]})
    return pd.DataFrame(rows).set_index("Ticker"), detail


VAL, VAL_DETAIL = valuations()
MU = E.expected_returns(R, b, rf, erp, mu_method)
COV = E.shrink_cov(R, shrink)
VOLS = R.std() * np.sqrt(E.TD)


def research_scores():
    z = lambda s: ((s - s.mean()) / (s.std() if s.std() > 0 else 1)).fillna(0)
    up = VAL["Upside"].reindex(H).fillna(0).clip(-0.5, 0.8)
    conv = pd.Series({t: ss.conviction.get(t, 3) for t in H}, dtype=float)
    roe = INFO["returnOnEquity"].reindex(H).fillna(INFO["returnOnEquity"].median()).clip(-0.2, 1.0)
    score = 0.35 * z(up) + 0.30 * z(conv) + 0.20 * z(roe) + 0.15 * z(-VOLS.reindex(H))
    return (1 + 0.5 * score).clip(lower=0.1), pd.DataFrame(
        {"Valuation upside": up, "Conviction (1-5)": conv, "ROE": roe, "Volatility": VOLS.reindex(H),
         "Composite score": score})


def build_weights():
    if not E.feasible(SECT, max_w, max_s):
        st.error("Constraints are infeasible for this selection (too few stocks or sectors for the caps). "
                 "Add holdings from other sectors.")
        st.stop()
    raw, _ = research_scores()
    W = pd.DataFrame(index=H)
    W["A - Equal weight"] = E.project(np.full(len(H), 1 / len(H)), SECT, max_w, max_s)
    W["B - Research-driven"] = E.research_weights(raw.values, SECT, max_w, max_s)
    W["C - Min variance"] = E.min_variance(COV.values, SECT, max_w, max_s)
    W["D - Max Sharpe"] = E.max_sharpe(MU.values, COV.values, rf, SECT, max_w, max_s)
    return W.round(6)


W = build_weights()
PR = pd.DataFrame({p: R @ W[p].values for p in PORTS})
PR["Benchmark"] = b


def metrics_table(rets, bench):
    m = {c: E.perf_metrics(rets[c], bench, rf, CAPITAL) for c in rets}
    return pd.DataFrame(m)


def fmt_metrics(M):
    out = M.copy().astype(object)
    for r in out.index:
        for c in out.columns:
            v = M.loc[r, c]
            if isinstance(v, str):
                continue
            if r in E.PCT_METRICS:
                out.loc[r, c] = f"{v:.2%}" if r != "Variance" else f"{v:.4f}"
            elif "$" in r:
                out.loc[r, c] = f"${v:,.0f}"
            elif "days" in r:
                out.loc[r, c] = f"{int(v)}"
            else:
                out.loc[r, c] = f"{v:.2f}"
    return out


METRICS = metrics_table(PR, b)


def factor_px():
    f = pd.DataFrame({"XLK": PX.get("XLK"), "XLF": PX.get("XLF"), "Oil": PX.get("USO"),
                      "10Y yield": PX.get("^TNX")})
    return f.loc[hpx.index[0]:]


# ==========================================================================
# PAGES
# ==========================================================================
def page_overview():
    st.markdown('<div class="phase">Investment challenge</div>', unsafe_allow_html=True)
    st.title("Institutional Equity Portfolio — USD 10m")
    st.markdown(f"Diversified US equity portfolio · 3–5 year horizon · benchmark **S&P 500 Total Return** "
                f"(`{BENCH}`) · data through **{R.index[-1]:%d %b %Y}**")
    rec = "B - Research-driven"
    m = METRICS[rec]
    c = st.columns(6)
    c[0].metric("Capital", "$10.0m")
    c[1].metric("Holdings", f"{len(H)}", f"{len(set(SECT))} sectors")
    c[2].metric("CAGR (B, hist.)", pct(m["CAGR"]), f"{m['CAGR'] - METRICS['Benchmark']['CAGR']:+.1%} vs bench")
    c[3].metric("Volatility (B)", pct(m["Std deviation"]))
    c[4].metric("Sharpe (B)", f"{m['Sharpe ratio']:.2f}", f"bench {METRICS['Benchmark']['Sharpe ratio']:.2f}")
    c[5].metric("Max drawdown (B)", pct(m["Max drawdown"]))

    l, r = st.columns([1.25, 1])
    with l:
        wealth = (1 + PR).cumprod() * CAPITAL
        fig = go.Figure()
        for col in PR.columns:
            fig.add_trace(go.Scatter(x=wealth.index, y=wealth[col], name=col, line=dict(
                color=PCOL[col], width=2.4 if col == rec else 1.4, dash="dash" if col == "Benchmark" else None)))
        fig.update_layout(title="Growth of $10m — four candidate portfolios vs S&P 500 TR",
                          yaxis_tickprefix="$", yaxis_tickformat=",.0f")
        chart(fig, 400)
    with r:
        d = W[rec].sort_values(ascending=True)
        fig = go.Figure(go.Bar(x=d.values, y=d.index, orientation="h", marker_color=NAVY,
                               text=[f"{v:.1%}  ${v * CAPITAL / 1e6:.2f}m" for v in d.values],
                               textposition="outside"))
        fig.update_layout(title="Portfolio B allocation", xaxis_tickformat=".0%",
                          xaxis_range=[0, d.max() * 1.45])
        chart(fig, 400)

    st.subheader("End-to-end investment process")
    steps = ["Mandate", "Macro", "Sectors", "Screening", "Company research", "Valuation",
             "Construction", "Optimisation", "Risk & stress", "Committee"]
    cols = st.columns(10)
    for i, (cc, s) in enumerate(zip(cols, steps), 1):
        cc.markdown(f"<div style='text-align:center;background:{NAVY if i % 2 else '#1F4E79'};color:white;"
                    f"padding:10px 4px;border-radius:6px;font-size:.8rem'><b>{i:02d}</b><br>{s}</div>",
                    unsafe_allow_html=True)
    st.caption("Use the sidebar to move through each phase. All analytics update live when you change "
               "holdings, history length or assumptions.")


def page_ips():
    header(1, "Investment Mandate & Investment Policy Statement", 5,
           "How will your investment philosophy protect the client's capital while pursuing long-term growth?")
    l, r = st.columns([1, 1])
    with l:
        st.subheader("Mandate constraints")
        ips = pd.DataFrame({"Requirement": [
            "USD 10,000,000", "3–5 years", "US-listed equities", "10–15", "Moderate to moderately aggressive",
            "Risk-adjusted capital appreciation", "S&P 500 Total Return Index", "Not permitted", "Not permitted",
            f"{max_w:.0%}", f"{max_s:.0%}"]}, index=[
            "Initial capital", "Investment horizon", "Investment universe", "Number of stocks", "Risk tolerance",
            "Investment objective", "Benchmark", "Short selling", "Leverage",
            "Max individual stock exposure", "Max sector exposure"])
        st.dataframe(ips, width="stretch")
        st.subheader("Compliance check (Portfolio B)")
        sec_w = W["B - Research-driven"].groupby(SECMAP).sum()
        checks = pd.DataFrame({
            "Rule": ["Holdings 10–15", f"Max stock ≤ {max_w:.0%}", f"Max sector ≤ {max_s:.0%}",
                     "Long-only", "Fully invested (no leverage)"],
            "Actual": [str(len(H)), f"{W['B - Research-driven'].max():.1%}", f"{sec_w.max():.1%} ({sec_w.idxmax()})",
                       f"min {W['B - Research-driven'].min():.1%}", f"{W['B - Research-driven'].sum():.0%}"],
            "Status": ["✅" if 10 <= len(H) <= 15 else "❌",
                       "✅" if W["B - Research-driven"].max() <= max_w + 1e-4 else "❌",
                       "✅" if sec_w.max() <= max_s + 1e-4 else "❌",
                       "✅" if W["B - Research-driven"].min() >= -1e-6 else "❌", "✅"]})
        st.dataframe(checks, hide_index=True, width="stretch")
    with r:
        st.subheader("Investment Policy Statement")
        ss.setdefault("ips_text", {
            "Investment philosophy": "Quality-at-a-reasonable-price, combining top-down sector views with bottom-up fundamental research. We favour companies with durable competitive advantages, high returns on capital, strong free cash flow and sound balance sheets, bought when valuation offers a margin of safety.",
            "Return objective": f"Outperform the S&P 500 Total Return Index by 1–2% p.a. net of costs over a full cycle, targeting roughly {(rf + erp + 0.01):.0%} p.a. nominal (risk-free + equity premium + active return).",
            "Risk tolerance": "Moderate to moderately aggressive: target volatility close to the benchmark (±3pp), tracking error ≤ 8%, committee review at a 10% drawdown and de-risking toward the minimum-variance mix at 15%.",
            "Liquidity requirements": "Low cash need over 3–5 years. Only large, liquid US stocks so the full portfolio can be liquidated within a few trading days. Up to 2% may be held in cash for rebalancing.",
            "Constraints": "Long-only, no leverage, no derivatives; 10–15 holdings; ≤15% per stock; ≤30% per sector; US-listed equities only.",
            "Rebalancing policy": "Calendar rebalancing quarterly plus threshold rebalancing whenever a stock drifts ±3pp from target or breaches a hard limit. Full research review semi-annually.",
            "Capital protection": "Diversification across ≥6 sectors, valuation discipline (avoid paying above fair value), a defensive sleeve (staples, health care, utilities, energy), stress-tested loss limits and written thesis-invalidation triggers for every holding.",
        })
        for k in list(ss.ips_text):
            ss.ips_text[k] = st.text_area(k, ss.ips_text[k], height=90, key=f"ips_{k}")


def page_macro():
    header(2, "Macroeconomic & Financial Market Analysis", 10,
           "If your macroeconomic outlook is incorrect, how vulnerable will your portfolio be?")
    st.caption("Live data from FRED (Federal Reserve Bank of St. Louis), with BLS and Yahoo Finance as back-up "
               "sources for some series. Values update each time the app is run.")
    data = {k: c_fred(sid) for k, sid in E.FRED_SERIES.items()}
    if all(len(v) == 0 for v in data.values()):
        st.error("FRED could not be reached from the server, and no back-up source answered. Add a free FRED API key "
                 "as the secret FRED_API_KEY in the app settings. Details: " + "; ".join(list(E.FRED_ERRORS.values())[:1]))
    # derived series
    yoy = lambda s: (s / s.shift(12) - 1) * 100 if len(s) else s
    derived = {
        "Real GDP growth (q/q SAAR, %)": data["Real GDP growth (q/q SAAR, %)"],
        "CPI inflation (y/y, %)": yoy(data["CPI (index)"]),
        "Core PCE inflation (y/y, %)": yoy(data["Core PCE (index)"]),
        "5Y breakeven inflation (%)": data["5Y breakeven inflation (%)"],
        "Fed funds rate (%)": data["Fed funds rate (%)"],
        "10Y Treasury yield (%)": data["10Y Treasury yield (%)"],
        "Unemployment rate (%)": data["Unemployment rate (%)"],
        "Payroll change (m/m, 000s)": data["Nonfarm payrolls (000s)"].diff(),
        "Wage growth (y/y, %)": yoy(data["Avg hourly earnings ($)"]),
        "10Y-2Y Treasury spread (pp)": data["10Y-2Y Treasury spread (pp)"],
        "HY credit spread (pp)": data["HY credit spread (pp)"],
        "VIX": data["VIX"],
        "Recession probability (%)": data["Recession probability (%)"],
        "UMich consumer sentiment": data["UMich consumer sentiment"],
    }
    last = {k: (v.dropna().iloc[-1], v.dropna().index[-1]) if len(v.dropna()) else (np.nan, None)
            for k, v in derived.items()}

    groups = [("Economic growth", ["Real GDP growth (q/q SAAR, %)", "Recession probability (%)"]),
              ("Inflation", ["CPI inflation (y/y, %)", "Core PCE inflation (y/y, %)", "5Y breakeven inflation (%)"]),
              ("Monetary policy", ["Fed funds rate (%)", "10Y Treasury yield (%)"]),
              ("Employment", ["Unemployment rate (%)", "Payroll change (m/m, 000s)", "Wage growth (y/y, %)"]),
              ("Financial conditions", ["10Y-2Y Treasury spread (pp)", "HY credit spread (pp)"]),
              ("Volatility & sentiment", ["VIX", "UMich consumer sentiment"])]
    for g, keys in groups:
        st.markdown(f"**{g}**")
        cols = st.columns(len(keys) + (3 - len(keys) if len(keys) < 3 else 0))
        for c, k in zip(cols, keys):
            v, d = last[k]
            c.metric(k, "–" if not np.isfinite(v) else f"{v:,.2f}", f"as of {d:%b %Y}" if d is not None else None,
                     delta_color="off")

    # Rule-based regime reading
    st.subheader("Regime signals (rule-based, from the live data)")
    sig = []
    def add(name, cond, good, bad):
        sig.append({"Indicator": name, "Reading": good if cond else bad, "Signal": "🟢" if cond else "🔴"})
    v = lambda k: last[k][0]
    if np.isfinite(v("10Y-2Y Treasury spread (pp)")):
        add("Yield curve", v("10Y-2Y Treasury spread (pp)") > 0, "Positively sloped", "Inverted — historically a recession warning")
    if np.isfinite(v("HY credit spread (pp)")):
        add("Credit spreads", v("HY credit spread (pp)") < 5, "Below 5pp — credit conditions benign", "Above 5pp — credit stress")
    if np.isfinite(v("Core PCE inflation (y/y, %)")):
        add("Inflation vs 2% target", v("Core PCE inflation (y/y, %)") < 2.75, "Close to target", "Above target — limits Fed easing")
    if np.isfinite(v("VIX")):
        add("Market volatility", v("VIX") < 20, "VIX below 20 — calm", "VIX above 20 — elevated fear")
    u = derived["Unemployment rate (%)"].dropna()
    if len(u) > 12:
        sahm = u.rolling(3).mean().iloc[-1] - u.iloc[-12:].min()
        add("Sahm-style labour signal", sahm < 0.5, f"3m avg vs 12m low +{sahm:.2f}pp — no trigger",
            f"+{sahm:.2f}pp — recession-type trigger")
    if np.isfinite(v("Real GDP growth (q/q SAAR, %)")):
        add("Growth", v("Real GDP growth (q/q SAAR, %)") > 1, "Above-trend-ish growth", "Weak growth")
    st.dataframe(pd.DataFrame(sig), hide_index=True, width="stretch")
    st.caption("Thresholds are simple rules of thumb chosen by the team; interpret with judgement.")

    sel = st.multiselect("Chart indicators", list(derived), default=[
        "CPI inflation (y/y, %)", "Fed funds rate (%)", "10Y Treasury yield (%)", "Unemployment rate (%)"])
    if sel:
        fig = go.Figure()
        for k in sel:
            s = derived[k].dropna()
            fig.add_trace(go.Scatter(x=s.index, y=s.values, name=k))
        fig.update_layout(title="Macro indicators (FRED)")
        chart(fig, 380)

    st.subheader("Macroeconomic investment outlook — scenarios")
    st.caption("Edit probabilities and market-return assumptions. These are team assumptions, not forecasts.")
    ss.scenarios = st.data_editor(ss.scenarios, hide_index=True, width="stretch", key="scen_ed",
                                  column_config={"Narrative": st.column_config.TextColumn(width="large"),
                                                 "Positioning response": st.column_config.TextColumn(width="large")})
    sc = ss.scenarios
    beta_p = {p: METRICS.loc["Beta", p] for p in PORTS}
    rows = []
    for _, s in sc.iterrows():
        mret = s["S&P 500 12m return %"] / 100
        row = {"Scenario": s["Scenario"], "S&P 500": mret}
        for p in PORTS:  # CAPM-style translation: rf + beta*(market - rf)
            row[p] = rf + beta_p[p] * (mret - rf)
        rows.append(row)
    st_df = pd.DataFrame(rows).set_index("Scenario")
    prob = sc.set_index("Scenario")["Probability %"] / max(sc["Probability %"].sum(), 1)
    st_df.loc["Probability-weighted"] = st_df.mul(prob, axis=0).sum()
    st.markdown("**Vulnerability if the outlook is wrong** — scenario market return translated through each "
                "portfolio's historical beta (CAPM: r = rf + β·(r_m − rf)).")
    table(st_df.reset_index(), pct=list(st_df.columns))
    worst = st_df.loc[sc["Scenario"].iloc[-1]]
    st.info(f"In the bearish case, Portfolio B would be expected to return about {worst['B - Research-driven']:.1%} "
            f"(≈ ${worst['B - Research-driven'] * CAPITAL:,.0f}) versus {worst['S&P 500']:.1%} for the S&P 500, "
            f"while Portfolio C (min variance) would return about {worst['C - Min variance']:.1%}. "
            "Beta-only translation ignores sector and factor effects — see Phase 8 for full stress tests.")


def page_sectors():
    header(3, "Industry & Sector Analysis", 10,
           "Is an attractive industry necessarily an attractive investment if its companies are already excessively valued?")
    etf_rows = []
    etf_info = c_info(tuple(E.SECTOR_ETF.values()))
    for sec, etf in E.SECTOR_ETF.items():
        if etf not in PX:
            continue
        p = PX[etf].dropna()
        r_ = p.pct_change().dropna()
        bb = E.to_returns(bench_px).reindex(r_.index).fillna(0)
        one = p.iloc[-1] / p.iloc[-min(252, len(p) - 1)] - 1
        etf_rows.append({"Sector": sec, "ETF": etf, "1Y return": one,
                         f"{years}Y CAGR": (p.iloc[-1] / p.iloc[0]) ** (E.TD / len(p)) - 1,
                         "Volatility": r_.std() * np.sqrt(E.TD),
                         "Beta": np.cov(r_, bb)[0, 1] / bb.var(),
                         "Max drawdown": E.drawdown(r_).min(),
                         "Median fwd P/E (universe)": SEC_PE.get(sec),
                         "ETF trailing P/E": etf_info.loc[etf, "trailingPE"] if etf in etf_info.index else np.nan})
    ETF = pd.DataFrame(etf_rows).set_index("Sector")
    st.subheader("Quantitative sector dashboard (sector SPDR ETFs)")
    table(ETF.reset_index(), pct=["1Y return", f"{years}Y CAGR", "Volatility", "Max drawdown"],
          num=["Beta", "Median fwd P/E (universe)", "ETF trailing P/E"])

    c1, c2 = st.columns(2)
    with c1:
        fig = px.scatter(ETF.reset_index(), x="Volatility", y=f"{years}Y CAGR", text="ETF", color="Beta",
                         color_continuous_scale="Tealgrn")
        fig.update_traces(textposition="top center", marker_size=14)
        fig.update_layout(title="Sector risk vs return", xaxis_tickformat=".0%", yaxis_tickformat=".0%")
        chart(fig, 380)
    with c2:
        norm = PX[[e for e in E.SECTOR_ETF.values() if e in PX]].dropna(how="all")
        norm = norm / norm.bfill().iloc[0] * 100
        fig = go.Figure([go.Scatter(x=norm.index, y=norm[c], name=c) for c in norm.columns])
        fig.update_layout(title="Sector ETF performance (rebased to 100)")
        chart(fig, 380)

    st.subheader("Qualitative sector scorecard (1 = unattractive, 5 = attractive)")
    st.caption("Team scores across the eight criteria in the brief. Edit to reflect your own research.")
    ss.sector_scores = st.data_editor(ss.sector_scores, width="stretch", key="sec_ed")
    sc = ss.sector_scores.copy()
    sc["Composite"] = sc.mean(axis=1)
    bw = pd.Series(C.BENCH_SECTOR_WEIGHTS) / 100
    pw = W["B - Research-driven"].groupby(SECMAP).sum()
    sc["Benchmark wt (approx.)"] = bw.reindex(sc.index).fillna(0)
    sc["Portfolio B wt"] = pw.reindex(sc.index).fillna(0)
    sc["Active wt"] = sc["Portfolio B wt"] - sc["Benchmark wt (approx.)"]
    sc["Decision"] = np.select([sc["Composite"] >= 3.6, sc["Composite"] >= 3.0, sc["Composite"] >= 2.7],
                               ["Overweight", "Neutral", "Underweight"], "Exclude")
    sc = sc.sort_values("Composite", ascending=False)
    ranking = sc[["Composite", "Decision", "Benchmark wt (approx.)", "Portfolio B wt", "Active wt"]]
    table(ranking.reset_index().rename(columns={"index": "Sector"}),
          pct=["Benchmark wt (approx.)", "Portfolio B wt", "Active wt"], num=["Composite"])
    st.caption("Benchmark sector weights are approximate defaults — verify against the latest S&P 500 factsheet "
               "(edit in content.py). Thresholds: ≥3.6 overweight, ≥3.0 neutral, ≥2.7 underweight, else exclude.")
    fig = go.Figure(go.Bar(x=sc.index, y=sc["Active wt"],
                           marker_color=[TEAL if v >= 0 else RED for v in sc["Active wt"]]))
    fig.update_layout(title="Active sector weights — Portfolio B vs S&P 500", yaxis_tickformat=".0%")
    chart(fig, 340)
    it = sc.loc["Information Technology"] if "Information Technology" in sc.index else None
    if it is not None and it["Benchmark wt (approx.)"] > max_s:
        st.info(f"Note: Information Technology is roughly {it['Benchmark wt (approx.)']:.0%} of the S&P 500, above the "
                f"{max_s:.0%} sector cap — the mandate forces a structural tech underweight even though the sector scores well. "
                "Communication Services and Consumer Discretionary hold much of the remaining 'AI/tech' exposure.")


def screen_universe():
    U = INFO.copy()
    up = [t for t in U.index if t in PX and PX[t].notna().sum() > 250]
    U = U.loc[up]
    p = PX[up].loc[START:]
    r_ = p.pct_change()
    bb = E.to_returns(bench_px)
    U["1Y return"] = p.iloc[-1] / p.iloc[-252] - 1
    U["12-1M momentum"] = p.iloc[-21] / p.iloc[-252] - 1
    U["Volatility"] = r_.std() * np.sqrt(E.TD)
    U["Max drawdown"] = (p / p.cummax() - 1).min()
    U["Beta (hist.)"] = E.betas_vs(r_.dropna(how="all").fillna(0), bb)
    U["RS vs S&P (1Y)"] = U["1Y return"] - (bench_px.iloc[-1] / bench_px.iloc[-252] - 1)
    U["FCF yield"] = U["freeCashflow"] / U["marketCap"]
    U["ROIC (proxy)"] = U["returnOnEquity"] / (1 + U["debtToEquity"].clip(lower=0).fillna(0))
    U["PE"] = U["forwardPE"].where(U["forwardPE"] > 0).fillna(U["trailingPE"])
    return U


def page_screening():
    header(4, "Stock Screening & Security Selection", 10,
           "Could your screening methodology unintentionally exclude undervalued companies with significant turnaround potential?")
    U = screen_universe()
    st.markdown(f"Initial universe: **{len(U)} US large caps** across {U['gics_sector'].nunique()} GICS sectors "
                "(edit `UNIVERSE` in engine.py or add tickers in the sidebar).")
    with st.expander("Screening thresholds", expanded=True):
        c = st.columns(4)
        mcap = c[0].number_input("Min market cap ($bn)", 0, 1000, 50) * 1e9
        vol_min = c[0].number_input("Min avg daily volume (m shares)", 0.0, 50.0, 1.0) * 1e6
        roe = c[1].slider("Min ROE", 0.0, 0.40, 0.12, 0.01)
        de = c[1].slider("Max debt/equity (non-financials)", 0.5, 5.0, 2.0, 0.1)
        rg = c[2].slider("Min revenue growth", -0.10, 0.20, 0.0, 0.01)
        om = c[2].slider("Min operating margin", 0.0, 0.40, 0.10, 0.01)
        pe_max = c[3].slider("Max P/E", 10, 100, 45)
        vmax = c[3].slider("Max volatility", 0.15, 0.80, 0.45, 0.01)
        top_n = c[3].slider("Final candidates", 10, 15, 15)

    fin = U["gics_sector"].isin(E.FINANCIAL_SECTORS)
    stages = [
        ("Liquidity & size", (U["marketCap"] >= mcap) & (U["averageVolume"].fillna(0) >= vol_min),
         "Market cap / liquidity below threshold"),
        ("Profitability", U["returnOnEquity"].fillna(-1) >= roe, f"ROE below {roe:.0%}"),
        ("Financial stability", fin | (U["debtToEquity"].fillna(0) <= de), f"Debt/equity above {de:.1f}x"),
        ("Cash flow quality", fin | (U["freeCashflow"].fillna(-1) > 0), "Negative free cash flow"),
        ("Growth", U["revenueGrowth"].fillna(-1) >= rg, f"Revenue growth below {rg:.0%}"),
        ("Margins", fin | (U["operatingMargins"].fillna(-1) >= om), f"Operating margin below {om:.0%}"),
        ("Valuation", U["PE"].between(0, pe_max), f"P/E above {pe_max} or negative earnings"),
        ("Risk", U["Volatility"] <= vmax, f"Volatility above {vmax:.0%}"),
    ]
    alive = pd.Series(True, index=U.index)
    reason = pd.Series("", index=U.index)
    funnel = [("Initial universe", len(U))]
    for name, mask, why in stages:
        newly = alive & ~mask.fillna(False)
        reason[newly] = why
        alive &= mask.fillna(False)
        funnel.append((name, int(alive.sum())))

    S = U[alive].copy()
    z = lambda s: (s - s.mean()) / (s.std() if s.std() > 0 else 1)
    if len(S) > 2:
        S["Quality"] = z(S["returnOnEquity"].clip(upper=1)) + z(S["operatingMargins"].fillna(S["operatingMargins"].median()))
        S["Growth"] = z(S["revenueGrowth"]) + z(S["earningsGrowth"].fillna(0).clip(-1, 1))
        S["Value"] = z(-S["PE"]) + z(S["FCF yield"].fillna(0))
        S["Momentum"] = z(S["12-1M momentum"])
        S["Low risk"] = z(-S["Volatility"])
        S["Composite"] = S[["Quality", "Growth", "Value", "Momentum", "Low risk"]].mean(axis=1)
        S = S.sort_values("Composite", ascending=False)
        # sector diversification: at most 3 per sector in the final list
        S["rank_in_sector"] = S.groupby("gics_sector").cumcount() + 1
        final = S[S["rank_in_sector"] <= 3].head(top_n)
        reason[S.index.difference(final.index)] = "Passed screens; lower composite rank / sector limit"
    else:
        final = S
    funnel.append(("Final candidates", len(final)))

    l, r = st.columns([1, 1.3])
    with l:
        fig = go.Figure(go.Funnel(y=[f[0] for f in funnel], x=[f[1] for f in funnel],
                                  marker_color=[NAVY] + [SLATE] * (len(funnel) - 2) + [TEAL],
                                  textinfo="value"))
        fig.update_layout(title="Stock selection funnel", margin=dict(l=140))
        chart(fig, 470)
    with r:
        st.markdown("**Screen-suggested candidates vs chosen holdings**")
        cmp = pd.DataFrame({"Screen candidate": [t in final.index for t in sorted(set(final.index) | set(H))],
                            "In portfolio": [t in H for t in sorted(set(final.index) | set(H))]},
                           index=sorted(set(final.index) | set(H)))
        cmp["Sector"] = [U.loc[t, "gics_sector"] if t in U.index else "" for t in cmp.index]
        cmp["Note"] = ["Selected" if a and b_ else ("Override — document rationale" if b_ else "Candidate not chosen")
                       for a, b_ in zip(cmp["Screen candidate"], cmp["In portfolio"])]
        cmp["Rejected at"] = [reason.get(t, "") if t not in final.index else "" for t in cmp.index]
        st.dataframe(cmp, width="stretch", height=430)

    st.subheader("Screening data — every company with its decision")
    cols = ["shortName", "gics_sector", "marketCap", "returnOnEquity", "returnOnAssets", "ROIC (proxy)",
            "revenueGrowth", "earningsGrowth", "PE", "priceToBook", "enterpriseToEbitda", "debtToEquity",
            "currentRatio", "FCF yield", "trailingAnnualDividendYield", "payoutRatio", "1Y return",
            "RS vs S&P (1Y)", "Beta (hist.)", "Volatility", "Max drawdown"]
    T = U[cols].copy()
    T["Decision"] = ["✅ Final" if t in final.index else ("Passed screens" if alive[t] else "❌ " + reason[t])
                     for t in T.index]
    T = T.rename(columns={"shortName": "Name", "gics_sector": "Sector", "marketCap": "Mkt cap ($bn)",
                          "returnOnEquity": "ROE", "returnOnAssets": "ROA", "revenueGrowth": "Rev growth",
                          "earningsGrowth": "EPS growth", "priceToBook": "P/B", "enterpriseToEbitda": "EV/EBITDA",
                          "debtToEquity": "D/E", "currentRatio": "Current ratio",
                          "trailingAnnualDividendYield": "Div yield", "payoutRatio": "Payout"})
    T["Mkt cap ($bn)"] /= 1e9
    table(T.sort_values("Decision"), pct=["ROE", "ROA", "ROIC (proxy)", "Rev growth", "EPS growth", "FCF yield",
                                          "Div yield", "Payout", "1Y return", "RS vs S&P (1Y)", "Volatility",
                                          "Max drawdown"],
          num=["Mkt cap ($bn)", "PE", "P/B", "EV/EBITDA", "D/E", "Current ratio", "Beta (hist.)"], height=420)
    st.caption("ROIC proxy = ROE × E/(D+E) for screening speed; full ROIC from statements is in Phase 5. "
               "Fundamentals are the latest snapshot from Yahoo Finance.")

    st.subheader("Turnaround watchlist — cheap names the screen rejected")
    rej = U[~alive].copy()
    if len(rej):
        rej["Value score"] = (-rej["PE"].rank(pct=True).fillna(0.5)) + rej["FCF yield"].rank(pct=True).fillna(0.5)
        wl = rej.sort_values("Value score", ascending=False).head(8)
        wl = pd.DataFrame({"Sector": wl["gics_sector"], "P/E": wl["PE"], "FCF yield": wl["FCF yield"],
                           "1Y return": wl["1Y return"], "Rejected because": reason[wl.index]})
        table(wl.reset_index().rename(columns={"index": "Ticker"}), pct=["FCF yield", "1Y return"], num=["P/E"])
        st.caption("These fail a growth, momentum or quality hurdle but look inexpensive. Rules-based screens are "
                   "backward-looking: they can exclude turnarounds whose improvement is not yet in the reported numbers. "
                   "We review this list manually each quarter rather than relying on the screen alone.")


def statement_metrics(st_):
    inc, bal, cf = st_["income"], st_["balance"], st_["cashflow"]
    g = lambda df, *names: next((df.loc[n] for n in names if n in df.index), None) if not df.empty else None
    rev = g(inc, "Total Revenue", "Operating Revenue")
    ni = g(inc, "Net Income", "Net Income Common Stockholders")
    ebit = g(inc, "EBIT", "Operating Income")
    intexp = g(inc, "Interest Expense", "Interest Expense Non Operating")
    eps = g(inc, "Diluted EPS", "Basic EPS")
    tax, pretax = g(inc, "Tax Provision"), g(inc, "Pretax Income")
    debt = g(bal, "Total Debt")
    eq = g(bal, "Stockholders Equity", "Common Stock Equity")
    cash = g(bal, "Cash And Cash Equivalents", "Cash Cash Equivalents And Short Term Investments")
    assets = g(bal, "Total Assets")
    ocf = g(cf, "Operating Cash Flow")
    fcf = g(cf, "Free Cash Flow")
    df = pd.DataFrame({"Revenue": rev, "Net income": ni, "EBIT": ebit, "Diluted EPS": eps,
                       "Operating cash flow": ocf, "Free cash flow": fcf, "Total debt": debt,
                       "Equity": eq, "Cash": cash, "Total assets": assets,
                       "Interest expense": intexp, "Tax": tax, "Pretax": pretax}).sort_index()
    df = df.dropna(how="all")
    if df.empty:
        return df
    t_rate = (df["Tax"] / df["Pretax"]).clip(0, 0.35).fillna(0.21)
    df["Revenue growth"] = df["Revenue"].pct_change()
    df["EPS growth"] = df["Diluted EPS"].pct_change()
    df["Net margin"] = df["Net income"] / df["Revenue"]
    df["ROE"] = df["Net income"] / df["Equity"]
    df["ROA"] = df["Net income"] / df["Total assets"]
    df["ROIC"] = df["EBIT"] * (1 - t_rate) / (df["Total debt"].fillna(0) + df["Equity"] - df["Cash"].fillna(0))
    df["Debt/equity"] = df["Total debt"] / df["Equity"]
    df["Interest coverage"] = df["EBIT"] / df["Interest expense"].abs()
    df["FCF conversion"] = df["Free cash flow"] / df["Net income"]
    return df


def page_company():
    header(5, "Fundamental & Technical Equity Analysis", 15)
    t = st.selectbox("Company", H, format_func=lambda x: f"{x} — {INFO.loc[x, 'shortName'] if x in INFO.index else ''}")
    row = INFO.loc[t] if t in INFO.index else pd.Series(dtype=object)
    c = st.columns(6)
    c[0].metric("Price", f"${row.get('currentPrice', np.nan):,.2f}")
    c[1].metric("Market cap", f"${(row.get('marketCap') or 0) / 1e9:,.0f}bn")
    _pe = row.get("forwardPE") if pd.notna(row.get("forwardPE")) else row.get("trailingPE")
    c[2].metric("P/E", f"{_pe:.1f}" if pd.notna(_pe) else "–")
    c[3].metric("ROE", pct(row.get("returnOnEquity")))
    c[4].metric("Beta", f"{row.get('beta', np.nan):.2f}")
    c[5].metric("Valuation", VAL.loc[t, "Conclusion"] if t in VAL.index else "–",
                pct(VAL.loc[t, "Upside"]) if t in VAL.index else None)

    tabs = st.tabs(["Business & fundamentals", "Financial history (3+ yrs)", "Technical analysis", "Investment thesis"])
    with tabs[0]:
        st.markdown(f"**{row.get('shortName', t)}** · {SECMAP[t]} · {row.get('industry', '')}")
        st.write(row.get("longBusinessSummary") or "No description available.")
        k = {"Revenue growth (y/y)": pct(row.get("revenueGrowth")), "EPS growth (y/y)": pct(row.get("earningsGrowth")),
             "Gross margin": pct(row.get("grossMargins")), "Operating margin": pct(row.get("operatingMargins")),
             "Net margin": pct(row.get("profitMargins")), "ROA": pct(row.get("returnOnAssets")),
             "P/B": f"{row.get('priceToBook', np.nan):.1f}", "EV/EBITDA": f"{row.get('enterpriseToEbitda', np.nan):.1f}",
             "PEG": f"{row.get('trailingPegRatio', np.nan):.2f}", "Debt/equity": f"{row.get('debtToEquity', np.nan):.2f}x",
             "Current ratio": f"{row.get('currentRatio', np.nan):.2f}",
             "FCF yield": pct((row.get("freeCashflow") or np.nan) / (row.get("marketCap") or np.nan)),
             "Dividend yield": pct(row.get("trailingAnnualDividendYield")), "Payout ratio": pct(row.get("payoutRatio")),
             "Avg daily volume": f"{(row.get('averageVolume') or 0) / 1e6:,.1f}m"}
        cols = st.columns(5)
        for i, (kk, vv) in enumerate(k.items()):
            cols[i % 5].metric(kk, vv)
    with tabs[1]:
        try:
            sm = statement_metrics(c_statements(t))
        except Exception:
            sm = pd.DataFrame()
        if sm.empty:
            st.warning("Financial statements unavailable from Yahoo Finance for this ticker.")
        else:
            show = sm[["Revenue", "Net income", "Diluted EPS", "Operating cash flow", "Free cash flow",
                       "Revenue growth", "EPS growth", "Net margin", "ROE", "ROA", "ROIC", "Debt/equity",
                       "Interest coverage", "FCF conversion"]].T
            show.columns = [str(c_) for c_ in show.columns]
            fmt = show.copy().astype(object)
            for r_ in show.index:
                for c_ in show.columns:
                    v = show.loc[r_, c_]
                    if pd.isna(v):
                        fmt.loc[r_, c_] = "–"
                    elif r_ in ("Revenue", "Net income", "Operating cash flow", "Free cash flow"):
                        fmt.loc[r_, c_] = f"${v / 1e9:,.1f}bn"
                    elif r_ in ("Diluted EPS",):
                        fmt.loc[r_, c_] = f"${v:,.2f}"
                    elif r_ in ("Debt/equity", "Interest coverage", "FCF conversion"):
                        fmt.loc[r_, c_] = f"{v:,.2f}x"
                    else:
                        fmt.loc[r_, c_] = f"{v:.1%}"
            st.dataframe(fmt, width="stretch")
            l, r = st.columns(2)
            with l:
                fig = go.Figure()
                fig.add_bar(x=sm.index.astype(str), y=sm["Revenue"] / 1e9, name="Revenue", marker_color=NAVY)
                fig.add_bar(x=sm.index.astype(str), y=sm["Free cash flow"] / 1e9, name="Free cash flow", marker_color=TEAL)
                fig.add_bar(x=sm.index.astype(str), y=sm["Net income"] / 1e9, name="Net income", marker_color=GOLD)
                fig.update_layout(title="Revenue, earnings & FCF ($bn)", barmode="group")
                chart(fig, 340)
            with r:
                fig = go.Figure()
                for col_, cc in [("ROE", NAVY), ("ROIC", TEAL), ("Net margin", GOLD)]:
                    fig.add_trace(go.Scatter(x=sm.index.astype(str), y=sm[col_], name=col_, line=dict(color=cc)))
                fig.update_layout(title="Profitability trends", yaxis_tickformat=".0%")
                chart(fig, 340)
    with tabs[2]:
        p = PX[t].dropna()
        ts = E.technical_summary(p, bench_px)
        cc = st.columns(6)
        cc[0].metric("Technical stance", ts["Technical stance"])
        cc[1].metric("vs 200-day MA", pct(ts["Price vs 200-day MA"]))
        cc[2].metric("RSI(14)", f"{ts['RSI(14)']:.0f}")
        cc[3].metric("6M RS vs S&P", pct(ts["6M relative strength vs benchmark"]))
        cc[4].metric("Support / resistance", f"${ts['Support (3M low)']:,.0f} / ${ts['Resistance (3M high)']:,.0f}")
        cc[5].metric("From peak", pct(ts["Drawdown from peak"]))
        look = st.select_slider("Chart window", ["6M", "1Y", "2Y", "All"], value="2Y")
        n = {"6M": 126, "1Y": 252, "2Y": 504, "All": len(p)}[look]
        sma50, sma200 = p.rolling(50).mean(), p.rolling(200).mean()
        line, sig, hist = E.macd(p)
        rsi_ = E.rsi(p)
        pp = p.iloc[-n:]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=pp.index, y=pp, name="Price", line=dict(color=NAVY, width=1.8)))
        fig.add_trace(go.Scatter(x=pp.index, y=sma50.iloc[-n:], name="50-day MA", line=dict(color=TEAL)))
        fig.add_trace(go.Scatter(x=pp.index, y=sma200.iloc[-n:], name="200-day MA", line=dict(color=GOLD)))
        fig.add_hline(y=ts["Support (3M low)"], line_dash="dot", line_color=GREEN, annotation_text="Support")
        fig.add_hline(y=ts["Resistance (3M high)"], line_dash="dot", line_color=RED, annotation_text="Resistance")
        fig.update_layout(title=f"{t} — price trend, moving averages, support & resistance")
        chart(fig, 380)
        l, r = st.columns(2)
        with l:
            fig = go.Figure(go.Scatter(x=rsi_.index[-n:], y=rsi_.iloc[-n:], line=dict(color=NAVY)))
            fig.add_hrect(y0=70, y1=100, fillcolor=RED, opacity=0.08, line_width=0)
            fig.add_hrect(y0=0, y1=30, fillcolor=GREEN, opacity=0.08, line_width=0)
            fig.update_layout(title="RSI (14)", yaxis_range=[0, 100], showlegend=False)
            chart(fig, 260)
            bb_ = bench_px.reindex(p.index).ffill()
            rs = (p / bb_).iloc[-n:]
            fig = go.Figure(go.Scatter(x=rs.index, y=rs / rs.iloc[0], line=dict(color=TEAL)))
            fig.add_hline(y=1, line_dash="dash", line_color="gray")
            fig.update_layout(title="Relative strength vs S&P 500 TR (rebased)", showlegend=False)
            chart(fig, 260)
        with r:
            fig = go.Figure()
            fig.add_bar(x=hist.index[-n:], y=hist.iloc[-n:], name="Histogram",
                        marker_color=[TEAL if v > 0 else RED for v in hist.iloc[-n:]])
            fig.add_trace(go.Scatter(x=line.index[-n:], y=line.iloc[-n:], name="MACD", line=dict(color=NAVY)))
            fig.add_trace(go.Scatter(x=sig.index[-n:], y=sig.iloc[-n:], name="Signal", line=dict(color=GOLD)))
            fig.update_layout(title="MACD (12, 26, 9)")
            chart(fig, 260)
            dd = (p / p.cummax() - 1).iloc[-n:]
            fig = go.Figure(go.Scatter(x=dd.index, y=dd, fill="tozeroy", line=dict(color=RED)))
            fig.update_layout(title="Historical drawdown", yaxis_tickformat=".0%", showlegend=False)
            chart(fig, 260)
        if VOL is not None and t in VOL:
            v_ = VOL[t].iloc[-n:]
            fig = go.Figure(go.Bar(x=v_.index, y=v_, marker_color=SLATE))
            fig.add_trace(go.Scatter(x=v_.index, y=v_.rolling(50).mean(), name="50-day avg", line=dict(color=NAVY)))
            fig.update_layout(title="Trading volume", showlegend=False)
            chart(fig, 220)
        fund_ok = t in VAL.index and VAL.loc[t, "Upside"] > 0
        st.markdown(f"**Fundamental vs entry assessment:** valuation upside {pct(VAL.loc[t, 'Upside']) if t in VAL.index else '–'} "
                    f"({'fundamentally attractive' if fund_ok else 'limited valuation support'}); technical stance "
                    f"**{ts['Technical stance']}**; entry: **{ts['Entry']}**. A good company is not automatically a good "
                    "entry price — where the entry looks stretched we stage purchases over several weeks.")
    with tabs[3]:
        st.caption("Draft theses are starting points — verify and rewrite in the team's own words.")
        th = ss.theses.setdefault(t, [""] * 5)
        for i, q in enumerate(C.THESIS_QUESTIONS):
            th[i] = st.text_area(f"{i + 1}. {q}", th[i], height=70, key=f"th_{t}_{i}")


def page_valuation():
    header(6, "Equity Valuation", 15,
           "How much of your estimated intrinsic value is dependent on assumptions about the future rather than "
           "currently observable financial performance?")
    with st.expander("Illustrative model from the brief — simplified perpetual FCF valuation", expanded=False):
        c = st.columns(3)
        f0 = c[0].number_input("FCF per share ($)", 0.0, 100.0, 5.0, 0.5)
        w_ = c[1].number_input("Discount rate (WACC) %", 1.0, 20.0, 9.0, 0.25) / 100
        g_ = c[2].number_input("Perpetual growth %", 0.0, 8.0, 3.0, 0.25) / 100
        st.latex(r"V=\frac{FCF_0(1+g)}{WACC-g}")
        st.metric("Estimated value per share", f"${E.gordon_value(f0, w_, g_):,.2f}")

    st.subheader("Valuation summary — all holdings (≥ 2 methods each)")
    show = VAL.copy()
    table(show.reset_index(), pct=["Upside"], num=["Price", "DCF (2-stage FCF)", "Relative P/E (sector median)",
                                                  "EV/EBITDA (sector median)", "DDM (Gordon)",
                                                  "Justified P/B (ROE-g)/(ke-g)", "Fair value (median)"])
    st.caption("Fair value = median of methods within 0.25×–3× of price (extreme model outputs are shown but "
               "excluded from the blend). Banks are valued with justified P/B, DDM and P/E instead of FCF models. "
               "Conclusion: >+15% undervalued, <−15% overvalued.")
    fig = go.Figure(go.Bar(x=VAL.index, y=VAL["Upside"],
                           marker_color=[TEAL if v > 0.15 else (RED if v < -0.15 else SLATE) for v in VAL["Upside"].fillna(0)]))
    fig.update_layout(title="Estimated upside / downside to fair value", yaxis_tickformat=".0%")
    chart(fig, 320)

    st.subheader("Detailed valuation & scenario analysis")
    core = list(W["B - Research-driven"].sort_values(ascending=False).index[:3])
    st.caption(f"Core holdings (largest in Portfolio B): {', '.join(core)} — full bull/base/bear analysis required for at least these three.")
    t = st.selectbox("Company", H, index=H.index(core[0]))
    a = assumptions(t)
    row = INFO.loc[t]
    c = st.columns(5)
    wacc = c[0].number_input("WACC %", 4.0, 16.0, _cl(a["wacc"] * 100, 4.0, 16.0), 0.1, key=f"w_{t}") / 100
    g1 = c[1].number_input("Stage-1 growth %", -10.0, 40.0, _cl(a["g1"] * 100, -10.0, 40.0), 0.5, key=f"g1_{t}") / 100
    gt = c[2].number_input("Terminal growth %", 0.0, 5.0, _cl(a["g_term"] * 100, 0.0, 5.0), 0.1, key=f"gt_{t}") / 100
    pem = c[3].number_input("Target P/E", 3.0, 100.0, _cl(a["pe_mult"], 3.0, 100.0) if np.isfinite(a["pe_mult"]) else 20.0, 0.5, key=f"pe_{t}")
    evm = c[4].number_input("Target EV/EBITDA", 2.0, 60.0, _cl(a["ev_mult"], 2.0, 60.0) if np.isfinite(a["ev_mult"]) else 14.0, 0.5, key=f"ev_{t}")
    ss.val_over[t] = {"wacc": wacc, "g1": g1, "g_term": gt, "pe_mult": pem, "ev_mult": evm}
    a = assumptions(t)
    st.markdown(f"<span class='note'>Cost of equity (CAPM) = {rf:.2%} + β {row.get('beta') or 1:.2f} × ERP {erp:.2%} = "
                f"{a['ke']:.2%}; WACC blends after-tax cost of debt (rf + 1.5%, 21% tax) by market-value weights. "
                f"Stage 1 lasts {a['years']} years. Changing inputs here also updates Portfolio B.</span>",
                unsafe_allow_html=True)

    price = row.get("currentPrice")
    sh = row.get("sharesOutstanding") or np.nan
    fcf_ps = (row.get("freeCashflow") or np.nan) / sh
    nd_ps = ((row.get("totalDebt") or 0) - (row.get("totalCash") or 0)) / sh
    scen = {"Bear": dict(g1=g1 - 0.04, wacc=wacc + 0.01, g_term=max(gt - 0.005, 0), pe=pem * 0.8, ev=evm * 0.8),
            "Base": dict(g1=g1, wacc=wacc, g_term=gt, pe=pem, ev=evm),
            "Bull": dict(g1=g1 + 0.04, wacc=wacc - 0.01, g_term=gt + 0.005, pe=pem * 1.2, ev=evm * 1.2)}
    rows = []
    for k, s in scen.items():
        aa = dict(a, wacc=s["wacc"], g1=s["g1"], g_term=s["g_term"], pe_mult=s["pe"], ev_mult=s["ev"])
        v = E.value_stock(t, INFO, aa)
        rows.append({"Scenario": k, "Stage-1 growth": s["g1"], "WACC": s["wacc"], "Terminal g": s["g_term"],
                     **v["methods"], "Fair value": v["fair"], "Upside": v["upside"], "Conclusion": v["conclusion"]})
    SC = pd.DataFrame(rows).set_index("Scenario")
    table(SC.reset_index(), pct=["Stage-1 growth", "WACC", "Terminal g", "Upside"],
          num=[c_ for c_ in SC.columns if c_ not in ("Stage-1 growth", "WACC", "Terminal g", "Upside", "Conclusion")])

    l, r = st.columns(2)
    with l:
        fig = go.Figure()
        fig.add_bar(x=SC.index, y=SC["Fair value"], marker_color=[RED, SLATE, TEAL],
                    text=[f"${v:,.0f}" for v in SC["Fair value"]], textposition="outside")
        if price:
            fig.add_hline(y=price, line_dash="dash", line_color=NAVY, annotation_text=f"Price ${price:,.0f}")
        fig.update_layout(title="Bear / base / bull fair value", showlegend=False)
        chart(fig, 340)
    with r:
        if np.isfinite(fcf_ps) and fcf_ps > 0 and row.get("gics_sector") not in E.FINANCIAL_SECTORS:
            ws = np.round(np.arange(wacc - 0.02, wacc + 0.0201, 0.005), 4)
            gs = np.round(np.arange(max(gt - 0.01, 0), gt + 0.0101, 0.005), 4)
            grid = pd.DataFrame([[E.dcf_two_stage(fcf_ps, g1, a["years"], gg, ww, nd_ps) for gg in gs] for ww in ws],
                                index=[f"{w:.1%}" for w in ws], columns=[f"{g:.1%}" for g in gs])
            fig = px.imshow(grid, text_auto=".0f", color_continuous_scale="RdYlGn", aspect="auto",
                            labels=dict(x="Terminal growth", y="WACC", color="$/share"))
            fig.update_layout(title="DCF sensitivity: WACC × terminal growth")
            chart(fig, 340)
        else:
            st.info("FCF-based DCF not applicable (financial company or negative FCF) — valuation relies on "
                    "P/B, P/E and dividend models.")
    if np.isfinite(fcf_ps) and fcf_ps > 0 and row.get("gics_sector") not in E.FINANCIAL_SECTORS and price:
        # share of value from terminal value + reverse DCF
        pv1, f = 0, fcf_ps
        for k in range(1, a["years"] + 1):
            f *= 1 + g1
            pv1 += f / (1 + wacc) ** k
        tv = f * (1 + gt) / (wacc - gt) / (1 + wacc) ** a["years"]
        lo, hi = -0.2, 0.6
        for _ in range(60):
            mid = (lo + hi) / 2
            if E.dcf_two_stage(fcf_ps, mid, a["years"], gt, wacc, nd_ps) > price:
                hi = mid
            else:
                lo = mid
        c = st.columns(3)
        c[0].metric("Share of DCF value from terminal value", pct(tv / (pv1 + tv)))
        c[1].metric("Market-implied stage-1 FCF growth (reverse DCF)", pct(mid))
        c[2].metric("Current FCF per share", f"${fcf_ps:,.2f}")
        st.markdown(f"<div class='critical'>About <b>{tv / (pv1 + tv):.0%}</b> of the DCF value of {t} comes from cash "
                    f"flows beyond year {a['years']} — i.e. from assumptions, not observable performance. The current "
                    f"price already implies ~<b>{mid:.1%}</b> annual FCF growth for {a['years']} years at a {wacc:.1%} WACC.</div>",
                    unsafe_allow_html=True)


def page_portfolio():
    header(7, "Portfolio Construction & Optimisation", 15,
           "Would you trust a mathematically optimised portfolio if its largest allocations were concentrated in "
           "companies with weak fundamentals or excessive valuations?")
    with st.expander("Portfolio B inputs — conviction scores (1–5)", expanded=False):
        conv = pd.DataFrame({"Conviction": [ss.conviction.get(t, 3) for t in H]}, index=H)
        ed = st.data_editor(conv, width="stretch", key="conv_ed",
                            column_config={"Conviction": st.column_config.NumberColumn(min_value=1, max_value=5, step=1)})
        new = ed["Conviction"].to_dict()
        if new != {t: ss.conviction.get(t, 3) for t in H}:
            ss.conviction.update(new)
            st.rerun()
        _, comp = research_scores()
        table(comp.reset_index().rename(columns={"index": "Ticker"}), pct=["Valuation upside", "ROE", "Volatility"],
              num=["Conviction (1-5)", "Composite score"])
        st.caption("Score = 35% valuation upside + 30% conviction + 20% quality (ROE) + 15% low volatility "
                   "(each standardised); weights ∝ 1 + 0.5 × score, then projected onto the mandate constraints.")

    st.subheader("Allocations")
    WD = W.copy()
    WD["Sector"] = [SECMAP[t] for t in WD.index]
    view = WD[["Sector"] + PORTS].copy()
    for p in PORTS:
        view[p.split(" - ")[0] + " $"] = view[p] * CAPITAL
    table(view.reset_index().rename(columns={"index": "Ticker"}), pct=PORTS,
          money=[p.split(" - ")[0] + " $" for p in PORTS])

    l, r = st.columns(2)
    with l:
        long = W.reset_index().melt(id_vars="index", var_name="Portfolio", value_name="Weight")
        fig = px.bar(long, x="index", y="Weight", color="Portfolio", barmode="group",
                     color_discrete_map=PCOL)
        fig.update_layout(title="Stock weights by portfolio", xaxis_title="", yaxis_tickformat=".0%")
        fig.add_hline(y=max_w, line_dash="dot", line_color=RED, annotation_text="Stock cap")
        chart(fig, 380)
    with r:
        secw = W.groupby(SECMAP).sum()
        fig = px.bar(secw.T, barmode="stack", color_discrete_sequence=px.colors.qualitative.Safe)
        fig.update_layout(title="Sector allocation by portfolio", yaxis_tickformat=".0%", xaxis_title="",
                          legend_title="")
        chart(fig, 380)
    pick = st.segmented_control("Allocation donut", PORTS, default=PORTS[1])
    if pick:
        d = W[pick][W[pick] > 1e-4]
        fig = go.Figure(go.Pie(labels=d.index, values=d.values, hole=0.55, sort=True,
                               textinfo="label+percent"))
        fig.update_layout(title=f"{pick} — allocation of $10m", showlegend=False)
        chart(fig, 380)

    st.subheader("Risk & return metrics — all portfolios vs benchmark")
    st.dataframe(fmt_metrics(METRICS), width="stretch", height=760)
    st.caption(f"Daily dividend-adjusted returns, {R.index[0]:%b %Y}–{R.index[-1]:%b %Y}; constant weights "
               f"(daily rebalanced) for comparability; rf = {rf:.2%}. VaR/ES are historical 1-day at 95%.")

    st.subheader("Efficient frontier")
    fr, rnd = c_frontier(tuple(MU.values), tuple(map(tuple, COV.values)), tuple(SECT), max_w, max_s)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=rnd["vol"], y=rnd["ret"], mode="markers", name="Feasible random portfolios",
                             marker=dict(size=4, color=(rnd["ret"] - rf) / rnd["vol"], colorscale="Blues",
                                         opacity=0.5, showscale=False)))
    fig.add_trace(go.Scatter(x=fr["vol"], y=fr["ret"], mode="lines", name="Constrained efficient frontier",
                             line=dict(color=NAVY, width=3)))
    for p in PORTS:
        w_ = W[p].values
        fig.add_trace(go.Scatter(x=[np.sqrt(w_ @ COV.values @ w_)], y=[w_ @ MU.values], mode="markers+text",
                                 name=p, text=[p.split(" - ")[0]], textposition="top center",
                                 marker=dict(size=15, color=PCOL[p], line=dict(color="white", width=1.5))))
    fig.add_trace(go.Scatter(x=np.sqrt(np.diag(COV.values)), y=MU.values, mode="markers+text", name="Stocks",
                             text=H, textposition="middle right", marker=dict(size=7, color=SLATE, symbol="diamond")))
    bvol = b.std() * np.sqrt(E.TD)
    bmu = (b.mean() * E.TD) if mu_method == "Historical mean" else (
        rf + erp if mu_method.startswith("CAPM") else 0.5 * (b.mean() * E.TD) + 0.5 * (rf + erp))
    fig.add_trace(go.Scatter(x=[bvol], y=[bmu], mode="markers+text", text=["S&P 500"], name="Benchmark",
                             textposition="bottom center", marker=dict(size=13, color="black", symbol="x")))
    fig.update_layout(title=f"Efficient frontier with mandate constraints (expected returns: {mu_method})",
                      xaxis_title="Risk (annualised std dev)", yaxis_title="Expected return",
                      xaxis_tickformat=".0%", yaxis_tickformat=".0%")
    chart(fig, 520)

    l, r = st.columns(2)
    with l:
        corr = R.corr()
        fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto")
        fig.update_layout(title="Correlation heatmap (daily returns)")
        chart(fig, 480)
    with r:
        pts = pd.DataFrame({"Volatility": [METRICS.loc["Std deviation", c] for c in PR.columns],
                            "CAGR": [METRICS.loc["CAGR", c] for c in PR.columns], "Name": PR.columns})
        stocks = pd.DataFrame({"Volatility": VOLS, "CAGR": (1 + R).prod() ** (E.TD / len(R)) - 1, "Name": H})
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=stocks["Volatility"], y=stocks["CAGR"], mode="markers+text", text=stocks["Name"],
                                 textposition="top center", marker=dict(color=SLATE, size=8), name="Stocks"))
        for _, rr in pts.iterrows():
            fig.add_trace(go.Scatter(x=[rr["Volatility"]], y=[rr["CAGR"]], mode="markers", name=rr["Name"],
                                     marker=dict(size=15, color=PCOL[rr["Name"]], symbol="star" if rr["Name"] != "Benchmark" else "x")))
        fig.update_layout(title="Realised risk–return scatter", xaxis_title="Volatility", yaxis_title="CAGR",
                          xaxis_tickformat=".0%", yaxis_tickformat=".0%")
        chart(fig, 480)

    wealth = (1 + PR).cumprod()
    fig = go.Figure([go.Scatter(x=wealth.index, y=wealth[c] - 1, name=c,
                                line=dict(color=PCOL[c], dash="dash" if c == "Benchmark" else None)) for c in PR.columns])
    fig.update_layout(title="Cumulative return", yaxis_tickformat=".0%")
    chart(fig, 380)
    l, r = st.columns(2)
    with l:
        fig = go.Figure([go.Scatter(x=PR.index, y=E.drawdown(PR[c]), name=c,
                                    line=dict(color=PCOL[c], dash="dash" if c == "Benchmark" else None)) for c in PR.columns])
        fig.update_layout(title="Drawdown", yaxis_tickformat=".0%")
        chart(fig, 360)
    with r:
        rv = PR.rolling(63).std() * np.sqrt(E.TD)
        fig = go.Figure([go.Scatter(x=rv.index, y=rv[c], name=c,
                                    line=dict(color=PCOL[c], dash="dash" if c == "Benchmark" else None)) for c in PR.columns])
        fig.update_layout(title="Rolling 3-month volatility (annualised)", yaxis_tickformat=".0%")
        chart(fig, 360)

    st.subheader("Sanity check: does the optimiser favour weak or expensive names?")
    top = W["D - Max Sharpe"].sort_values(ascending=False).head(5)
    chk = pd.DataFrame({"Max-Sharpe weight": top, "Valuation": VAL["Conclusion"].reindex(top.index),
                        "Upside": VAL["Upside"].reindex(top.index),
                        "ROE": INFO["returnOnEquity"].reindex(top.index),
                        "Conviction": [ss.conviction.get(t, 3) for t in top.index]})
    table(chk.reset_index().rename(columns={"index": "Ticker"}), pct=["Max-Sharpe weight", "Upside", "ROE"])
    flags = chk[(chk["Valuation"] == "Overvalued") | (chk["ROE"] < 0.1)]
    if len(flags):
        st.warning(f"The max-Sharpe optimiser puts large weights on {', '.join(flags.index)}, which screen as overvalued "
                   "or low-quality. Optimisers maximise past risk-adjusted return and amplify estimation error — this is why "
                   "we anchor the final decision on the research-driven portfolio and use optimisation as a cross-check.")
    else:
        st.success("None of the five largest max-Sharpe positions screen as overvalued or low-quality.")


def page_risk():
    header(8, "Portfolio Risk Management & Stress Testing", 10, "What could cause your entire investment strategy to fail?")
    port = st.segmented_control("Portfolio to stress", PORTS, default=PORTS[1]) or PORTS[1]
    w = W[port]
    sens = E.factor_sensitivities(hpx, bench_px.loc[hpx.index[0]:], factor_px())
    pe = INFO["forwardPE"].where(INFO["forwardPE"] > 0).fillna(INFO["trailingPE"])
    tabs = st.tabs(["Scenario stress tests", "Correlation breakdown", "Historical stress", "Reverse stress test",
                    "Vulnerabilities & mitigation"])
    with tabs[0]:
        st.markdown("**Methodology.** Each stock's sensitivity to a risk factor is estimated by weekly OLS regression "
                    f"over {years} years (market = {BENCH}, technology = XLK, financials = XLF, oil = USO, rates = weekly "
                    "change in the 10-year Treasury yield). A hypothetical shock is translated into each stock's loss as "
                    "*β(stock, factor) × shock*, so losses differ by stock rather than being applied uniformly. "
                    "Earnings recession uses market beta as an earnings-cyclicality proxy at constant P/E; valuation "
                    "compression scales the P/E shock by each stock's P/E relative to the universe median "
                    "(expensive stocks de-rate more).")
        c = st.columns(5)
        shocks = {
            "mkt": c[0].number_input("Equity market %", -60.0, 0.0, -25.0, 1.0) / 100,
            "rate_pp": c[1].number_input("Rates +bp", 0, 500, 200, 25) / 100,
            "tech": c[2].number_input("Tech equities %", -70.0, 0.0, -35.0, 1.0) / 100,
            "fin": c[3].number_input("Financials %", -70.0, 0.0, -30.0, 1.0) / 100,
            "oil": c[4].number_input("Crude oil %", 0.0, 150.0, 50.0, 5.0) / 100,
            "infl_pp": c[0].number_input("Inflation +pp", 0.0, 8.0, 3.0, 0.5),
            "infl_pass": c[1].number_input("Yield pass-through of inflation", 0.0, 1.5, 0.5, 0.1),
            "infl_oil": c[2].number_input("Oil move with inflation %", 0.0, 100.0, 25.0, 5.0) / 100,
            "infl_mkt": c[3].number_input("Equity move with inflation %", -40.0, 0.0, -10.0, 1.0) / 100,
            "eps": c[4].number_input("Earnings %", -50.0, 0.0, -20.0, 1.0) / 100,
            "pe": c[4].number_input("P/E multiples %", -60.0, 0.0, -25.0, 1.0) / 100,
        }
        combo = st.multiselect("Combined crisis = compounding of", [
            "Global recession", "Interest rate shock", "Technology correction", "Financial crisis", "Inflation shock",
            "Energy crisis", "Earnings recession", "Valuation compression"],
            default=["Global recession", "Interest rate shock", "Valuation compression"])
        IMP = E.scenario_impacts(sens.reindex(H), pe.reindex(H), shocks, combo)
        port_loss = pd.DataFrame({p: IMP.T @ W[p] for p in PORTS})
        disp = port_loss.copy()
        disp[f"{port.split(' - ')[0]} loss $"] = port_loss[port] * CAPITAL
        table(disp.reset_index().rename(columns={"index": "Scenario"}), pct=PORTS,
              money=[f"{port.split(' - ')[0]} loss $"])
        l, r = st.columns([1, 1.2])
        with l:
            d = port_loss[port].sort_values()
            fig = go.Figure(go.Bar(x=d.values, y=d.index, orientation="h",
                                   marker_color=[RED if v < -0.2 else (GOLD if v < -0.1 else TEAL) for v in d.values],
                                   text=[f"{v:.1%} (${v * CAPITAL / 1e6:,.2f}m)" for v in d.values], textposition="outside"))
            fig.update_layout(title=f"{port}: estimated scenario P&L", xaxis_tickformat=".0%",
                              xaxis_range=[min(d.min() * 1.5, -0.05), max(d.max() * 1.5, 0.05)])
            chart(fig, 420)
        with r:
            fig = px.imshow(IMP, text_auto=".0%", color_continuous_scale="RdYlGn", zmin=-0.5, zmax=0.2, aspect="auto")
            fig.update_layout(title="Stock-level estimated impact")
            chart(fig, 420)
        with st.expander("Estimated factor sensitivities (weekly OLS betas)"):
            table(sens.reindex(H).reset_index().rename(columns={"index": "Ticker"}), num=list(sens.columns))
            st.caption("'10Y yield' beta = % stock move per +1pp change in the 10-year yield.")
        ss["_stress"] = port_loss
    with tabs[1]:
        rho = st.slider("Stressed pairwise correlation", 0.3, 1.0, 0.85, 0.05)
        vm = st.slider("Volatility multiplier in crisis", 1.0, 3.0, 1.5, 0.1)
        cov_d = R.cov().values
        rows = []
        for p in PORTS:
            base, co, both = E.stressed_var(cov_d, W[p].values, rho, vm)
            rows.append({"Portfolio": p, "1M VaR 95% (historical corr.)": base,
                         f"1M VaR 95% (corr = {rho:.2f})": co, f"… and vol × {vm:.1f}": both,
                         "Diversification benefit lost": co / base - 1})
        CB = pd.DataFrame(rows)
        table(CB, pct=list(CB.columns[1:]))
        avg_c = (R.corr().values.sum() - len(H)) / (len(H) * (len(H) - 1))
        st.markdown(f"Average pairwise correlation today: **{avg_c:.2f}**. When correlations jump toward {rho:.2f} — as "
                    "they typically do in crises — the diversification benefit shrinks and one-month 95% VaR rises as shown. "
                    f"For {port}, that is ≈ ${CB.set_index('Portfolio').loc[port].iloc[2] * CAPITAL:,.0f} at risk per month.")
        roll = R.rolling(126).corr().groupby(level=0).apply(
            lambda m: (m.values.sum() - len(H)) / (len(H) * (len(H) - 1)) if m.shape[0] == len(H) else np.nan)
        fig = go.Figure(go.Scatter(x=roll.index, y=roll.values, line=dict(color=NAVY)))
        fig.update_layout(title="Rolling 6-month average pairwise correlation of holdings")
        chart(fig, 320)
    with tabs[2]:
        long_t = tuple(sorted(set(H) | set(E.SECTOR_ETF.values()) | {BENCH, "SPY"}))
        LP, _ = c_prices(long_t, "2007-01-01")
        bcol = BENCH if BENCH in LP and LP[BENCH].notna().sum() > 3000 else "SPY"
        Rp, flags = E.proxied_returns(LP, H, SECT, bcol)
        br = LP[bcol].pct_change()
        EP = E.episode_table(Rp, H, w.values, br, flags)
        table(EP, pct=["Portfolio return", "Benchmark return", "Portfolio max drawdown"], money=["Loss on $10m"])
        st.caption("Where a holding was not listed (or its data starts later), its sector SPDR ETF is used as a proxy; "
                   "if that ETF did not exist either (e.g. XLC before 2018), the S&P 500 is used. Current weights are "
                   "applied retrospectively — this is a hypothetical, not an actual track record.")
        if len(EP):
            fig = go.Figure()
            fig.add_bar(x=EP["Episode"], y=EP["Portfolio return"], name=port, marker_color=PCOL[port])
            fig.add_bar(x=EP["Episode"], y=EP["Benchmark return"], name="S&P 500", marker_color="#555")
            fig.update_layout(title="Historical crisis episodes", yaxis_tickformat=".0%", barmode="group")
            chart(fig, 360)
        ss["_long"] = (Rp, br)
    with tabs[3]:
        st.markdown("Which shocks would be needed to lose **$1m (10%)**, **$2m (20%)** and **$3m (30%)**?")
        s_p = (sens.reindex(H).fillna(0).T @ w)
        pe_rel = (pe.reindex(H) / pe.median()).clip(0.5, 1.75).fillna(1)
        pe_p = float(pe_rel @ w)
        rows = []
        for L in [0.10, 0.20, 0.30]:
            mk = -L / s_p["Market"] if s_p["Market"] > 0 else np.nan
            tk = -L / s_p["XLK"] if s_p["XLK"] > 0 else np.nan
            yld = -L / s_p["10Y yield"] if s_p["10Y yield"] < 0 else np.nan
            pec = -L / pe_p
            combo_m = -L / 2 / s_p["Market"] if s_p["Market"] > 0 else np.nan
            rows.append({"Loss target": f"{L:.0%} (${L * 10:.0f}m)",
                         "Equity market fall alone": mk, "Tech sector fall alone": tk,
                         "Rate rise alone (pp)": yld, "P/E compression alone": pec,
                         "Combo: market fall + P/E compression (half each)": f"{combo_m:.0%} mkt + {-L / 2 / pe_p:.0%} P/E"})
        RS = pd.DataFrame(rows)
        table(RS, pct=["Equity market fall alone", "Tech sector fall alone", "P/E compression alone"],
              num=["Rate rise alone (pp)"])
        st.caption(f"Portfolio factor betas: market {s_p['Market']:.2f}, tech {s_p['XLK']:.2f}, financials {s_p['XLF']:.2f}, "
                   f"oil {s_p['Oil']:.2f}, rates {s_p['10Y yield']:.3f} per pp. 'n/a' means that factor alone cannot "
                   "plausibly produce the loss given the estimated sign.")
        if "_long" in ss:
            Rp, br = ss["_long"]
            pr = Rp[H].fillna(0) @ w.values
            roll = (1 + pr).rolling(252).apply(np.prod, raw=True) - 1
            broll = (1 + br.fillna(0)).rolling(252).apply(np.prod, raw=True) - 1
            freq = pd.DataFrame({"Loss threshold": ["≥10%", "≥20%", "≥30%"],
                                 "Portfolio: share of 12-month windows": [(roll <= -x).mean() for x in (0.1, 0.2, 0.3)],
                                 "S&P 500: share of 12-month windows": [(broll <= -x).mean() for x in (0.1, 0.2, 0.3)]})
            st.markdown("**Empirical check since 2007 (with sector proxies)** — how often has a rolling 12-month loss of "
                        "this size actually happened?")
            table(freq, pct=list(freq.columns[1:]))
        else:
            st.caption("Open the 'Historical stress' tab once to add the empirical frequency check.")
    with tabs[4]:
        PL = ss.get("_stress")
        worst = PL[port].idxmin() if PL is not None else None
        contrib = (w * VOLS.reindex(H)).sort_values(ascending=False)
        C_ = COV.values
        wv = w.values
        mrc = wv * (C_ @ wv) / (wv @ C_ @ wv)
        rc = pd.Series(mrc, index=H).sort_values(ascending=False)
        l, r = st.columns(2)
        with l:
            fig = go.Figure(go.Bar(x=rc.index, y=rc.values, marker_color=NAVY))
            fig.update_layout(title="Risk contribution (% of portfolio variance)", yaxis_tickformat=".0%")
            chart(fig, 340)
        with r:
            secrc = rc.groupby(SECMAP).sum().sort_values(ascending=False)
            fig = go.Figure(go.Pie(labels=secrc.index, values=secrc.values, hole=0.5))
            fig.update_layout(title="Risk contribution by sector")
            chart(fig, 340)
        corr = R.corr()
        pairs = corr.where(np.triu(np.ones(corr.shape), 1).astype(bool)).stack().sort_values(ascending=False).head(5)
        st.markdown("**Key vulnerabilities (auto-generated from the analysis — review and expand)**")
        tech_like = sum(w[t] for t in H if SECMAP[t] in ("Information Technology", "Communication Services"))
        bullets = [
            f"Largest scenario loss: **{worst}** ({PL.loc[worst, port]:.1%}, ≈ ${PL.loc[worst, port] * CAPITAL:,.0f})." if worst else "",
            f"Top three risk contributors **{', '.join(rc.index[:3])}** account for {rc.iloc[:3].sum():.0%} of portfolio variance "
            f"with {w[rc.index[:3]].sum():.0%} of capital.",
            f"Hidden common exposure: technology + communication services = {tech_like:.0%} of capital; most-correlated pairs: "
            + ", ".join(f"{a}/{b_} ({v:.2f})" for (a, b_), v in pairs.items()) + ".",
            f"Portfolio beta {METRICS.loc['Beta', port]:.2f} — a broad market sell-off is the dominant risk; stock selection "
            "cannot fully offset it in a long-only, unlevered mandate.",
        ]
        for x in bullets:
            if x:
                st.markdown(f"- {x}")
        st.markdown("**Risk mitigation strategies**")
        st.markdown("""
- **Hard limits** — 15% stock / 30% sector caps enforced at every rebalance; threshold rebalancing at ±3pp drift.
- **Defensive sleeve** — keep ≥ 20% in staples, health care, utilities and energy, which behave differently in recession and inflation shocks.
- **Drawdown governance** — committee review at −10%; at −15% migrate toward the minimum-variance weights.
- **Valuation discipline** — trim positions trading >15% above fair value; staged entry when technicals look stretched.
- **Thesis triggers** — written invalidation events per stock (Phase 5) with a 10-day exit/downsize rule.
- **Correlation monitoring** — if average pairwise correlation rises above 0.6, raise defensives within caps.
- **Liquidity** — only large, liquid US stocks; up to 2% cash buffer for rebalancing.""")
        st.markdown("<div class='critical'><b>What could make the whole strategy fail?</b> A simultaneous de-rating of "
                    "AI/mega-cap growth (valuation compression) with a recession and higher-for-longer rates — the "
                    "combined crisis scenario — because the portfolio's growth names share a common valuation and "
                    "rate-sensitivity factor that correlations estimated in calm markets understate.</div>",
                    unsafe_allow_html=True)


def page_backtest():
    header(9, "Backtesting & Performance Evaluation", 5,
           "Does the portfolio demonstrate genuine investment robustness, or has it simply been optimised to perform "
           "well on historical data?")
    c = st.columns(3)
    split = c[0].slider("Training share (in-sample)", 0.5, 0.9, 0.7, 0.05)
    freq = c[1].selectbox("Rebalancing frequency", list(E.REB_RULE), index=1)
    cost = c[2].number_input("Transaction cost (bps per $ traded)", 0, 100, 10)
    cut = R.index[int(len(R) * split)]
    Rtr, Rte = R.loc[:cut], R.loc[cut:].iloc[1:]
    btr, bte = b.loc[Rtr.index], b.loc[Rte.index]
    mu_tr = E.expected_returns(Rtr, btr, rf, erp, mu_method)
    cov_tr = E.shrink_cov(Rtr, shrink)
    Wt = pd.DataFrame(index=H)
    Wt["A - Equal weight"] = W["A - Equal weight"]
    Wt["B - Research-driven"] = W["B - Research-driven"]
    Wt["C - Min variance"] = E.min_variance(cov_tr.values, SECT, max_w, max_s)
    Wt["D - Max Sharpe"] = E.max_sharpe(mu_tr.values, cov_tr.values, rf, SECT, max_w, max_s)
    st.markdown(f"In-sample: **{Rtr.index[0]:%b %Y} – {Rtr.index[-1]:%b %Y}** ({len(Rtr)} days) · "
                f"out-of-sample: **{Rte.index[0]:%b %Y} – {Rte.index[-1]:%b %Y}** ({len(Rte)} days). "
                "C and D are re-optimised on the training window only, then held (with rebalancing) through the test window.")
    ins, oos, stats_ = {}, {}, {}
    for p in PORTS:
        ins[p], _ = E.simulate(Rtr, Wt[p].values, freq, cost)
        oos[p], stats_[p] = E.simulate(Rte, Wt[p].values, freq, cost)
    ins["Benchmark"], oos["Benchmark"] = btr, bte
    INS, OOS = pd.DataFrame(ins), pd.DataFrame(oos)
    keys = ["CAGR", "Std deviation", "Sharpe ratio", "Sortino ratio", "Max drawdown", "Information ratio", "Jensen's alpha"]
    Mi, Mo = metrics_table(INS, btr).loc[keys], metrics_table(OOS, bte).loc[keys]
    comp = pd.concat({"In-sample": fmt_metrics(Mi), "Out-of-sample": fmt_metrics(Mo)})
    st.dataframe(comp, width="stretch")
    decay = pd.DataFrame({"Sharpe in-sample": Mi.loc["Sharpe ratio"], "Sharpe out-of-sample": Mo.loc["Sharpe ratio"]})
    decay["Decay"] = decay["Sharpe out-of-sample"] - decay["Sharpe in-sample"]
    l, r = st.columns([1.4, 1])
    with l:
        wl = (1 + OOS).cumprod() * CAPITAL
        fig = go.Figure([go.Scatter(x=wl.index, y=wl[c_], name=c_,
                                    line=dict(color=PCOL[c_], dash="dash" if c_ == "Benchmark" else None)) for c_ in wl])
        fig.update_layout(title=f"Out-of-sample growth of $10m (after {cost} bps costs, {freq.lower()} rebalancing)",
                          yaxis_tickprefix="$", yaxis_tickformat=",.0f")
        chart(fig, 400)
    with r:
        fig = go.Figure()
        fig.add_bar(x=decay.index, y=decay["Sharpe in-sample"], name="In-sample", marker_color=SLATE)
        fig.add_bar(x=decay.index, y=decay["Sharpe out-of-sample"], name="Out-of-sample", marker_color=NAVY)
        fig.update_layout(title="Sharpe ratio: in-sample vs out-of-sample", barmode="group")
        chart(fig, 400)
    cs = pd.DataFrame(stats_).T
    table(cs.reset_index().rename(columns={"index": "Portfolio"}), money=["Transaction costs ($)", "Ending value ($)"],
          num=["Turnover (sum)"])
    biggest = decay["Decay"].idxmin()
    st.info(f"Largest Sharpe deterioration out-of-sample: **{biggest}** ({decay.loc[biggest, 'Decay']:+.2f}). "
            "A large drop signals overfitting to the training window; a stable ratio suggests more genuine robustness.")
    st.subheader("Bias disclosure")
    st.markdown("""
- **Retrospective simulation:** today's stock selection is applied to past data. Because we chose companies that exist and are successful *today*, results are **not** an unbiased historical strategy.
- **Survivorship bias:** delisted, acquired or failed companies are absent from the universe, which flatters historical returns.
- **Look-ahead bias:** Portfolio B uses current valuations and convictions; sector scores and screens use today's fundamentals. Only C and D are estimated strictly on the training window.
- **Overfitting:** optimisers fit noise in historical means/covariances; we mitigate with covariance shrinkage, a blended expected-return estimate, hard weight caps and the out-of-sample test above.
- **Costs & rebalancing:** costs are charged on initial purchase and on every rebalance (turnover × bps). Taxes, market impact and bid-ask spreads beyond the cost assumption are ignored.""")


def page_committee():
    header(10, "Investment Committee Recommendation", 5)
    choice = st.radio("Recommended portfolio", PORTS + ["Hybrid"], index=4, horizontal=True)
    if choice == "Hybrid":
        c = st.columns(4)
        bl = [c[i].slider(p, 0, 100, v, 5) for i, (p, v) in enumerate(zip(PORTS, [0, 50, 30, 20]))]
        bl = np.array(bl, float)
        bl = bl / bl.sum() if bl.sum() else np.array([0, 1, 0, 0.0])
        wf = W[PORTS].values @ bl
        wf = E.project(wf, SECT, max_w, max_s)
        label = "Hybrid (" + ", ".join(f"{int(x * 100)}% {p.split(' - ')[0]}" for x, p in zip(bl, PORTS) if x > 0) + ")"
    else:
        wf, label = W[choice].values, choice
    wf = pd.Series(wf, index=H)
    pr = R @ wf
    M = E.perf_metrics(pr, b, rf, CAPITAL)
    exp_r = float(wf @ MU)
    exp_v = float(np.sqrt(wf.values @ COV.values @ wf.values))
    c = st.columns(6)
    c[0].metric("Recommendation", label.split(" (")[0])
    c[1].metric("Expected return (model)", pct(exp_r))
    c[2].metric("Expected volatility", pct(exp_v))
    c[3].metric("Expected Sharpe", f"{(exp_r - rf) / exp_v:.2f}")
    c[4].metric("Hist. max drawdown", pct(M["Max drawdown"]))
    c[5].metric("Beta", f"{M['Beta']:.2f}")
    st.caption(label)

    l, r = st.columns([1.2, 1])
    with l:
        last_px = PX[H].ffill().iloc[-1]
        alloc = pd.DataFrame({"Sector": [SECMAP[t] for t in H], "Weight": wf, "Allocation $": wf * CAPITAL,
                              "Price": last_px, "Approx. shares": np.floor(wf * CAPITAL / last_px),
                              "Valuation": VAL["Conclusion"].reindex(H),
                              "Upside": VAL["Upside"].reindex(H)}).sort_values("Weight", ascending=False)
        table(alloc.reset_index().rename(columns={"index": "Ticker"}), pct=["Weight", "Upside"],
              money=["Allocation $"], num=["Price", "Approx. shares"])
        cash = CAPITAL - (alloc["Approx. shares"] * alloc["Price"]).sum()
        st.caption(f"Residual cash after whole-share rounding: ${cash:,.0f}.")
    with r:
        secs = sorted(set(SECT))
        fig = go.Figure(go.Sunburst(labels=secs + H,
                                    parents=[""] * len(secs) + [SECMAP[t] for t in H],
                                    values=[wf[[t for t in H if SECMAP[t] == s]].sum() for s in secs] + list(wf),
                                    branchvalues="total"))
        fig.update_layout(title="Allocation by sector and stock")
        chart(fig, 460)

    st.subheader("Investment rationale")
    sc = ss.scenarios
    probs = sc["Probability %"] / max(sc["Probability %"].sum(), 1)
    sw = sum(p_ * (rf + M["Beta"] * (m / 100 - rf)) for p_, m in zip(probs, sc["S&P 500 12m return %"]))
    st.markdown(f"""
- **Why this portfolio:** it balances fundamental conviction and valuation discipline (research-driven weights) with the
  statistical diversification of the optimised portfolios — consistent with a *moderate to moderately aggressive* client
  seeking risk-adjusted appreciation, rather than the single highest back-tested Sharpe ratio.
- **Expected risk and return:** model expected return **{exp_r:.1%}** with volatility **{exp_v:.1%}**; probability-weighted
  12-month return across the macro scenarios ≈ **{sw:.1%}**. Historical (simulated) CAGR {M['CAGR']:.1%}, max drawdown {M['Max drawdown']:.1%}.
- **Mandate fit:** {len(H)} stocks, {len(set(SECT))} sectors, max stock {wf.max():.1%}, max sector {wf.groupby(SECMAP).sum().max():.1%}, long-only, unlevered.""")
    stress = ss.get("_stress")
    if stress is not None:
        sl = E.scenario_impacts(E.factor_sensitivities(hpx, bench_px.loc[hpx.index[0]:], factor_px()).reindex(H),
                                (INFO["forwardPE"].where(INFO["forwardPE"] > 0).fillna(INFO["trailingPE"])).reindex(H),
                                {"mkt": -0.25, "rate_pp": 2, "tech": -0.35, "fin": -0.30, "oil": 0.5, "infl_pp": 3,
                                 "infl_pass": 0.5, "infl_oil": 0.25, "infl_mkt": -0.10, "eps": -0.2, "pe": -0.25},
                                ["Global recession", "Interest rate shock", "Valuation compression"]).T @ wf
        st.markdown("**Major vulnerabilities (mandatory scenarios):** " + "; ".join(
            f"{k} {v:.0%}" for k, v in sl.sort_values().head(4).items()))
    else:
        st.caption("Visit Phase 8 to add the stress-test summary here.")

    st.subheader("Portfolio monitoring framework")
    st.dataframe(C.MONITORING, hide_index=True, width="stretch")

    st.subheader("Prepared answers to committee challenge questions")
    top3 = wf.sort_values(ascending=False).head(3)
    top3_loss = (top3 * -0.30).sum()
    avg_corr = (R.corr().values.sum() - len(H)) / (len(H) * (len(H) - 1))
    weakest = VAL["Upside"].reindex(H).fillna(np.inf).idxmin()
    riskiest = (wf * VOLS.reindex(H)).idxmax()
    mv = METRICS["C - Min variance"]
    hints = {
        0: f"Historical (simulated) Sharpe {M['Sharpe ratio']:.2f} vs S&P 500 {METRICS['Benchmark']['Sharpe ratio']:.2f}; information ratio "
           f"{M['Information ratio']:.2f}. The ETF is ~{C.BENCH_SECTOR_WEIGHTS['Information Technology']:.0f}% tech; we cap any sector at {max_s:.0%}, "
           "adding valuation discipline and explicit downside controls. Be honest: after fees most active managers underperform.",
        1: f"Largest risk contributor by weight × volatility: **{riskiest}** (vol {VOLS[riskiest]:.0%}).",
        2: f"Weakest valuation support: **{weakest}** (upside {VAL.loc[weakest, 'Upside']:.0%}) — first candidate to trim.",
        3: f"Average pairwise correlation {avg_corr:.2f}; see Phase 8 'Vulnerabilities' for common factor exposures (growth/AI, rates).",
        4: f"If {', '.join(top3.index)} ({top3.sum():.0%} of capital) each fall 30%, the direct loss is {top3_loss:.1%} "
           f"(≈ ${top3_loss * CAPITAL:,.0f}) before any spill-over to other holdings.",
        5: f"We blend historical means with CAPM estimates ({mu_method}), shrink the covariance matrix ({shrink:.0%}) and test out-of-sample (Phase 9).",
        6: "See Phase 6: WACC × growth sensitivity grid and the share of value coming from the terminal period.",
        7: "See Phase 8 'Correlation breakdown': VaR under stressed correlations and volatility.",
        8: f"Min variance (hist. CAGR {mv['CAGR']:.1%}) lags in strong, momentum-led bull markets and when defensives "
           "are expensive or rate-sensitive (e.g. utilities/staples in a rate shock).",
        9: "Not automatically — we would test whether the shortfall comes from the thesis being wrong (change) or from "
           "style/valuation headwinds within expectations (stay disciplined), using the monitoring triggers above.",
        10: "The strongest counter-argument: concentration in high-multiple growth names that share an AI/valuation factor.",
        11: "Discuss as a team — explain any difference between personal risk appetite and the client's mandate.",
    }
    for i, q in enumerate(C.CHALLENGE_QUESTIONS):
        with st.expander(f"Q{i + 1}. {q}"):
            st.markdown(hints.get(i, ""))
            st.text_area("Team answer", key=f"qa_{i}", height=80)


def page_data():
    st.title("Data, methodology & export")
    st.subheader("Data sources")
    st.markdown(f"""
| Data | Source | Notes |
|---|---|---|
| Prices (dividend-adjusted), volume | Yahoo Finance via `yfinance` | daily, {R.index[0]:%d %b %Y} – {R.index[-1]:%d %b %Y} |
| Benchmark | `{BENCH}` (S&P 500 Total Return; SPY fallback) | |
| Fundamentals & statements | Yahoo Finance ({E.INFO_SOURCE["mode"]}) | snapshot at run time; cross-check with SEC EDGAR |
| Macro data | FRED, Federal Reserve Bank of St. Louis | {len(E.FRED_SERIES)} series |
| Sector proxies | SPDR sector ETFs (XLK, XLF, …) | stress tests & historical proxies |""")
    st.subheader("Key assumptions & limitations")
    st.markdown(f"""
- Risk-free rate {rf:.2%}; equity risk premium {erp:.2%}; expected returns: **{mu_method}**; covariance shrinkage {shrink:.0%}.
- Portfolio metrics assume constant weights (daily rebalancing); Phase 9 models drift, rebalancing and costs explicitly.
- Valuation inputs come from data-vendor snapshots and simplified models (2-stage DCF, Gordon DDM, multiples). They are sensitive to growth and discount-rate assumptions.
- Stress tests use linear factor betas; real crises are non-linear and correlations rise.
- Theses, sector scores, scenario probabilities and conviction scores are team judgements, editable in the app.""")
    st.subheader("AI usage disclosure (template)")
    st.text_area("Complete before submission", """AI tools used: …
Tasks performed by AI: e.g. code scaffolding for this dashboard, first drafts of thesis text.
How financial information was verified: e.g. cross-checked fundamentals against 10-K filings on SEC EDGAR.
How calculations were validated: e.g. recomputed Sharpe, beta and DCF values for two stocks in Excel.
Decisions made independently by the team: stock selection overrides, conviction scores, sector scores, final portfolio.""",
                 height=160)

    st.subheader("Export analytical workbook (Excel)")
    if st.button("Build workbook"):
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as xw:
            pd.DataFrame(ss.get("ips_text", {}), index=["IPS"]).T.to_excel(xw, sheet_name="IPS")
            W.assign(Sector=[SECMAP[t] for t in H]).to_excel(xw, sheet_name="Weights")
            (W * CAPITAL).to_excel(xw, sheet_name="Allocations $")
            METRICS.to_excel(xw, sheet_name="Metrics")
            VAL.to_excel(xw, sheet_name="Valuation")
            ss.sector_scores.to_excel(xw, sheet_name="Sector scores")
            ss.scenarios.to_excel(xw, sheet_name="Macro scenarios", index=False)
            if "_stress" in ss:
                ss["_stress"].to_excel(xw, sheet_name="Stress tests")
            R.corr().to_excel(xw, sheet_name="Correlation")
            pd.DataFrame({"Expected return": MU, "Volatility": VOLS}).to_excel(xw, sheet_name="Inputs mu-sigma")
            COV.to_excel(xw, sheet_name="Covariance (ann.)")
            pd.DataFrame(ss.theses, index=C.THESIS_QUESTIONS).T.reindex(H).to_excel(xw, sheet_name="Theses")
            hpx.to_excel(xw, sheet_name="Prices (adj.)")
        st.download_button("Download workbook (.xlsx)", buf.getvalue(), "equity_portfolio_workbook.xlsx",
                           "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")


ROUTER = dict(zip(PAGES, [page_overview, page_ips, page_macro, page_sectors, page_screening, page_company,
                          page_valuation, page_portfolio, page_risk, page_backtest, page_committee, page_data]))
ROUTER[page]()
st.markdown("<hr><span class='note'>Educational project for an equity analysis & portfolio management assignment. "
            "Not investment advice. Data: Yahoo Finance, FRED.</span>", unsafe_allow_html=True)
