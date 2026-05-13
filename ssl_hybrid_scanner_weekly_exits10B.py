#!/usr/bin/env python3
"""
╔══════════════════════════════════════════════════════════════╗
║          SSL HYBRID SCANNER  –  Weekly Timeframe             ║
║       Signals: EXIT LONG + EXIT SHORT + Weekly ATR Filter    ║
║          Universe: S&P500 + Nasdaq100  (>$10B cap)           ║
╚══════════════════════════════════════════════════════════════╝

SETUP (run once in terminal):
    pip install yfinance pandas numpy lxml

RUN:
    python3 ssl_hybrid_scanner_weekly_exits.py

SCHEDULE (Friday 30 min before close = 3:30 PM ET):
    Mac/Linux cron:   30 15 * * 5 /usr/bin/python3 /path/to/ssl_hybrid_scanner_weekly_exits.py

Author: Generated from SSL Hybrid Pine Script (Mihkel00)
"""

import yfinance as yf
import pandas as pd
import numpy as np
import warnings, time, os
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta

warnings.filterwarnings('ignore')

# ── CONFIGURATION ──────────────────────────────────────────────────────────────
OUTPUT_CSV      = "ssl_weekly_exits.csv"
LOOKBACK_DAYS   = 1200    # ~5 years of weekly bars for warmup
BATCH_SIZE      = 80
SLEEP_BETWEEN   = 0.3
MIN_BARS        = 80      # minimum weekly bars required

# ── WEEKLY OPTIMISED INDICATOR PARAMETERS ─────────────────────────────────────
# Weekly charts use shorter lengths since each bar = 5 daily bars
# Baseline HMA 20  ≈  Daily HMA 100 equivalent
# SSL2    JMA  5   ≈  same sensitivity, weekly noise-filtered
# Exit    HMA  5   ≈  fast exit on weekly = ~25 day exit
BASELINE_TYPE   = 'HMA';  BASELINE_LEN  = 20
SSL2_TYPE       = 'JMA';  SSL2_LEN      = 5
EXIT_TYPE       = 'HMA';  EXIT_LEN      = 5
ATR_LEN         = 14;     ATR_MULT      = 1.0
ATR_CRIT        = 0.9;    CHANNEL_MULT  = 0.2
JURIK_PHASE     = 3;      JURIK_POWER   = 1
RISK_LOOKBACK   = 100

# ── WEEKLY MINIMUM ATR TABLE ───────────────────────────────────────────────────
# Weekly ATR is ~2-3x daily ATR. Minimums scaled accordingly:
#   $10  – $50   →  min ATR $1.50   (~3–5% of price)
#   $50  – $150  →  min ATR $4.00   (~3–4%)
#   $150 – $500  →  min ATR $8.00   (~2–3%)
#   $500+        →  min ATR $20.00  (~1–2%)

def passes_atr_filter(close_price: float, atr_value: float) -> bool:
    if   close_price >= 500 and atr_value < 20.00: return False
    elif close_price >= 150 and atr_value <  8.00: return False
    elif close_price >=  50 and atr_value <  4.00: return False
    elif close_price >=  10 and atr_value <  1.50: return False
    return True

# ── MOVING AVERAGE FUNCTIONS ───────────────────────────────────────────────────

def wma(series: pd.Series, period: int) -> pd.Series:
    w = np.arange(1, period + 1, dtype=float)
    w /= w.sum()
    arr = series.values
    result = np.full(len(arr), np.nan)
    for i in range(period - 1, len(arr)):
        result[i] = np.dot(arr[i - period + 1 : i + 1], w)
    return pd.Series(result, index=series.index)


def hma(series: pd.Series, period: int) -> pd.Series:
    half  = max(int(period / 2), 1)
    sqrtp = max(int(round(np.sqrt(period))), 1)
    return wma(2 * wma(series, half) - wma(series, period), sqrtp)


def ema_s(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()


def jma(series: pd.Series, period: int,
        phase: int = 3, power: int = 1) -> pd.Series:
    pr  = 0.5 if phase < -100 else (2.5 if phase > 100 else phase / 100 + 1.5)
    bj  = 0.45 * (period - 1) / (0.45 * (period - 1) + 2)
    aj  = bj ** power
    arr = series.values
    n   = len(arr)
    res = np.full(n, np.nan)
    e0 = e1 = e2 = 0.0
    started = False
    for i in range(n):
        v = arr[i]
        if np.isnan(v): continue
        if not started:
            e0 = v; e1 = 0.0; e2 = 0.0; res[i] = v; started = True; continue
        prev = res[i - 1] if (i > 0 and not np.isnan(res[i - 1])) else v
        e0n  = (1 - aj) * v  + aj * e0
        e1n  = (v - e0n) * (1 - bj) + bj * e1
        e2n  = (e0n + pr * e1n - prev) * (1 - aj) ** 2 + aj ** 2 * e2
        res[i] = e2n + prev
        e0, e1, e2 = e0n, e1n, e2n
    return pd.Series(res, index=series.index)


def get_ma(ma_type: str, series: pd.Series, period: int,
           phase: int = 3, power: int = 1) -> pd.Series:
    t = ma_type.upper()
    if t == 'HMA': return hma(series, period)
    if t == 'JMA': return jma(series, period, phase, power)
    if t == 'EMA': return ema_s(series, period)
    if t == 'WMA': return wma(series, period)
    if t == 'SMA': return series.rolling(period).mean()
    return hma(series, period)


# ── SSL HYBRID SIGNAL CALCULATION (WEEKLY) ────────────────────────────────────

def calculate_signals(df: pd.DataFrame):
    """
    Checks for both EXIT LONG and EXIT SHORT on the most recent weekly bar.
    Returns a dict if either signal fired, otherwise None.
    """
    if len(df) < MIN_BARS:
        return None

    close = df['Close'].astype(float)
    high  = df['High'].astype(float)
    low   = df['Low'].astype(float)

    # ── ATR ──
    pc  = close.shift(1)
    tr  = pd.concat([(high - low),
                     (high - pc).abs(),
                     (low  - pc).abs()], axis=1).max(axis=1)
    atr = wma(tr, ATR_LEN)

    # ── Baseline ──
    BBMC    = get_ma(BASELINE_TYPE, close, BASELINE_LEN, JURIK_PHASE, JURIK_POWER)
    rangema = ema_s(tr, BASELINE_LEN)

    # ── SSL2 (JMA on High/Low) ──
    maH2 = get_ma(SSL2_TYPE, high, SSL2_LEN, JURIK_PHASE, JURIK_POWER)
    maL2 = get_ma(SSL2_TYPE, low,  SSL2_LEN, JURIK_PHASE, JURIK_POWER)
    hlv2 = pd.Series(np.where(close > maH2, 1,
                     np.where(close < maL2, -1, np.nan)),
                     index=close.index).ffill().fillna(0)
    ssl2 = pd.Series(np.where(hlv2 < 0, maH2, maL2), index=close.index)

    # ── Exit Line (HMA on High/Low) ──
    exH = get_ma(EXIT_TYPE, high, EXIT_LEN, JURIK_PHASE, JURIK_POWER)
    exL = get_ma(EXIT_TYPE, low,  EXIT_LEN, JURIK_PHASE, JURIK_POWER)
    hlv3 = pd.Series(np.where(close > exH, 1,
                     np.where(close < exL, -1, np.nan)),
                     index=close.index).ffill().fillna(0)
    sslExit = pd.Series(np.where(hlv3 < 0, exH, exL), index=close.index)

    # ── ATR Percentile ──
    atr_pct = atr.rolling(RISK_LOOKBACK).apply(
        lambda x: float((x[:-1] < x[-1]).sum()) / max(len(x) - 1, 1) * 100,
        raw=True)

    # ── Signal detection ──
    c0, c1   = float(close.iloc[-1]),   float(close.iloc[-2])
    se0, se1 = float(sslExit.iloc[-1]), float(sslExit.iloc[-2])

    exit_long  = (c1 >= se1) and (c0 < se0)   # price crosses BELOW sslExit
    exit_short = (c1 <= se1) and (c0 > se0)   # price crosses ABOVE sslExit

    triggered = []
    if exit_long:  triggered.append('EXIT LONG')
    if exit_short: triggered.append('EXIT SHORT')

    if not triggered:
        return None

    # ── Minimum weekly ATR filter ──
    atr_v = float(atr.iloc[-1])
    if not passes_atr_filter(c0, atr_v):
        return None

    # ── Risk metadata ──
    atr_p   = float(atr_pct.iloc[-1])
    atr_p   = atr_p if not np.isnan(atr_p) else 50.0
    risk    = "High" if atr_p > 75 else ("Low" if atr_p < 25 else "Normal")
    dist    = abs(c0 - float(BBMC.iloc[-1])) / atr_v if atr_v else 0
    entry_d = "Near" if dist < 1 else ("Extended" if dist < 2 else "Far")

    return {
        'Signal':     ', '.join(triggered),
        'Close':      round(c0, 2),
        'Baseline':   round(float(BBMC.iloc[-1]), 2),
        'SSL Exit':   round(se0, 2),
        'SSL2':       round(float(ssl2.iloc[-1]), 2),
        'ATR (Wkly)': round(atr_v, 3),
        'Vol %ile':   round(atr_p, 1),
        'Risk':       risk,
        'Entry Dist': entry_d,
    }


# ── TICKER FETCHER ─────────────────────────────────────────────────────────────

def get_tickers():
    tickers = set()

    sources = [
        ('S&P 500', 'https://en.wikipedia.org/wiki/List_of_S%26P_500_companies', 0, 'Symbol'),
    ]
    for name, url, idx, col in sources:
        try:
            t = pd.read_html(url, storage_options={"User-Agent": "Mozilla/5.0"})[idx][col].tolist()
            tickers.update(t)
            print(f"  ✓  {name:<12} {len(t):>4} tickers")
        except Exception as e:
            print(f"  ✗  {name:<12} fetch failed ({e})")

    try:
        tables = pd.read_html('https://en.wikipedia.org/wiki/Nasdaq-100',
                              storage_options={"User-Agent": "Mozilla/5.0"})
        for t2 in tables:
            if 'Ticker' in t2.columns:
                tickers.update(t2['Ticker'].tolist())
                print(f"  ✓  {'Nasdaq 100':<12} {len(t2):>4} tickers")
                break
    except Exception as e:
        print(f"  ✗  Nasdaq 100   fetch failed ({e})")

    FALLBACK = [
        'AAPL','MSFT','NVDA','AMZN','GOOGL','GOOG','META','TSLA','BRK-B','JPM',
        'V','UNH','XOM','JNJ','WMT','MA','PG','ORCL','HD','CVX','MRK','ABBV',
        'KO','BAC','PEP','AVGO','LLY','TMO','CSCO','ACN','MCD','NFLX','ABT',
        'CRM','COST','AMD','ADBE','DHR','NEE','LIN','INTC','DIS','WFC','CMCSA',
        'TXN','VZ','PM','BMY','QCOM','RTX','UPS','HON','AMGN','SBUX','IBM',
        'GE','LOW','INTU','CAT','ELV','SPGI','AXP','GS','BLK','NOW','AMAT',
        'DE','MDT','GILD','BKNG','ISRG','ADI','REGN','PLD','AMT','COP','MU',
        'VRTX','SLB','MDLZ','LRCX','MMC','TJX','ZTS','CB','SO','DUK','USB',
        'TGT','KLAC','CI','SHW','PNC','ETN','SNPS','ICE','APD','EMR','NOC',
        'MO','BSX','AON','HCA','WM','ITW','CDNS','FCX','CL','MCO','CME',
        'MSI','EW','ORLY','ADP','F','GM','NXPI','MCHP','FTNT','PANW','CRWD',
        'DDOG','SNOW','PLTR','UBER','LYFT','ABNB','DASH','ZM','DOCU','TWLO',
        'NET','MDB','TEAM','HUBS','WDAY','OKTA','ZS','SPLK','COUP','PATH',
    ]
    if not tickers:
        print("  ⚠  Using hardcoded fallback list")
        tickers.update(FALLBACK)

    cleaned = []
    for t in tickers:
        t = str(t).replace('.', '-').strip().upper()
        if 1 <= len(t) <= 6:
            cleaned.append(t)
    return sorted(set(cleaned))


# ── MARKET CAP FILTER ─────────────────────────────────────────────────────────

MIN_MARKET_CAP  = 10_000_000_000   # $10 billion
CAP_WORKERS     = 30               # parallel threads for market-cap checks

def filter_by_market_cap(tickers: list, min_cap: float = MIN_MARKET_CAP) -> list:
    """
    Returns only tickers whose market cap is >= min_cap.
    Uses yfinance fast_info fetched in parallel for speed.
    """
    total = len(tickers)
    print(f"\n  Filtering {total} tickers by market cap ≥ $10B (parallel, {CAP_WORKERS} workers)...")

    def check(ticker):
        try:
            mc = yf.Ticker(ticker).fast_info['market_cap']
            return ticker if (mc and mc >= min_cap) else None
        except Exception:
            return None

    qualified = []
    done = 0
    with ThreadPoolExecutor(max_workers=CAP_WORKERS) as ex:
        futures = {ex.submit(check, t): t for t in tickers}
        for fut in as_completed(futures):
            done += 1
            result = fut.result()
            if result:
                qualified.append(result)
            if done % 100 == 0 or done == total:
                print(f"    [{done:>4}/{total}]  {len(qualified)} pass so far")

    return sorted(qualified)


# ── MAIN ───────────────────────────────────────────────────────────────────────

def main():
    print("╔══════════════════════════════════════════════════════════════╗")
    print("║          SSL HYBRID SCANNER  –  Weekly Timeframe             ║")
    print("║       Signals: EXIT LONG + EXIT SHORT + Weekly ATR Filter    ║")
    print(f"║  Run: {datetime.now().strftime('%Y-%m-%d  %H:%M:%S')}                                  ║")
    print("╚══════════════════════════════════════════════════════════════╝\n")
    print("  Weekly ATR minimums:  $10-50 → $1.50  |  $50-150 → $4.00")
    print("                       $150-500 → $8.00  |  $500+ → $20.00\n")
    print("  Indicator settings:   Baseline HMA 20  |  SSL2 JMA 5  |  Exit HMA 5\n")

    print("Fetching ticker universe...")
    tickers = get_tickers()
    print(f"\n  → Raw unique tickers: {len(tickers)}")

    tickers = filter_by_market_cap(tickers)
    print(f"  → After $10B cap filter: {len(tickers)}\n")

    end_date   = datetime.now()
    start_date = end_date - timedelta(days=LOOKBACK_DAYS)

    results   = []
    failed    = 0
    total_bat = (len(tickers) + BATCH_SIZE - 1) // BATCH_SIZE

    print(f"Downloading & scanning ({total_bat} batches of {BATCH_SIZE})...\n")

    for b_idx, i in enumerate(range(0, len(tickers), BATCH_SIZE)):
        batch = tickers[i : i + BATCH_SIZE]

        try:
            raw = yf.download(
                batch,
                start       = start_date,
                end         = end_date,
                interval    = '1wk',
                group_by    = 'ticker',
                auto_adjust = True,
                progress    = False,
                threads     = True,
            )

            for ticker in batch:
                try:
                    df = raw[ticker] if len(batch) > 1 else raw
                    df = df[['Open','High','Low','Close','Volume']].dropna()
                    sig = calculate_signals(df)
                    if sig:
                        sig['Ticker'] = ticker
                        results.append(sig)
                except Exception:
                    failed += 1

            done = min(i + BATCH_SIZE, len(tickers))
            print(f"  Batch {b_idx+1:>3}/{total_bat}  [{done:>4}/{len(tickers)} tickers]"
                  f"  →  {len(results)} signal(s) found so far")
            time.sleep(SLEEP_BETWEEN)

        except Exception as e:
            print(f"  Batch {b_idx+1} ERROR: {e}")
            failed += len(batch)

    # ── Results ──────────────────────────────────────────────────────────────
    print("\n" + "═" * 75)
    print(f"  SCAN COMPLETE  |  {len(results)} signal(s) found  |  {failed} ticker(s) failed")
    print("═" * 75)

    if results:
        cols = ['Ticker', 'Signal', 'Close', 'Baseline', 'SSL Exit', 'SSL2',
                'ATR (Wkly)', 'Vol %ile', 'Risk', 'Entry Dist']
        df_out = (pd.DataFrame(results)[cols]
                    .sort_values(['Signal', 'Ticker'])
                    .reset_index(drop=True))

        # ── Print with separator between signal groups ────────────────────
        long_rows  = df_out[df_out['Signal'].str.contains('EXIT LONG')]
        short_rows = df_out[df_out['Signal'].str.contains('EXIT SHORT')]
        header     = df_out.to_string(index=False).splitlines()[0]
        sep        = '─' * len(header)

        print()
        if not long_rows.empty and not short_rows.empty:
            print(header)
            print(long_rows.to_string(index=False, header=False))
            print(sep)
            print(short_rows.to_string(index=False, header=False))
        else:
            print(df_out.to_string(index=False))

        df_out.to_csv(OUTPUT_CSV, index=False)
        print(f"\n  ✓  Results saved → {os.path.abspath(OUTPUT_CSV)}")

        print("\n  SUMMARY:")
        for sig_type in ['EXIT LONG', 'EXIT SHORT']:
            subset = df_out[df_out['Signal'].str.contains(sig_type)]
            if len(subset):
                print(f"    {sig_type:<15}  {len(subset):>3} stocks:  "
                      f"{', '.join(subset['Ticker'].tolist())}")
    else:
        print("\n  No EXIT LONG or EXIT SHORT signals on the last completed weekly bar.")

    print()


if __name__ == '__main__':
    main()
