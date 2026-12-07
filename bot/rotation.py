"""Coin rotation (cross-sectional momentum).

Every day (or every few days) rank the coins by how much they rose over the last
N days. Buy the strongest, optionally short the weakest, and sit in cash when the
market filter says the whole market is weak.

No lookahead: positions are decided with daily CLOSES up to day t and are held
from the OPEN of day t+1 to the OPEN of day t+2. Rotation trades are MARKET orders
(taker fee + slippage) on every change of position.

The parameter grid is small on purpose (240 combinations), the winner is picked on
training + validation only, and the hidden test is just reported.
"""
import itertools
import json

import numpy as np
import pandas as pd

from . import config as C
from .fetch import path_for

LOOKBACKS = [3, 7, 14, 30, 60]
LONGS = [1, 2, 3]
SHORTS = [0, 1, 2]
FILTERS = ["none", "btc_ema50", "btc_ema200", "breadth"]
REBALANCE = [1, 3, 7]
SIZING = ["equal", "invvol"]     # equal weights, or calmer coins get bigger weights
UNIVERSE = ["core5", "all", "top10"]   # 5 core coins, all coins, or the 10 most traded at that time
CORE5 = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "DOGEUSDT"]
# Exit rules tried on the winner (kept only if they clearly help on train + validation).
# All are checked on the daily close and executed at the next open.
STOPS = [0, 0.10, 0.15, 0.25]     # stop-loss: loss since entry
TAKES = [0, 0.20, 0.40, 0.80]     # take-profit: gain since entry
TRAILS = [0, 0.15, 0.25]          # trailing stop: drop from the best close since entry
MOMX = [0, 1]                     # exit early when the coin's own momentum flips sign
KEYS = ["lookback", "longs", "short", "filter", "rebalance", "sizing", "universe",
        "stop", "take", "trail", "mom_exit"]
LIVE_VERSION = 5
# The live settings, chosen by hand (the original 5-coin rotation) with a 10% stop-loss
# checked on every daily close. Set to None to let the search pick (slow, ~5 minutes).
FIXED_LIVE = (30, 2, 1, "none", 3, "equal", "core5", 0.10, 0, 0, 0)
FILTER_AR = {"none": "بدون فلتر", "btc_ema50": "BTC فوق EMA 50 يوم",
             "btc_ema200": "BTC فوق EMA 200 يوم", "breadth": "متوسط زخم السوق إيجابي"}


def daily_panel():
    """Daily candles (00:00 UTC) for every rotation coin that has data."""
    opens, closes, vols = {}, {}, {}
    for s in C.ROTATION_SYMBOLS:
        p = path_for(s, "1d")
        if not p.exists():
            continue
        df = pd.read_csv(p)
        if df.empty:
            continue
        idx = pd.to_datetime(df["time"], unit="ms", utc=True)
        opens[s] = pd.Series(df["open"].to_numpy(float), index=idx)
        closes[s] = pd.Series(df["close"].to_numpy(float), index=idx)
        vols[s] = pd.Series((df["volume"] * df["close"]).to_numpy(float), index=idx)   # in USDT
    o = pd.DataFrame(opens).sort_index()
    c = pd.DataFrame(closes).sort_index()
    dv = pd.DataFrame(vols).sort_index().reindex(c.index)
    return o, c, dv


def prepare(o, c, dv):
    """Things every setting needs, computed once. All use data up to each day's close only."""
    listed = (c.notna().cumsum() >= 30).to_numpy()
    vol = c.pct_change().rolling(30, min_periods=20).std().to_numpy()
    dv30 = dv.rolling(30, min_periods=20).mean().to_numpy()
    rank = np.full(c.shape, np.inf)                       # 0 = most traded coin that day
    for t in range(len(c)):
        ok = np.flatnonzero(np.isfinite(dv30[t]) & listed[t])
        rank[t, ok[np.argsort(-dv30[t, ok])]] = np.arange(len(ok))
    btc = c["BTCUSDT"]
    core = np.array([col in CORE5 for col in c.columns])
    return {"o": o, "c": c, "C": c.to_numpy(), "O": o.to_numpy(), "listed": listed, "vol": vol, "rank": rank, "core": core,
            "ema50": (btc > btc.ewm(span=50, adjust=False, min_periods=50).mean()).to_numpy(),
            "ema200": (btc > btc.ewm(span=200, adjust=False, min_periods=200).mean()).to_numpy(),
            "mom": {}}


def weights_for(params, P):
    L, k, short, filt, R, sizing, univ, stop, take, trail, momx = params
    c = P["c"]
    if L not in P["mom"]:
        P["mom"][L] = np.where(P["listed"], (c / c.shift(L) - 1).to_numpy(), np.nan)
    M = P["mom"][L]
    T, N = M.shape
    if filt == "btc_ema50":
        okv = P["ema50"]
    elif filt == "btc_ema200":
        okv = P["ema200"]
    elif filt == "breadth":
        okv = pd.DataFrame(M).mean(axis=1).to_numpy() > 0
    else:
        okv = np.ones(T, bool)
    W = np.zeros((T, N))
    prev = np.zeros(N)
    entry = np.full(N, np.nan)
    best = np.full(N, np.nan)        # best close in our favour since entry (for the trailing stop)
    entry_t = np.full(N, -1)
    closes = []                      # every closed position: day, coin, why, entry and exit reference
    Cl, Op, vol, rank = P["C"], P["O"], P["vol"], P["rank"]
    for t in range(T):
        if t % R == 0:
            row = M[t]
            ok = np.isfinite(row)
            if univ == "top10":
                ok &= rank[t] < 10
            elif univ == "core5":
                ok &= P["core"]
            avail = np.flatnonzero(ok)
            w = np.zeros(N)
            if len(avail) >= 3:
                order = avail[np.argsort(row[avail])]          # weakest ... strongest
                longs = [i for i in order[::-1][:k] if row[i] > 0] if okv[t] else []
                shorts = [i for i in order[:short] if row[i] < 0 and i not in longs]
                picks = longs + shorts
                if picks:
                    if sizing == "invvol":
                        iv = np.array([1 / vol[t, i] if np.isfinite(vol[t, i]) and vol[t, i] > 0 else np.nan for i in picks])
                        iv = np.where(np.isfinite(iv), iv, np.nanmean(iv) if np.isfinite(iv).any() else 1.0)
                        sz = iv / iv.sum()
                    else:
                        sz = np.full(len(picks), 1 / len(picks))
                    for i, z in zip(picks, sz):
                        w[i] = z if i in longs else -z
        else:
            w = prev.copy()
        held = (w != 0) & (np.sign(w) == np.sign(prev)) & np.isfinite(entry)
        if held.any() and (stop or take or trail or momx):
            hi = np.flatnonzero(held)
            sg = np.sign(w[hi])
            px = Cl[t, hi]
            pnl = sg * (px / entry[hi] - 1)
            best[hi] = np.where(sg > 0, np.fmax(best[hi], px), np.fmin(best[hi], px))
            out = np.zeros(len(hi), bool)
            why = np.array([""] * len(hi), dtype=object)
            if momx:
                m = sg * M[t, hi] < 0
                why[m] = "momentum"
            if trail:
                m = sg * (px / best[hi] - 1) <= -trail
                why[m] = "trail"
            if take:
                m = pnl >= take
                why[m] = "take"
            if stop:
                m = pnl <= -stop
                why[m] = "stop"
            out = why != ""
            for i_, r_ in zip(hi[out], why[out]):
                closes.append({"t": t, "j": int(i_), "why": r_, "entry": float(entry[i_]), "close": float(Cl[t, i_]),
                               "side": int(np.sign(w[i_])), "entry_t": int(entry_t[i_])})
            w[hi[out]] = 0
        dropped = (prev != 0) & (np.sign(w) != np.sign(prev)) & np.isfinite(entry)
        for i_ in np.flatnonzero(dropped):
            if not any(x["t"] == t and x["j"] == i_ for x in closes[-N:]):
                closes.append({"t": t, "j": int(i_), "why": "signal", "entry": float(entry[i_]), "close": float(Cl[t, i_]),
                               "side": int(np.sign(prev[i_])), "entry_t": int(entry_t[i_])})
        new = (w != 0) & (np.sign(w) != np.sign(prev))
        if new.any():
            entry_t[new] = t
            nxt = Op[t + 1] if t + 1 < T else Cl[t]
            entry[new] = nxt[new]
            best[new] = nxt[new]
        entry[w == 0] = np.nan
        best[w == 0] = np.nan
        entry_t[w == 0] = -1
        W[t] = prev = w
    P["state"] = {"entry": entry.copy(), "best": best.copy(), "entry_t": entry_t.copy(), "closes": closes}
    return W


def simulate(params, P):
    """Daily portfolio returns, indexed by the day the return is earned."""
    o, c = P["o"], P["c"]
    W = weights_for(params, P)
    ret = (o.shift(-2) / o.shift(-1) - 1).to_numpy()       # open(t+1) -> open(t+2)
    ret = np.nan_to_num(ret)
    gross = (W * ret).sum(axis=1)
    turnover = np.abs(np.diff(np.vstack([np.zeros(W.shape[1]), W]), axis=0)).sum(axis=1)
    cost = turnover * (C.TAKER_FEE + C.SLIPPAGE) + np.abs(W).sum(axis=1) * 24 * C.FUNDING_PER_HOUR
    r = pd.Series(gross - cost, index=c.index + pd.Timedelta(days=1))
    changes = pd.Series(turnover > 1e-9, index=r.index)
    return r, changes, W


def position_trades(W, o, c):
    """Every continuous holding of one coin in one direction = one trade.
    Returns DataFrame: end day (as return index), return after costs."""
    ret = np.nan_to_num((o.shift(-2) / o.shift(-1) - 1).to_numpy())
    cost = 2 * (C.TAKER_FEE + C.SLIPPAGE)
    out = []
    for j in range(W.shape[1]):
        sign = np.sign(W[:, j])
        t = 0
        while t < len(sign):
            if sign[t] == 0:
                t += 1
                continue
            u = t
            while u + 1 < len(sign) and sign[u + 1] == sign[t]:
                u += 1
            r = float(np.prod(1 + sign[t] * ret[t:u + 1]) - 1 - cost)
            out.append((c.index[u] + pd.Timedelta(days=1), r, u - t + 1))
            t = u + 1
    df = pd.DataFrame(out, columns=["day", "ret", "days"]).set_index("day").sort_index()
    return df


def trade_stats(tr, which):
    t0, t1 = pd.Timestamp(C.TRAIN_END, tz="UTC"), pd.Timestamp(C.VALID_END, tz="UTC")
    if which == "train":
        x = tr[tr.index < t0]
    elif which == "valid":
        x = tr[(tr.index >= t0) & (tr.index < t1)]
    else:
        x = tr[tr.index >= t1]
    if not len(x):
        return {"trades": 0, "win_rate": 0.0, "avg_win": 0.0, "avg_loss": 0.0, "avg_days": 0.0}
    w, l = x["ret"][x["ret"] > 0], x["ret"][x["ret"] <= 0]
    return {"trades": int(len(x)), "win_rate": round(float((x["ret"] > 0).mean()), 3),
            # medians, so a few huge winners (e.g. a meme-coin rally) don't distort the picture
            "avg_win": round(float(w.median()), 4) if len(w) else 0.0,
            "avg_loss": round(float(l.median()), 4) if len(l) else 0.0,
            "avg_days": round(float(x["days"].mean()), 1)}


def _score(r):
    if len(r) < 30:
        return -9.0
    lg = np.log1p(r.clip(lower=-0.99).to_numpy())
    eq = np.concatenate([[0], np.cumsum(lg)])
    years = len(r) / 365
    return float(eq[-1] / years - 0.5 * (np.maximum.accumulate(eq) - eq).max())


def part(r, which):
    t0, t1 = pd.Timestamp(C.TRAIN_END, tz="UTC"), pd.Timestamp(C.VALID_END, tz="UTC")
    start = r.index[0] + pd.Timedelta(days=60)            # warm-up for the longest lookback
    if which == "train":
        return r[(r.index >= start) & (r.index < t0)]
    if which == "valid":
        return r[(r.index >= t0) & (r.index < t1)]
    return r[r.index >= t1].iloc[:-2]                      # last 2 days have no full return yet


def train_score(r):
    """Average of the 2 worst training years, like the main bot."""
    tr = part(r, "train")
    chunks = [tr.iloc[i:i + 365] for i in range(0, len(tr), 365)]
    if len(chunks) > 1 and len(chunks[-1]) < 180:
        chunks[-2] = pd.concat([chunks[-2], chunks.pop()])
    s = sorted(_score(x) for x in chunks)
    return float(np.mean(s[:2]))


def metrics(r, changes):
    years = max(len(r) / 365, 1e-9)
    eq = (1 + r).cumprod()
    total = float(eq.iloc[-1] - 1) if len(eq) else 0.0
    dd = float(1 - (eq / eq.cummax()).min()) if len(eq) else 0.0
    return {"total": round(total, 4), "cagr": round((1 + total) ** (1 / years) - 1, 4) if total > -1 else -1.0,
            "max_dd": round(dd, 4), "days": int(len(r)), "changes_per_year": round(float(changes.sum()) / years, 1),
            "in_market": round(float((r != 0).mean()), 3) if len(r) else 0.0}


def describe(params):
    L, k, short, filt, R, sizing, univ, stop, take, trail, momx = params
    every = "كل يوم" if R == 1 else f"كل {R} أيام"
    n_ar = {1: "عملة", 2: "عملتين", 3: "3 عملات"}
    txt = [f"{every}: رتّب العملات حسب صعودها آخر {L} يوم",
           f"اشترِ أقوى {n_ar[k]} (بس إذا زخمها إيجابي)"]
    if short:
        txt.append(f"وبيع (Short) أضعف {n_ar[short]} (بس إذا زخمها سلبي)")
    if filt != "none":
        txt.append(f"الشراء بس إذا {FILTER_AR[filt]}، وإلا كاش")
    txt.append({"top10": "من بين أكبر 10 عملات حسب حجم التداول آخر 30 يوم",
                "core5": "من بين 5 عملات أساسية: BTC، ETH، BNB، SOL، DOGE"}.get(univ, "من بين كل العملات بالقائمة"))
    txt.append("حجم الصفقة حسب التذبذب: العملة الأهدى بتاخد حجم أكبر" if sizing == "invvol" else "كل الصفقات بنفس الحجم")
    ex = []
    if stop:
        ex.append(f"وقف خسارة {int(stop * 100)}%")
    if take:
        ex.append(f"هدف ربح {int(take * 100)}%")
    if trail:
        ex.append(f"وقف متحرك {int(trail * 100)}% من أحسن سعر")
    if momx:
        ex.append("خروج إذا زخم العملة انقلب")
    if stop:
        txt.append("مراجعة يومية لكل صفقة مفتوحة: إذا خسرت أكتر من الوقف على الإغلاق اليومي، بتطلع توصية خروج على افتتاح اليوم اللي بعده")
    txt.append(("الخروج قبل المراجعة: " + "، ".join(ex) + " (على الإغلاق اليومي)") if ex
               else "الخروج بس بالمراجعة، لما يتغيّر الترتيب (قواعد الوقف والهدف انجربت وما حسّنت)")
    return txt


def _row(params, P):
    r, ch, W = simulate(params, P)
    ts, vs = train_score(r), _score(part(r, "valid"))
    return {"params": params, "train": ts, "valid": vs, "robust": min(ts, vs), "r": r, "ch": ch, "W": W}


def run():
    o, c, dv = daily_panel()
    P = prepare(o, c, dv)
    NOX = (0, 0, 0, 0)
    if FIXED_LIVE:
        return run_fixed(o, c, P)
    rows = [_row(p_ + NOX, P) for p_ in itertools.product(LOOKBACKS, LONGS, SHORTS, FILTERS, REBALANCE, SIZING, UNIVERSE)]
    rows.sort(key=lambda x: x["robust"], reverse=True)
    best = base_best = rows[0]
    # exit rules: tried on the winner, kept only if they clearly help on training + validation
    exit_rows = []
    for ex in itertools.product(STOPS, TAKES, TRAILS, MOMX):
        if ex == NOX:
            continue
        exit_rows.append(_row(base_best["params"][:7] + ex, P))
    top_exit = max(exit_rows, key=lambda x: x["robust"])
    if top_exit["robust"] > base_best["robust"] + 0.01:
        best = top_exit
    lv = live_state(c)
    if lv:                    # once live, always show the frozen live settings
        frozen = tuple(lv["params"])
        best = next((x for x in rows if x["params"] == frozen), None) or _row(frozen, P)
    ew = (o.shift(-2) / o.shift(-1) - 1)
    bench = pd.Series(ew.mean(axis=1).to_numpy(), index=c.index + pd.Timedelta(days=1)).fillna(0)

    def block(row):
        out = {"params": dict(zip(KEYS, row["params"])),
               "rules": describe(row["params"]), "robust": round(row["robust"], 4),
               "train_score": round(row["train"], 4), "valid_score": round(row["valid"], 4)}
        trades = position_trades(row["W"], o, c)
        for p in ("train", "valid", "test"):
            rp = part(row["r"], p)
            out[p] = metrics(rp, row["ch"].reindex(rp.index).fillna(False))
            out[p].update(trade_stats(trades, p))
            out[p]["bench"] = metrics(part(bench, p), pd.Series(False, index=part(bench, p).index))["total"]
        return out

    # what each improvement does for the chosen momentum settings (picked on train + validation only)
    base = best["params"][:5]
    u, z = best["params"][6], best["params"][5]
    bx = max(exit_rows, key=lambda x: x["robust"]) if exit_rows else None
    variants = [("5 عملات أساسية، حجم متساوي", base + ("equal", "core5") + NOX),
                ("كل الـ18 عملة، حجم متساوي", base + ("equal", "all") + NOX),
                ("أكبر 10 حسب حجم التداول، حجم متساوي", base + ("equal", "top10") + NOX),
                ("+ حجم حسب التذبذب", base + ("invvol", u) + NOX),
                ("+ وقف خسارة 15%", base + (z, u, 0.15, 0, 0, 0)),
                ("+ هدف 40%", base + (z, u, 0, 0.40, 0, 0)),
                ("+ وقف متحرك 25%", base + (z, u, 0, 0, 0.25, 0)),
                ("+ خروج إذا انقلب الزخم", base + (z, u, 0, 0, 0, 1))]
    if bx is not None:
        variants.append(("+ أفضل تركيبة وقف/هدف (" + "، ".join(
            f"{n} {int(v * 100)}%" for n, v in zip(["وقف", "هدف", "متحرك"], bx["params"][7:10]) if v)
            + ("، زخم" if bx["params"][10] else "") + ")", bx["params"]))
    compare = []
    for name, prm in variants:
        x = next((y for y in rows if y["params"] == prm), None) or _row(prm, P)
        tp = part(x["r"], "test")
        eq = (1 + tp).cumprod()
        compare.append({"name": name, "chosen": prm == best["params"], "robust": round(x["robust"], 4),
                        "test_total": round(float(eq.iloc[-1] - 1), 4) if len(eq) else 0.0,
                        "test_dd": round(float(1 - (eq / eq.cummax()).min()), 4) if len(eq) else 0.0})

    res = {"weak": best["robust"] <= 0, "best": block(best), "top": [block(x) for x in rows[:5]], "compare": compare,
           "n_settings": len(rows), "coins": list(c.columns),
           "positive_test_in_top5": sum(1 for x in rows[:5] if part(x["r"], "test").add(1).prod() > 1)}
    res["live"] = live_update(best["params"], P)
    return res, best["r"], bench


def _block(row, o, c, bench):
    out = {"params": dict(zip(KEYS, row["params"])), "rules": describe(row["params"]),
           "robust": round(row["robust"], 4), "train_score": round(row["train"], 4), "valid_score": round(row["valid"], 4)}
    trades = position_trades(row["W"], o, c)
    for p in ("train", "valid", "test"):
        rp = part(row["r"], p)
        out[p] = metrics(rp, row["ch"].reindex(rp.index).fillna(False))
        out[p].update(trade_stats(trades, p))
        out[p]["bench"] = metrics(part(bench, p), pd.Series(False, index=part(bench, p).index))["total"]
    return out


def run_fixed(o, c, P):
    """Live settings chosen by hand: no search, just the settings and a few exit variants for comparison."""
    best = _row(FIXED_LIVE, P)
    ew = (o.shift(-2) / o.shift(-1) - 1)
    bench = pd.Series(ew.mean(axis=1).to_numpy(), index=c.index + pd.Timedelta(days=1)).fillna(0)
    base = FIXED_LIVE[:7]
    variants = [("بدون وقف", base + (0, 0, 0, 0)), ("وقف 10% ✅", base + (0.10, 0, 0, 0)),
                ("وقف 15%", base + (0.15, 0, 0, 0)), ("وقف 25%", base + (0.25, 0, 0, 0)),
                ("وقف 10% + خروج إذا انقلب الزخم", base + (0.10, 0, 0, 1))]
    compare = []
    for name, prm in variants:
        x = best if prm == FIXED_LIVE else _row(prm, P)
        tp = part(x["r"], "test")
        eq = (1 + tp).cumprod()
        compare.append({"name": name.replace(" ✅", ""), "chosen": prm == FIXED_LIVE, "robust": round(x["robust"], 4),
                        "test_total": round(float(eq.iloc[-1] - 1), 4) if len(eq) else 0.0,
                        "test_dd": round(float(1 - (eq / eq.cummax()).min()), 4) if len(eq) else 0.0})
    res = {"manual": True, "weak": best["robust"] <= 0, "best": _block(best, o, c, bench), "top": [],
           "compare": compare, "n_settings": 1, "coins": list(c.columns), "positive_test_in_top5": 0}
    res["live"] = live_update(FIXED_LIVE, P)
    return res, best["r"], bench


def live_state(c):
    path = C.DOCS_DIR / "live.json"
    if not path.exists():
        return None
    st = json.loads(path.read_text())
    if st.get("symbols") != list(c.columns) or st.get("version") != LIVE_VERSION:
        return None           # new coin list or new strategy version = a new live test
    return st


def live_update(best_params, P):
    """Paper trading from the go-live day on: the settings are frozen on the first day,
    every change of positions is logged, and performance is measured only on days
    that came AFTER the go-live day."""
    o, c = P["o"], P["c"]
    path = C.DOCS_DIR / "live.json"
    st = live_state(c)
    if not st:
        st = {"version": LIVE_VERSION, "start": str(c.index[-1].date()), "params": list(best_params),
              "symbols": list(c.columns), "log": []}
    params = tuple(st["params"])
    r, _, W = simulate(params, P)
    stv = P["state"]
    stop, take, trail = params[7], params[8], params[9]
    day = c.index[-1]
    pos = []
    for j, (sym, w) in enumerate(zip(c.columns, W[-1])):
        if abs(w) < 1e-9:
            continue
        sg = 1 if w > 0 else -1
        e = stv["entry"][j]
        if not np.isfinite(e):
            e = float(c[sym].iloc[-1])   # opens at the next open; the close is the best estimate
        b = stv["best"][j] if np.isfinite(stv["best"][j]) else e
        et = int(stv["entry_t"][j])
        now = float(c[sym].iloc[-1])
        pnl = sg * (now / e - 1)
        mom = float(P["mom"][params[0]][-1, j]) if params[0] in P["mom"] else float("nan")
        if stop and pnl <= -stop / 2:
            status = ("warn", f"انتبه: الصفقة خسرانة {pnl * 100:.1f}%، قرّبت من الوقف")
        elif np.isfinite(mom) and sg * mom < 0:
            status = ("warn", "انتبه: زخم العملة صار ضد الصفقة")
        else:
            status = ("ok", "كمّل")
        pos.append({"symbol": sym, "side": "long" if w > 0 else "short", "weight": round(abs(float(w)), 2),
                    "since": str((c.index[et] + pd.Timedelta(days=1)).date()) if et >= 0 else str((day + pd.Timedelta(days=1)).date()),
                    "pnl": round(pnl, 4), "momentum": round(mom, 4) if np.isfinite(mom) else None, "status": status,
                    "price": round(now, 6), "entry": round(float(e), 6),
                    "stop_px": round(float(e * (1 - sg * stop)), 6) if stop else None,
                    "take_px": round(float(e * (1 + sg * take)), 6) if take else None,
                    "trail_px": round(float(b * (1 - sg * trail)), 6) if trail else None})
    WHY = {"stop": "🛑 ضرب الوقف", "take": "🎯 ضرب الهدف", "trail": "↘️ الوقف المتحرك", "momentum": "زخم العملة انقلب",
           "signal": "الترتيب تغيّر بالمراجعة"}
    t_last = len(c) - 1
    exits_today = [{"symbol": c.columns[x["j"]], "side": "long" if x["side"] > 0 else "short", "why": WHY[x["why"]],
                    "entry": round(x["entry"], 6), "close": round(x["close"], 6),
                    "pnl": round(x["side"] * (x["close"] / x["entry"] - 1), 4),
                    "since": str((c.index[x["entry_t"]] + pd.Timedelta(days=1)).date()) if x["entry_t"] >= 0 else None}
                   for x in stv["closes"] if x["t"] == t_last]
    key = sorted([p_["symbol"], p_["side"], p_["weight"]] for p_ in pos)
    last = st["log"][-1] if st["log"] else None
    if last is None or (last["key"] != key and str(day.date()) > last["date"]):
        st["log"].append({"date": str(day.date()), "positions": pos, "key": key, "exits": exits_today})
    start = pd.Timestamp(st["start"], tz="UTC")
    done = r.iloc[:-2]                                   # last two days have no full return yet
    rl = done[done.index >= start + pd.Timedelta(days=1)]
    eq = (1 + rl).cumprod()
    perf = {"days": int(len(rl)), "total": round(float(eq.iloc[-1] - 1), 4) if len(rl) else 0.0,
            "max_dd": round(float(1 - (eq / eq.cummax()).min()), 4) if len(rl) else 0.0}
    R = params[4]
    k = (R - t_last % R) % R or R
    next_signal = (day + pd.Timedelta(days=k + 1)).strftime("%Y-%m-%d")
    path.write_text(json.dumps(st, ensure_ascii=False, indent=1))
    return {"start": st["start"], "symbols": st["symbols"], "params": dict(zip(KEYS, params)),
            "rules": describe(params), "positions": pos, "exits_today": exits_today, "as_of": str(day.date()),
            "next_signal": next_signal, "perf": perf, "log": st["log"][-15:][::-1]}


def plot(r, bench, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    SURF, INK, INK2, GRID, AXIS, BLUE = "#191919", "#efefef", "#9c9c9c", "#303030", "#474747", "#338ced"
    plt.rcParams.update({
        "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "font.size": 9,
        "legend.frameon": False, "legend.labelcolor": INK2})
    start = part(r, "train").index[0]
    r, bench = r[r.index >= start].iloc[:-2], bench[bench.index >= start].iloc[:-2]
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.plot(bench.index, (1 + bench).cumprod(), color=INK2, lw=1.2, ls="--", label="Equal-weight buy & hold")
    ax.plot(r.index, (1 + r).cumprod(), color=BLUE, lw=2, label="Rotation strategy")
    ax.set_yscale("log")
    t0, t1 = pd.Timestamp(C.TRAIN_END, tz="UTC"), pd.Timestamp(C.VALID_END, tz="UTC")
    ax.axvspan(t0, t1, color="#ffffff", alpha=0.04, lw=0)
    ax.axvspan(t1, r.index[-1], color=BLUE, alpha=0.10, lw=0)
    ax.set_title("shaded light: validation  ·  shaded blue: hidden test", loc="left", color=INK2, fontsize=8.5)
    ax.set_ylabel("Equity (x)")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
