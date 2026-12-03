"""Trade management test: does watching an open trade every hour help?

Entries come from the live rotation strategy (same daily decisions). Each trade is then
replayed on 1-hour candles with different exit rules:

  * none        - exit only when the daily signal drops the coin (today's behaviour)
  * fixed       - stop-loss / take-profit in % (e.g. 1% / 5%)
  * ATR         - stop = k x daily ATR, target = m x stop distance ("R")
  * breakeven   - after +1R, the stop moves to the entry price
  * partial     - at the target take half, the rest follows a trailing stop of 1R
  * trend exit  - close when the 1-hour close crosses EMA 50 against the trade

Honesty rules:
  * stops and targets are orders on the exchange: they fill inside the candle;
    if both are touched in the same candle, the STOP is assumed
  * a gap through the stop fills at the worse open
  * the trend exit is decided on a candle's close and filled at the next open
  * after an exit, the coin is not re-entered until the daily signal drops it and picks it again
  * the rule set is chosen on training + validation only; the hidden test is just reported

Usage:  python -m bot.exits      (writes docs/exits.json and EXITS.md)
"""
import itertools
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import config as C
from . import rotation
from .fetch import path_for, update

ATR_SL = [1.0, 1.5, 2.0, 3.0]
ATR_TP = [0, 2.0, 3.0, 5.0]       # in R (multiples of the stop distance); 0 = no target
FIXED = [(0.01, 0.05), (0.02, 0.06), (0.03, 0.09), (0.05, 0.15)]
TAKER = C.TAKER_FEE + C.SLIPPAGE
MAKER = C.MAKER_FEE


def hourly(sym):
    p = path_for(sym, "1h")
    if not p.exists():
        update(sym, "1h")
    df = pd.read_csv(p)
    df.index = pd.to_datetime(df.pop("time"), unit="ms", utc=True)
    df = df.astype(float)
    df["ema50"] = df["close"].ewm(span=50, adjust=False, min_periods=50).mean()
    d = df.resample("1D").agg({"high": "max", "low": "min", "close": "last"})
    tr = pd.concat([d["high"] - d["low"], (d["high"] - d["close"].shift()).abs(),
                    (d["low"] - d["close"].shift()).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()   # daily ATR known at that day's close
    return df, atr


def holdings(W, c):
    """Continuous runs of one coin in one direction from the daily weights."""
    out = []
    for j, sym in enumerate(c.columns):
        sign = np.sign(W[:, j])
        t = 0
        while t < len(sign):
            if sign[t] == 0:
                t += 1
                continue
            u = t
            while u + 1 < len(sign) and sign[u + 1] == sign[t]:
                u += 1
            out.append({"sym": sym, "side": int(sign[t]), "weight": float(abs(W[t, j])),
                        "decided": c.index[t], "entry_time": c.index[t] + pd.Timedelta(days=1),
                        "exit_time": c.index[u] + pd.Timedelta(days=2)})
            t = u + 1
    return out


def prepare_trades(trades, data):
    """Cut each trade's hourly candles once, so every exit rule can reuse them."""
    out = []
    for tr in trades:
        bars, atr_day = data[tr["sym"]]
        idx = bars.index
        i0, i1 = idx.searchsorted(tr["entry_time"]), idx.searchsorted(tr["exit_time"])
        if i1 - i0 < 2:
            continue
        o, h, l, cl, em = (bars[k].to_numpy()[i0:i1] for k in ("open", "high", "low", "close", "ema50"))
        nat = bars["open"].to_numpy()[i1] if i1 < len(bars) else cl[-1]
        out.append({**tr, "o": o, "h": h, "l": l, "c": cl, "ema": em, "nat": nat,
                    "atr": float(atr_day.get(tr["decided"].normalize(), np.nan))})
    return out


def simulate(tr, cfg):
    """Replay one trade on hourly bars. Returns (return on the trade, hours held, how it ended)."""
    kind = cfg["kind"]
    o, h, l, cl, em, n = tr["o"], tr["h"], tr["l"], tr["c"], tr["ema"], len(tr["o"])
    sg = tr["side"]
    entry = o[0]
    if kind == "none":
        return sg * (tr["nat"] / entry - 1) - 2 * TAKER - n * C.FUNDING_PER_HOUR, n, "signal"
    if kind == "fixed":
        risk = cfg["sl"] * entry
        target = entry * (1 + sg * cfg["tp"])
    else:
        a = tr["atr"]
        if not np.isfinite(a) or a <= 0:
            return None
        risk = cfg["sl"] * a
        target = entry + sg * cfg["tp"] * risk if cfg["tp"] else None
    stop = entry - sg * risk
    size, realized, partial_done, best = 1.0, 0.0, False, entry
    exit_next, how = False, "signal"
    for i in range(n):
        if exit_next:                                           # trend exit decided on the last close
            realized += size * (sg * (o[i] / entry - 1) - TAKER)
            return realized - TAKER - (i + 1) * C.FUNDING_PER_HOUR, i + 1, "trend"
        hit_stop = l[i] <= stop if sg > 0 else h[i] >= stop
        hit_tp = target is not None and (h[i] >= target if sg > 0 else l[i] <= target)
        if hit_stop:
            px = stop
            if i > 0 and ((sg > 0 and o[i] < stop) or (sg < 0 and o[i] > stop)):
                px = o[i]                                       # gapped through the stop
            realized += size * (sg * (px / entry - 1) - TAKER)
            how = "stop" if not partial_done and stop != entry else ("trail" if partial_done else "breakeven")
            return realized - TAKER - (i + 1) * C.FUNDING_PER_HOUR, i + 1, how
        if hit_tp and i > 0:                                    # never on the entry candle: order of moves unknown
            if cfg.get("partial") and not partial_done:
                realized += 0.5 * (sg * (target / entry - 1) - MAKER)
                size, partial_done, target = 0.5, True, None
                stop = entry if sg * (stop - entry) < 0 else stop
            else:
                realized += size * (sg * (target / entry - 1) - MAKER)
                return realized - TAKER - (i + 1) * C.FUNDING_PER_HOUR, i + 1, "target"
        best = max(best, cl[i]) if sg > 0 else min(best, cl[i])
        if cfg.get("breakeven") and sg * (cl[i] - entry) >= risk:
            stop = entry if sg * (stop - entry) < 0 else stop
        if partial_done:                                        # trail the rest 1R behind the best close
            trail = best - sg * risk
            stop = max(stop, trail) if sg > 0 else min(stop, trail)
        if cfg.get("trend") and np.isfinite(em[i]) and sg * (cl[i] - em[i]) < 0 and i > 0:
            exit_next = True
    realized += size * (sg * (tr["nat"] / entry - 1) - TAKER)
    return realized - TAKER - n * C.FUNDING_PER_HOUR, n, "signal"


def configs():
    out = [{"kind": "none", "name": "بدون إدارة: الخروج بالإشارة اليومية بس"}]
    for sl, tp in FIXED:
        out.append({"kind": "fixed", "sl": sl, "tp": tp, "name": f"ثابت: وقف {sl:.0%} · هدف {tp:.0%}"})
    for sl, tp, be, pt, tx in itertools.product(ATR_SL, ATR_TP, [0, 1], [0, 1], [0, 1]):
        if pt and not tp:
            continue
        parts = [f"وقف {sl}×ATR"]
        if tp:
            parts.append(f"هدف {tp}R" + (" (نص، والباقي متحرك)" if pt else ""))
        if be:
            parts.append("نقطة الدخول بعد +1R")
        if tx:
            parts.append("خروج إذا الترند (EMA 50 ساعة) انقلب")
        out.append({"kind": "atr", "sl": sl, "tp": tp, "breakeven": be, "partial": pt, "trend": tx,
                    "name": "ATR: " + " · ".join(parts)})
    return out


def run_config(cfg, trades):
    rows = []
    for tr in trades:
        res = simulate(tr, cfg)
        if res is None:
            continue
        ret, hours, how = res
        rows.append((tr["exit_time"].normalize(), tr["weight"] * ret, ret, hours, how))
    df = pd.DataFrame(rows, columns=["day", "wret", "ret", "hours", "how"])
    daily = df.groupby("day")["wret"].sum()
    return df, daily


def stats(df, daily, which, days_index):
    r = daily.reindex(days_index, fill_value=0.0)
    rp = rotation.part(r, which)
    t0, t1 = pd.Timestamp(C.TRAIN_END, tz="UTC"), pd.Timestamp(C.VALID_END, tz="UTC")
    m = {"train": df["day"] < t0, "valid": (df["day"] >= t0) & (df["day"] < t1), "test": df["day"] >= t1}[which]
    x = df[m]
    eq = (1 + rp).cumprod()
    return {"total": round(float(eq.iloc[-1] - 1), 4) if len(eq) else 0.0,
            "max_dd": round(float(1 - (eq / eq.cummax()).min()), 4) if len(eq) else 0.0,
            "trades": int(len(x)), "win_rate": round(float((x["ret"] > 0).mean()), 3) if len(x) else 0.0,
            "avg_hours": round(float(x["hours"].mean()), 1) if len(x) else 0.0,
            "exits": {k: int(v) for k, v in x["how"].value_counts().items()}}


def main():
    o, c, dv = rotation.daily_panel()
    P = rotation.prepare(o, c, dv)
    live = json.loads((C.DOCS_DIR / "live.json").read_text())
    base = tuple(live["params"][:7]) + (0, 0, 0, 0)      # live entries, without the daily exit rules
    W = rotation.weights_for(base, P)
    trades = holdings(W, c)
    data = {s: hourly(s) for s in sorted({t["sym"] for t in trades})}
    trades = prepare_trades(trades, data)
    days = pd.date_range(c.index[0] + pd.Timedelta(days=1), c.index[-1] + pd.Timedelta(days=2), freq="1D")
    results = []
    for cfg in configs():
        df, daily = run_config(cfg, trades)
        r = daily.reindex(days, fill_value=0.0)
        ts, vs = rotation.train_score(r), rotation._score(rotation.part(r, "valid"))
        results.append({"name": cfg["name"], "cfg": {k: v for k, v in cfg.items() if k != "name"},
                        "robust": round(min(ts, vs), 4), "train_score": round(ts, 4), "valid_score": round(vs, 4),
                        **{p: stats(df, daily, p, days) for p in ("train", "valid", "test")}})
    results.sort(key=lambda x: x["robust"], reverse=True)
    none = next(x for x in results if x["cfg"]["kind"] == "none")
    best = results[0] if results[0]["robust"] > none["robust"] + 0.01 else none
    fixed = [x for x in results if x["cfg"]["kind"] == "fixed"]
    out = {"updated": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
           "base_params": dict(zip(rotation.KEYS, base)), "n_configs": len(results),
           "chosen": best, "baseline": none, "top": results[:8], "fixed": fixed}
    (C.DOCS_DIR / "exits.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))

    def line(x):
        t = x["test"]
        return (f"| {'✅ ' if x is best else ''}{x['name']} | {x['robust']:.3f} | {x['train']['win_rate'] * 100:.0f}% | "
                f"{x['valid']['win_rate'] * 100:.0f}% | {t['total'] * 100:+.1f}% | {t['max_dd'] * 100:.0f}% | {t['win_rate'] * 100:.0f}% | {t['trades']} |")
    L = ["# 🔬 اختبار إدارة الصفقة على شموع الساعة", "", f"آخر تحديث: {out['updated']} · {len(results)} طريقة خروج", "",
         "الاختيار على التقييم (أضعف بين التدريب والتحقق) بس. أعمدة المخفي للمعلومة.", "",
         "| الطريقة | التقييم | نجاح تدريب | نجاح تحقق | ربح المخفي | تراجع المخفي | نجاح المخفي | صفقات المخفي |",
         "|---|---|---|---|---|---|---|---|"]
    shown = [best] + [x for x in [none] + fixed + results[:8] if x is not best]
    seen = set()
    for x in shown:
        if x["name"] not in seen:
            seen.add(x["name"])
            L.append(line(x))
    (C.ROOT / "EXITS.md").write_text("\n".join(L), encoding="utf-8")
    print("chosen:", best["name"], best["robust"], "| baseline:", none["robust"])


if __name__ == "__main__":
    main()
