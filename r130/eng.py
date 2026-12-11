# -*- coding: utf-8 -*-
"""MQL5 EA 移植回测的公共部分：数据、MT4/MT5 口径指标、1 分钟逐笔模拟、统计判定。"""
import numpy as np, pandas as pd
from numba import njit

COINS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT", "DOGEUSDT"]
MIN = 60000; H = 3600000; DAY = 86400000
TAKER = 0.0007; MAKER = 0.0002; NRAND = 10; MAXHOLD_MIN = 30 * 1440
SRV = 2 * H                                   # 服务器时间 = UTC+2
PTS = {"M5": 3.5, "M15": 6.0, "M30": 6.0, "H1": 12.0, "H4": 25.0}  # 该周期欧元美元典型 ATR14 点数
SPLIT = pd.Timestamp("2023-01-01", tz="UTC").value // 10**6


def load(s):
    z = np.load(f"data/{s}.npz"); t = z["t"].copy(); t[t > 10**14] //= 1000
    return dict(t=t, o=z["o"].astype(float), h=z["h"].astype(float), l=z["l"].astype(float), c=z["c"].astype(float))


def bars(D, ms, offset=0):
    """offset：按服务器时间切日线时传 SRV。返回的 t 是 UTC 开盘时间。"""
    t = D["t"]; k = (t + offset) // ms; brk = np.r_[0, np.flatnonzero(np.diff(k)) + 1]
    return dict(t=k[brk] * ms - offset, o=D["o"][brk], h=np.maximum.reduceat(D["h"], brk), l=np.minimum.reduceat(D["l"], brk),
                c=D["c"][np.r_[brk[1:] - 1, len(t) - 1]], first=brk)


def sh(x, k=1): return np.r_[np.full(k, np.nan), x[:-k]] if k > 0 else x
def sma(x, n): return pd.Series(x).rolling(n).mean().to_numpy()
def ema(x, n): return pd.Series(x).ewm(span=n, adjust=False).mean().to_numpy()
def smma(x, n): return pd.Series(x).ewm(alpha=1 / n, adjust=False).mean().to_numpy()
def lwma(x, n):
    w = np.arange(1, n + 1, dtype=float); return pd.Series(x).rolling(n).apply(lambda v: v @ w / w.sum(), raw=True).to_numpy()
def ma(x, n, method):
    return {0: sma, 1: ema, 2: smma, 3: lwma}[method](x, n)
def price(B, mode):
    o, h, l, c = B["o"], B["h"], B["l"], B["c"]
    return {0: c, 1: o, 2: h, 3: l, 4: (h + l) / 2, 5: (h + l + c) / 3, 6: (h + l + 2 * c) / 4}[mode]


def tr(B):
    pc = sh(B["c"]); return np.nanmax(np.vstack([B["h"] - B["l"], np.abs(B["h"] - pc), np.abs(B["l"] - pc)]), axis=0)
def atr(B, n): return sma(tr(B), n)
def macd(x, f=12, s=26, g=9):
    m = ema(x, f) - ema(x, s); return m, sma(m, g)
def stoch(B, k=5, d=3, sl=3):
    hh = pd.Series(B["h"]).rolling(k).max(); ll = pd.Series(B["l"]).rolling(k).min()
    main = 100 * (pd.Series(B["c"]) - ll).rolling(sl).sum() / (hh - ll).rolling(sl).sum().replace(0, np.nan)
    return main.to_numpy(), main.rolling(d).mean().to_numpy()
def rsi(x, n):
    d = np.r_[0, np.diff(x)]; u = smma(np.maximum(d, 0), n); v = smma(np.maximum(-d, 0), n)
    return 100 - 100 / (1 + u / np.where(v == 0, np.nan, v))
def demarker(B, n):
    dmx = np.maximum(B["h"] - sh(B["h"]), 0); dmn = np.maximum(sh(B["l"]) - B["l"], 0)
    a, b = sma(np.nan_to_num(dmx), n), sma(np.nan_to_num(dmn), n); return a / np.where(a + b == 0, np.nan, a + b)
def bulls(B, n): return B["h"] - ema(B["c"], n)
def bears(B, n): return B["l"] - ema(B["c"], n)
def bands(x, n, k):
    m = sma(x, n); s = pd.Series(x).rolling(n).std(ddof=0).to_numpy(); return m, m + k * s, m - k * s
def adx(B, n=14):
    h, l = B["h"], B["l"]; up = np.r_[0, np.diff(h)]; dn = np.r_[0, -np.diff(l)]
    pdm = np.where((up > dn) & (up > 0), up, 0.0); mdm = np.where((dn > up) & (dn > 0), dn, 0.0)
    trs = smma(np.nan_to_num(tr(B)), n); pdi = 100 * smma(pdm, n) / trs; mdi = 100 * smma(mdm, n) / trs
    dx = 100 * np.abs(pdi - mdi) / np.where(pdi + mdi == 0, np.nan, pdi + mdi)
    return smma(np.nan_to_num(dx), n), pdi, mdi
def cci(B, n):
    tp = (B["h"] + B["l"] + B["c"]) / 3; m = sma(tp, n)
    md = pd.Series(tp).rolling(n).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True).to_numpy()
    return (tp - m) / (0.015 * md)


@njit(cache=True)
def psar(h, l, step, mx):
    n = len(h); s = np.full(n, np.nan); up = True; af = step; ep = h[0]; sar = l[0]
    for i in range(1, n):
        sar = sar + af * (ep - sar)
        if up:
            sar = min(sar, l[i - 1], l[i - 2] if i >= 2 else l[i - 1])
            if l[i] < sar: up = False; sar = ep; ep = l[i]; af = step
            elif h[i] > ep: ep = h[i]; af = min(af + step, mx)
        else:
            sar = max(sar, h[i - 1], h[i - 2] if i >= 2 else h[i - 1])
            if h[i] > sar: up = True; sar = ep; ep = h[i]; af = step
            elif l[i] < ep: ep = l[i]; af = min(af + step, mx)
        s[i] = sar
    return s


@njit(cache=True)
def sim(o, h, l, s, cap, d, e, sl, tp, trail, mode, skip_tp_first):
    """从第 s 分钟开始管理一笔价格为 e 的单。mode：0 无，1 普通移动止损，2 PROphet 式，3 浮盈超过 trail 保本。
    skip_tp_first：挂单成交的那一分钟只认止损。返回 (出场分钟, 出场价, 原因 0 强平/信号 1 止损 2 止盈)。"""
    for m in range(s, cap):
        first = skip_tp_first and m == s
        if d > 0:
            if sl > 0 and l[m] <= sl: return m, (sl if o[m] > sl or first else o[m]), 1
            if (not first) and tp > 0 and h[m] >= tp: return m, (tp if o[m] < tp else o[m]), 2
            if mode == 1 and h[m] - e > trail:
                if h[m] - trail > sl: sl = h[m] - trail
            elif mode == 2 and h[m] > sl + 2 * trail: sl = h[m] - trail
            elif mode == 3 and h[m] - e > trail and sl < e: sl = e
        else:
            if sl > 0 and h[m] >= sl: return m, (sl if o[m] < sl or first else o[m]), 1
            if (not first) and tp > 0 and l[m] <= tp: return m, (tp if o[m] > tp else o[m]), 2
            if mode == 1 and e - l[m] > trail:
                if sl <= 0 or l[m] + trail < sl: sl = l[m] + trail
            elif mode == 2 and l[m] < sl - 2 * trail: sl = l[m] + trail
            elif mode == 3 and e - l[m] > trail and (sl <= 0 or sl > e): sl = e
    if cap < len(o): return cap, o[cap], 0
    return len(o) - 1, o[len(o) - 1], 0


def rec(D, ea, coin, tf, s, m, d, e, px, why, fin=TAKER, tp_maker=False):
    fout = MAKER if (why == 2 and tp_maker) else TAKER
    g = d * (px / e - 1)
    return dict(ea=ea, coin=coin, tf=tf, ent_ms=int(D["t"][s]), d=d, e=float(e), x=float(px), why=int(why), hold_min=int(m - s),
                gross=g, fee=fin + fout, net=g - fin - fout, s=int(s), m=int(m))


def run_book(D, B, ent, ex, stops, mode, coin, ea, tf, maxhold=MAXHOLD_MIN, overlap=False):
    """ent[j]=±1：第 j 根收盘出信号，第 j+1 根开盘进场。ex[j]=+1/−1：第 j 根收盘平多/平空，下一根开盘平。
    stops(j,d,e) → (止损价, 止盈价, 移动距离)。默认单仓，平仓那分钟可以进新单；overlap=True 每个信号都单独开。"""
    o, h, l = D["o"], D["h"], D["l"]; first = B["first"]; nb = len(first); out = []; free_at = 0
    exl = np.flatnonzero(ex == 1); exs = np.flatnonzero(ex == -1)
    for j in np.flatnonzero(ent != 0):
        if j + 1 >= nb: break
        s = first[j + 1]
        if not overlap and s < free_at: continue
        d = int(ent[j]); arr = exl if d > 0 else exs; k = np.searchsorted(arr, j + 1)
        cap = first[arr[k] + 1] if (k < len(arr) and arr[k] + 1 < nb) else len(o)
        cap = min(cap, s + maxhold, len(o))
        sl, tp, trl = stops(j, d, o[s])
        if not (np.isfinite(sl) and np.isfinite(tp) and np.isfinite(trl)): continue
        m, px, why = sim(o, h, l, s, cap, d, o[s], sl, tp, trl, mode, False)
        out.append(rec(D, ea, coin, tf, s, m, d, o[s], px, why)); free_at = m if why == 0 else m + 1
    return out


@njit(cache=False)
def _rand(o, s_arr, hold, d_arr, ex_arr, seed, nr):
    np.random.seed(seed); n = len(o); out = np.empty(len(s_arr))
    for i in range(len(s_arr)):
        acc = 0.0; k = 0; tries = 0
        while k < nr and tries < 5000:
            tries += 1
            off = np.random.randint(-30 * 1440, 30 * 1440 + 1)
            if abs(off) <= ex_arr[i]: continue
            s = s_arr[i] + off; e = s + max(hold[i], 1)
            if s < 0 or e >= n: continue
            acc += d_arr[i] * (o[e] / o[s] - 1); k += 1
        out[i] = acc / k if k == nr else np.nan     # 试 5000 次凑不满 10 个（交易靠近数据末尾、持有太长）就记缺失
    return out


def rand_ctrl(D, tr_, rng, excl):
    """同币同方向，进场时间在原时间 ±30 天内随机（避开 ±48 根），持有同样分钟数。"""
    if not tr_: return np.array([])
    s = np.array([r["s"] for r in tr_], np.int64); hd = np.array([r["hold_min"] for r in tr_], np.int64)
    d = np.array([r["d"] for r in tr_], float); ex = np.array([excl.get(r["tf"], 2880) for r in tr_], np.int64)
    return _rand(D["o"], s, hd, d, ex, int(rng.integers(1 << 30)), NRAND)


EXCL = {"M5": 240, "M15": 720, "M30": 1440, "H1": 2880, "H4": 11520, "D1": 10080, "H12": 10080, "H6": 17280, "H8": 23040, "H2": 5760, "H3": 8640}   # 日线 48 根超过 ±30 天窗口，改成避开 ±7 天


def ct(x, wk):
    x = np.asarray(x, float); mu = x.mean(); df = pd.DataFrame(dict(u=x - mu, w=wk))
    v = (df.groupby("w").u.sum() ** 2).sum() / len(x) ** 2
    return mu, (mu / np.sqrt(v) if v > 0 else np.nan)


def judge(d):
    wk = (d.ent_ms // (7 * DAY)).to_numpy()
    mu, t = ct(d.net, wk); mg, tg = ct(d.gross, wk); dr = d[d.rnd.notna()]; md, tdf = ct(dr.gross - dr.rnd, (dr.ent_ms // (7 * DAY)).to_numpy())
    a, b = d[d.ent_ms < SPLIT], d[d.ent_ms >= SPLIT]; c2 = (d.gross - 2 * d.fee).mean()
    r = dict(n=len(d), net_pct=round(100 * mu, 4), t=round(t, 2), gross_pct=round(100 * mg, 4), t_gross=round(tg, 2),
             vs_rand_pct=round(100 * md, 4), t_vs_rand=round(tdf, 2), net_2020_22=round(100 * a.net.mean(), 4) if len(a) else None,
             net_2023_26=round(100 * b.net.mean(), 4) if len(b) else None, net_cost2_pct=round(100 * c2, 4),
             win=round(float((d.net > 0).mean()), 3), hold_h_med=round(float(d.hold_min.median() / 60), 2),
             long_share=round(float((d.d > 0).mean()), 3), exits={int(k): int(v) for k, v in d.why.value_counts().items()},
             by_coin={k: round(100 * g.net.mean(), 4) for k, g in d.groupby("coin")})
    ok = mu > 0 and t >= 3.89 and md > 0 and tdf >= 2 and len(a) and len(b) and a.net.mean() > 0 and b.net.mean() > 0 and c2 > 0
    r["verdict"] = "通过" if ok else ("待观察" if (mu > 0 and t >= 2) else "失败")
    return r
