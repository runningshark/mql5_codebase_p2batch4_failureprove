# -*- coding: utf-8 -*-
"""第 42 批：list_42.json 里能翻成规则的 EA（含它们用到的自定义指标）。规则见 rules_42.md，25 个的去留见 triage_42.json。
本批全部是 Kositsin 的 Exp_ 系列（TradeAlgorithms.mqh）：净额账户一个仓位；*_M / *_M1（按 magic）和 Duplex 的按多空独立两本账。
每个自定义指标翻成一个 ind_* 函数；Kositsin 平滑库用 smooth.py（SM.xma / SM.sma / SM.ema / SM.jjma / SM.fatl / SM.stddev），不自己重写。
Skyscraper_Fix、ColorAML 两个指标照抄第 39 批（22346），X2MACandle、AbsolutelyNoLagLwma 照抄第 38 批（22392），
ColorMETRO 递推照抄第 35 批，MT5 iStochastic / iCCI 照抄第 36 / 33 批，保持一致。"""
from smooth import *          # 先导入 smooth，再导入 eng，让 eng 的 sma/ema 等同名函数生效；smooth 的平滑用 SM.xxx 调
import smooth as SM
from eng import *
import numpy as np
import pandas as pd
from numba import njit


# =====================================================================================
# 小工具（照第 39 批）
# =====================================================================================
def stopsP(P, slp, tpp, trp):
    def f(j, d, e):
        p = P[j]
        return (e - d * slp * p) if slp else 0.0, (e + d * tpp * p) if tpp else 0.0, (trp * p) if trp else 0.0
    return f


def at_open(cond):
    """第 j 根开盘时就能判断的条件 → 放到 j−1 位置（在 j 开盘进）。"""
    return np.r_[cond[1:], False]


def nz(x): return np.nan_to_num(np.asarray(x, float), nan=0.0)
def rmax(x, n): return pd.Series(x).rolling(n).max().to_numpy()
def rmin(x, n): return pd.Series(x).rolling(n).min().to_numpy()
def ffill(x): return pd.Series(np.asarray(x, float)).ffill().to_numpy()


def prev(x, k=1):
    """x 的前 k 根（第 j 根位置放 x[j−k]）；布尔数组前面补 False。"""
    x = np.asarray(x)
    if x.dtype == bool:
        return np.r_[np.zeros(k, bool), x[:-k]]
    return sh(x.astype(float), k)


def run_book2(D, B, ent, exl, exs, stops, mode, coin, ea, tf, maxhold=MAXHOLD_MIN, overlap=False):
    """同 eng.run_book，但平多 exl / 平空 exs 是两个独立的布尔数组（同一根可能同时平多和平空）。
    第 j 根收盘出信号，第 j+1 根开盘先平后开（平仓那一分钟可以进新单）。maxhold：持仓分钟上限（Tm_Plus 的按时平仓也用它）。"""
    o, h, l = D["o"], D["h"], D["l"]; first = B["first"]; nb = len(first); n = len(o); out = []; free_at = 0
    il = np.flatnonzero(exl); isx = np.flatnonzero(exs)
    for j in np.flatnonzero(ent != 0):
        if j + 1 >= nb: break
        s = first[j + 1]
        if not overlap and s < free_at: continue
        d = int(ent[j]); arr = il if d > 0 else isx; k = np.searchsorted(arr, j + 1)
        cap = first[arr[k] + 1] if (k < len(arr) and arr[k] + 1 < nb) else n
        cap = min(cap, s + maxhold, n)
        if cap <= s: continue
        sl, tp, trl = stops(j, d, o[s])
        if not (np.isfinite(sl) and np.isfinite(tp) and np.isfinite(trl)): continue
        m, px, why = sim(o, h, l, s, cap, d, o[s], sl, tp, trl, mode, False)
        out.append(rec(D, ea, coin, tf, s, m, d, o[s], px, why)); free_at = m if why == 0 else m + 1
    return out


TFMS = {"M30": 30 * MIN, "H1": H, "H2": 2 * H, "H3": 3 * H, "H4": 4 * H, "H6": 6 * H, "H8": 8 * H, "H12": 12 * H}


def tf_bars(D, tf):
    """M30/H1/H4 照统一做法（bars 默认 UTC 整点）；H2/H3/H6/H8/H12（MT5 按服务器零点对齐）用 bars(D, k·H, SRV)。"""
    if tf in ("H2", "H3", "H6", "H8", "H12"):
        return bars(D, TFMS[tf], SRV)
    return bars(D, TFMS[tf])


def tf_points(D, B, tf):
    """1 点（4 位点）在周期 tf 上的价格：M30/H1/H4 = ATR14/PTS；H2/H3/H6/H8/H12 没有 PTS，
    用该 K 线收盘时刻之前最后一根已收盘 H4 的 ATR14/25（第 36 批起的统一做法）。"""
    if tf in PTS:
        return atr(B, 14) / PTS[tf]
    B4 = bars(D, 4 * H); P4 = atr(B4, 14) / PTS["H4"]
    idx = np.searchsorted(B4["t"] + 4 * H, B["t"] + TFMS[tf], "right") - 1
    return np.where(idx >= 0, P4[np.clip(idx, 0, None)], np.nan)


def exp_net(D, B, bo, bc, so, sc, P, slp, tpp, c, ea, tf, warm, maxhold=MAXHOLD_MIN):
    """Exp_ 系列净额账户：bo 开多、bc 平多、so 开空、sc 平空（第 j 根收盘的标志，j+1 开盘先平后开）。
    同向已有持仓不再开；反向持仓没被平掉时不开。止损止盈 = slp/tpp 个 4 位点（StopLoss_/TakeProfit_ ÷10）。"""
    bo = np.asarray(bo, bool).copy(); so = np.asarray(so, bool).copy()
    bc = np.asarray(bc, bool).copy(); sc = np.asarray(sc, bool).copy()
    for a in (bo, so, bc, sc): a[:warm] = False
    ent = np.where(bo, 1, np.where(so, -1, 0))
    return run_book2(D, B, ent, bc, sc, stopsP(P, slp, tpp, 0), 0, c, ea, tf, maxhold=maxhold)


def exp_duplex(D, B, bo, bc, so, sc, P, slp, tpp, c, ea, tf, warm):
    """Duplex / 按 magic 分开的（*_M、*_M1 函数）：多单和空单各自独立一本账（可以同时一多一空）。"""
    n = len(B["c"]); z = np.zeros(n, bool)
    bo = np.asarray(bo, bool).copy(); so = np.asarray(so, bool).copy()
    bc = np.asarray(bc, bool).copy(); sc = np.asarray(sc, bool).copy()
    for a in (bo, so, bc, sc): a[:warm] = False
    st = stopsP(P, slp, tpp, 0)
    tl = run_book2(D, B, np.where(bo, 1, 0), bc, z, st, 0, c, ea, tf)
    ts = run_book2(D, B, np.where(so, -1, 0), z, sc, st, 0, c, ea, tf)
    return sorted(tl + ts, key=lambda r: (r["s"], r["d"]))


def color_flags(col, up_set, dn_set):
    """颜色型：第 j 根颜色属于多方 → 平空，且第 j−1 根不属于多方 → 开多；空方对称。返回 (bo, bc, so, sc)。"""
    col = np.asarray(col, float); pc = sh(col)
    up = np.isin(col, up_set); dn = np.isin(col, dn_set)
    upp = np.isin(pc, up_set); dnp = np.isin(pc, dn_set)
    return up & ~upp, dn, dn & ~dnp, up


def cross_flags(ind, sig, strict):
    """主线/信号线型：ind[j] > sig[j] → 平空，且前一根 ind < sig（strict=True）或 ≤（False）→ 开多；反之对称。
    返回 (bo, bc, so, sc)。"""
    pi, ps = sh(ind), sh(sig)
    with np.errstate(invalid="ignore"):
        up = ind > sig; dn = ind < sig
        if strict:
            bo = up & (pi < ps); so = dn & (pi > ps)
        else:
            bo = up & (pi <= ps); so = dn & (pi >= ps)
    return bo, dn, so, up


def slope_flags(v, strict_prev=True):
    """斜率转折型（CopyBuffer 3 根）：v[j] > v[j−1] → 平空，且 v[j−1] < v[j−2] → 开多；反之对称。返回 (bo, bc, so, sc)。"""
    v0, v1, v2 = sh(v, 2), sh(v, 1), v
    with np.errstate(invalid="ignore"):
        rise = v1 < v2; fall = v1 > v2
        if strict_prev:
            bo = rise & (v0 > v1); so = fall & (v0 < v1)
        else:
            bo = rise & (v0 >= v1); so = fall & (v0 <= v1)
    return bo, fall, so, rise


def arrow_close(up, dn):
    """Exp_ 箭头类 EA 的平仓标志：本根有买箭头 → 平空，有卖箭头 → 平多；本根没箭头时往前找最近一根有箭头的
    （同一根两种箭头时先看买箭头），按它的方向平反向仓。返回 (平多, 平空)。"""
    up = np.asarray(up, bool); dn = np.asarray(dn, bool)
    cur = np.where(up, 1, np.where(dn, -1, 0)).astype(float)
    s = pd.Series(np.where(cur != 0, cur, np.nan)).ffill().shift(1).to_numpy()
    none = ~up & ~dn
    exl = dn | (none & (s == -1)); exs = up | (none & (s == 1))
    return exl, exs


def htf_map(Bs, tfs, Bb, tfb):
    """小周期第 j 根收盘时刻，大周期最后一根已收盘 K 线的下标（没有为 −1）。"""
    return np.searchsorted(Bb["t"] + TFMS[tfb], Bs["t"] + TFMS[tfs], "right") - 1


def color_slope(x, start=0):
    """颜色 2 上升 / 0 下降 / 1 持平（X2MACandle、AbsolutelyNoLagLwma，照第 38 批）。"""
    x = np.asarray(x, float); p = sh(x)
    col = np.where(p < x, 2.0, np.where(p > x, 0.0, 1.0))
    col[~(np.isfinite(x) & np.isfinite(p))] = np.nan; col[:start] = np.nan
    return col


@njit(cache=False)
def _round_color(x, u, start, upc, dnc):
    """*_Digit 指标：线值按 u（= _Point·10^Digit）取整；取整后比上一根高 → upc，低 → dnc，相等 → 沿用上一根颜色。
    同一根里前后两个值用同一个 u 取整（u 随 ATR 变化，见规则）。"""
    n = len(x); col = np.full(n, np.nan); last = np.nan
    for i in range(start, n):
        if not (np.isfinite(x[i]) and np.isfinite(x[i - 1]) and np.isfinite(u[i]) and u[i] > 0):
            continue
        tr = np.floor(x[i] / u[i] + 0.5) - np.floor(x[i - 1] / u[i] + 0.5)
        if tr > 0: last = upc
        elif tr < 0: last = dnc
        col[i] = last
    return col


def PS(B, ipc):
    return SM.price_series(ipc, B["o"], B["h"], B["l"], B["c"])


# =====================================================================================
# MT5 内置指标口径
# =====================================================================================
def atr_mt5(B, n):
    """MT5 iATR = TR 的 n 期简单平均（与 eng.atr 同）。"""
    return atr(B, n)


def stoch_mt5(B, k, d, sl):
    """MT5 iStochastic（SMA，Low/High）：主线 = 100·Σ(C−LL)/Σ(HH−LL)（slowing 根求和，分母 0 时 100），信号 = SMA_d(主线)。（照第 36 批）"""
    hh = rmax(B["h"], k); ll = rmin(B["l"], k)
    num = pd.Series(B["c"] - ll).rolling(sl).sum().to_numpy(); den = pd.Series(hh - ll).rolling(sl).sum().to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        main = np.where(den == 0, 100.0, 100.0 * num / den)
    main[~np.isfinite(den)] = np.nan
    return main, sma(main, d)


def cci_close(x, n):
    """MT5 iCCI（单一价格序列，这里 PRICE_CLOSE）：(x − SMA_n)/(0.015 × 平均绝对偏差)。偏差为 0 时记 0。（照第 33 批）"""
    x = np.asarray(x, float); out = np.full(len(x), np.nan)
    if len(x) < n: return out
    W = np.lib.stride_tricks.sliding_window_view(x, n)
    m = W.mean(1); md = np.abs(W - m[:, None]).mean(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        v = np.where(md != 0, (x[n - 1:] - m) / (0.015 * md), 0.0)
    out[n - 1:] = v
    return out


def demarker_mt5(B, n):
    """MT5 iDeMarker：DeMax = max(H−H前,0)、DeMin = max(L前−L,0)，各取 n 期 SMA，DeMarker = SMA(DeMax)/(SMA(DeMax)+SMA(DeMin))；
    分母为 0 时沿用上一个值（近似）。"""
    return ffill(demarker(B, n))


# =====================================================================================
# 指标 1：Skyscraper_Fix（22391 的 A，照第 39 批 22346）
# =====================================================================================
@njit(cache=False)
def _skyscraper_k(h, l, c, A, Length, Kv, start):
    n = len(c); up = np.zeros(n); dn = np.zeros(n); colr = np.full(n, np.nan)
    if n <= start: return up, dn, colr
    smin1 = c[start]; smax1 = c[start]; tr1 = 0
    for i in range(start, n):
        tr0 = tr1
        amax = A[i]; amin = A[i]
        for k in range(1, Length):
            if A[i - k] > amax: amax = A[i - k]
            if A[i - k] < amin: amin = A[i - k]
        stp = 0.5 * Kv * (amax + amin); x2 = 2.0 * stp
        smax0 = l[i] + x2; smin0 = h[i] - x2
        if c[i] > smax1: tr0 = 1
        if c[i] < smin1: tr0 = -1
        if tr0 > 0:
            smin0 = max(smin0, smin1); up[i] = smin0; colr[i] = 0.0
        else:
            smax0 = min(smax0, smax1); dn[i] = smax0; colr[i] = 1.0
        smin1 = smin0; smax1 = smax0; tr1 = tr0
    return up, dn, colr


def ind_skyscraper(B, Length=10, Kv=0.9):
    """Skyscraper_Fix（HighLow 模式）：Step = 0.5·Kv·(10 根 ATR15 的最大+最小)，上轨 = Low+2Step、下轨 = High−2Step；
    收盘破前一根上轨 → 趋势多、破下轨 → 趋势空。颜色线（缓冲 5）0 = 多、1 = 空。源码 Step 按 _Point 取整，这里不取整。"""
    A = nz(atr_mt5(B, 15)); start = 15 + Length + 1
    up, dn, colr = _skyscraper_k(B["h"].astype(float), B["l"].astype(float), B["c"].astype(float), A, int(Length), float(Kv), start)
    return up, dn, colr


# =====================================================================================
# 指标 2：ColorAML（22391 的 B，照第 39 批 22346）
# =====================================================================================
@njit(cache=False)
def _aml_k(h, l, o, c, Fr, Lag, thr):
    n = len(c); pr = (h + l + 2 * o + 2 * c) / 6.0
    sm = pr.copy(); aml = np.full(n, np.nan); col = np.full(n, np.nan)
    s = Fr + Lag
    if n <= s + 1: return aml, col
    aml[s - 1] = sm[s - 1]; cl = 1.0
    for i in range(s, n):
        hh = h[i]; ll = l[i]
        for k in range(1, Fr):
            if h[i - k] > hh: hh = h[i - k]
            if l[i - k] < ll: ll = l[i - k]
        hh2 = h[i - Fr]; ll2 = l[i - Fr]
        for k in range(Fr + 1, 2 * Fr):
            if h[i - k] > hh2: hh2 = h[i - k]
            if l[i - k] < ll2: ll2 = l[i - k]
        r1 = (hh - ll) / Fr; r2 = (hh2 - ll2) / Fr; r3 = (max(hh, hh2) - min(ll, ll2)) / (2 * Fr)
        dim = 0.0
        if r1 + r2 > 0 and r3 > 0: dim = (np.log(r1 + r2) - np.log(r3)) * 1.44269504088896
        al = np.exp(-Lag * (dim - 1.0)); al = min(al, 1.0); al = max(al, 0.01)
        sm[i] = al * pr[i] + (1.0 - al) * sm[i - 1]
        if abs(sm[i] - sm[i - Lag]) >= thr[i]: aml[i] = sm[i]
        else: aml[i] = aml[i - 1]
        if aml[i] > aml[i - 1]: cl = 2.0
        if aml[i] < aml[i - 1]: cl = 0.0
        col[i] = cl
    return aml, col


def ind_color_aml(B, P, Fractal=6, Lag=7):
    """ColorAML：分形维数算 α = exp(−Lag·(D−1)) 夹到 [0.01, 1]，价格 (H+L+2O+2C)/6 指数平滑；
    平滑值比 Lag 根前变动 ≥ Lag² 个 _Point（49 points = 4.9 个 4 位点）才更新 AML。颜色 2 升、0 降、相等保持。"""
    thr = np.asarray(Lag * Lag * P / 10.0, float); thr = np.where(np.isfinite(thr), thr, np.inf)
    return _aml_k(B["h"].astype(float), B["l"].astype(float), B["o"].astype(float), B["c"].astype(float),
                  int(Fractal), int(Lag), thr)


# =====================================================================================
# 指标 3：X2MACandle（22391 的 C，照第 38 批 22392）
# =====================================================================================
def ind_x2macandle(B, m1=0, l1=12, p1=15, m2=4, l2=5, p2=15):
    """X2MACandle：开/收各做 XMA(SMA12, begin 0) → XMA(JJMA5, phase 15, begin=GetStartBars(SMA,12)=12)。
    Gap=10 源码直接和 |open−close| 的价格差比较（没乘 _Point），外汇上恒成立 ⇒ 烛体开盘 = 上一根的平滑收盘，
    颜色 = 平滑收盘相对上一根：2 升 / 0 降 / 1 平。"""
    sb = SM.get_start_bars(m1, l1, p1)
    C = SM.xma(m2, SM.xma(m1, B["c"], l1, p1, begin=0), l2, p2, begin=sb)
    return color_slope(C, sb + SM.get_start_bars(m2, l2, p2) + 1)


# =====================================================================================
# 指标 4：JFatl / JFatlCandle（22300）
# =====================================================================================
def ind_jfatl(B, ipc, length=5, phase=100):
    """JFatl：FATL（39 抽头 FIR，从第 38 根起）→ JJMA(length, phase, begin=38)。"""
    f = SM.fatl(PS(B, ipc), begin=0)
    return SM.jjma(f, length, phase, begin=38)


def ind_jfatl_candle(B, length=5, phase=100):
    """JFatlCandle：对开盘价、收盘价各算 JFatl；颜色（缓冲 4）= 2（开 < 收）、0（开 > 收）、1（相等）。"""
    jo = ind_jfatl(B, 2, length, phase); jc = ind_jfatl(B, 1, length, phase)
    with np.errstate(invalid="ignore"):
        col = np.where(jo < jc, 2.0, np.where(jo > jc, 0.0, 1.0))
    col[~(np.isfinite(jo) & np.isfinite(jc))] = np.nan
    return col


# =====================================================================================
# 指标 5：ColorXvaMA_Digit（16341）
# =====================================================================================
def ind_xvama_digit(B, P, l1=15, l2=5, ph2=100, digit=2):
    """ColorXvaMA_Digit：X = EMA15(收)（begin 0）；L4 = int(15/4)=3、L8 = L12 = 1 根前的 X；
    vel = X−X₃、acc = X−2X₃+X₁、aaa = X−3X₃+3X₁−X₁；vama = X+vel+acc/2+aaa/6；
    xvama = JJMA(5, 相位 100, begin=GetStartBars(EMA)=0)；按 _Point·10^Digit（= 10 个 4 位点）取整。
    颜色（缓冲 1）：取整后上升 1、下降 0、不变沿用。环形缓冲里还没写过的格子按 0（只影响最开头几根）。"""
    X = SM.ema(B["c"].astype(float), l1, begin=0)
    L4 = int(l1 / 4); L8 = int(l1 / 8); L12 = int(l1 / 12)
    def lag(k): return np.nan_to_num(sh(X, k), nan=0.0) if k > 0 else X
    X4, X8, X12 = lag(L4), lag(L8), lag(L12)
    vel = X - X4; acc = X - 2 * X4 + X8; aaa = X - 3 * X4 + 3 * X8 - X12
    vama = X + vel + acc / 2 + aaa / 6
    xv = SM.jjma(vama, l2, ph2, begin=SM.get_start_bars(1, l1, 15))
    u = 10 ** (digit - 1) * np.asarray(P, float)
    return _round_color(xv, u, 40, 1.0, 0.0)


# =====================================================================================
# 指标 6：FineTuningMA（13628）
# =====================================================================================
def ind_finetuning_ma(B, FTMA=10, rank1=2.0, rank2=2.0, rank3=2.0, shift1=1.0, shift2=1.0, shift3=1.0, ipc=6):
    """FineTuningMA：权重 PM[h]（h=0 最新）按源码公式算再归一；默认 shift=1 ⇒ 全部权重相等 ⇒ 典型价 (H+L+C)/3 的 10 根 SMA。"""
    N = int(FTMA); pm = np.zeros(N)
    for h in range(N):
        x = h / (N - 1.0)
        v = shift1 + x ** rank1 * (1.0 - shift1)
        v = (shift2 + (1 - x) ** rank2 * (1.0 - shift2)) * v
        if x < 0.5: v = (shift3 + (1 - x * 2.0) ** rank3 * (1.0 - shift3)) * v
        else: v = (shift3 + (x * 2.0 - 1.0) ** rank3 * (1.0 - shift3)) * v
        pm[h] = v
    pm = pm / pm.sum()
    p = PS(B, ipc); n = len(p); out = np.full(n, np.nan)
    if n > N:
        W = np.lib.stride_tricks.sliding_window_view(p, N)          # W[i] = p[i..i+N-1]，最新在最后
        out[N - 1:] = W @ pm[::-1]
    out[:N] = np.nan                                                 # 源码从第 FTMA 根起算
    return out


# =====================================================================================
# 指标 7：ColorZerolagDeMarker（14065）
# =====================================================================================
@njit(cache=False)
def _slow_k(fast, sm, start):
    n = len(fast); slow = np.full(n, np.nan)
    if n <= start: return slow
    slow[start] = fast[start] / sm
    k = (sm - 1.0) / sm
    for i in range(start + 1, n):
        slow[i] = fast[i] / sm + slow[i - 1] * k
    return slow


def ind_zerolag_demarker(B, smoothing=15, F=(0.05, 0.10, 0.16, 0.26, 0.43), Pd=(8, 21, 34, 55, 89)):
    """ColorZerolagDeMarker：Fast = 0.05·DeM8 + 0.10·DeM21 + 0.10·DeM34（源码第 3 项误用 Factor2，照字面）+ 0.26·DeM55 + 0.43·DeM89；
    Slow 从第 StartBar = 3·89+2 = 269 根起：首值 = Fast/15，之后 Slow = Fast/15 + Slow前·14/15。缓冲 0 = Fast、1 = Slow。"""
    d = [demarker_mt5(B, p) for p in Pd]
    fast = F[0] * d[0] + F[1] * d[1] + F[1] * d[2] + F[3] * d[3] + F[4] * d[4]
    start = 3 * max(Pd) + 2
    slow = _slow_k(np.asarray(fast, float), float(smoothing), int(start))
    fast = np.where(np.isfinite(slow), fast, np.nan)
    return fast, slow


# =====================================================================================
# 指标 8：Loco（14425）
# =====================================================================================
@njit(cache=False)
def _loco_k(p, L):
    n = len(p); col = np.full(n, np.nan); start = L + 1
    if n <= start: return col
    prv = p[start]; last = np.nan
    for bar in range(start, n):
        s0 = p[bar]; s1 = p[bar - L]
        if s0 == prv:
            res = prv
        elif s1 > prv and s0 > prv:
            res = max(prv, s0 * 0.999); last = 0.0
        elif s1 < prv and s0 < prv:
            res = min(prv, s0 * 1.001); last = 1.0
        else:
            if s0 > prv:
                res = s0 * 0.999; last = 0.0
            else:
                res = s0 * 1.001; last = 1.0
        col[bar] = last
        prv = res
    return col


def ind_loco(B, Length=1, ipc=1):
    """Loco：价格比前值高且 Length 根前也高 → 线 = max(前值, 价·0.999)，颜色 0；都低 → min(前值, 价·1.001)，颜色 1；
    一高一低 → 按当前价翻到 价·0.999（0）或 价·1.001（1）。价格恰好等于前值时源码不写颜色，这里沿用上一根。"""
    return _loco_k(PS(B, ipc).astype(float), int(Length))


# =====================================================================================
# 指标 9：ColorMETRO_Stochastic（14463）
# =====================================================================================
@njit(cache=False)
def _metro_k(x, fast, slow):
    """ColorMETRO 递推（照第 35 批 color_metro；源码初值 ±999999，与 ±DBL_MAX 等价）。返回 Line1（快）、Line2（慢）。"""
    n = len(x); L1 = np.full(n, np.nan); L2 = np.full(n, np.nan)
    BIG = 999999.0
    fmax1 = -BIG; fmin1 = BIG; smax1 = -BIG; smin1 = BIG; ft = 0; st = 0
    for i in range(n):
        r = x[i]
        fmax0 = r + 2 * fast; fmin0 = r - 2 * fast
        if r > fmax1: ft = 1
        if r < fmin1: ft = -1
        if ft > 0 and fmin0 < fmin1: fmin0 = fmin1
        if ft < 0 and fmax0 > fmax1: fmax0 = fmax1
        smax0 = r + 2 * slow; smin0 = r - 2 * slow
        if r > smax1: st = 1
        if r < smin1: st = -1
        if st > 0 and smin0 < smin1: smin0 = smin1
        if st < 0 and smax0 > smax1: smax0 = smax1
        if ft > 0: L1[i] = fmin0 + fast
        if ft < 0: L1[i] = fmax0 - fast
        if st > 0: L2[i] = smin0 + slow
        if st < 0: L2[i] = smax0 - slow
        fmin1 = fmin0; fmax1 = fmax0; smin1 = smin0; smax1 = smax0
    return L1, L2


def ind_color_metro_stoch(B, K=5, Dp=3, S=3, fast=5, slow=15):
    """ColorMETRO_Stochastic：输入是 iStochastic(5,3,3,SMA,Low/High) 的信号线（缓冲 1，源码就是取信号线），
    预热期的值按 0（MT5 Stochastic 前几根是 0）；StepSizeFast 5 / StepSizeSlow 15 的阶梯线。缓冲 0 = 快线、1 = 慢线。"""
    _, sig = stoch_mt5(B, K, Dp, S)
    return _metro_k(nz(sig), float(fast), float(slow))


# =====================================================================================
# 指标 10：CCI_Histogram（15010）
# =====================================================================================
def ind_cci_hist(B, n=14, hi=100, lo=-100):
    """CCI_Histogram：MT5 iCCI(14, 收盘)；颜色（缓冲 1）CCI > 100 → 0，< −100 → 2，其余 1。"""
    v = cci_close(B["c"], n)
    with np.errstate(invalid="ignore"):
        col = np.where(v > hi, 0.0, np.where(v < lo, 2.0, 1.0))
    col[~np.isfinite(v)] = np.nan
    return col


# =====================================================================================
# 指标 11：NRTR（15245）
# =====================================================================================
@njit(cache=False)
def _nrtr_close_k(h, l, c, period, start):
    n = len(c); su = np.zeros(n); sd = np.zeros(n); tu = np.zeros(n); td = np.zeros(n)
    if n <= start: return tu, td, su, sd
    trend = 0; trend_prev = 0; price = c[start]; value = c[start]
    for bar in range(start, n):
        ar = 0.0
        for k in range(period): ar += abs(h[bar - k] - l[bar - k])
        dK = (ar / period) / c[bar]                 # 源码 dK = 平均振幅/10^(EURUSD位数−本品种位数−iDig)，外汇上就是平均振幅（价格单位≈相对值），这里除以价格
        if trend >= 0:
            price = max(price, c[bar]); value = max(value, price * (1.0 - dK))
            if c[bar] < value:
                price = c[bar]; value = price * (1.0 + dK); trend = -1
        elif trend <= 0:
            price = min(price, c[bar]); value = min(value, price * (1.0 + dK))
            if c[bar] > value:
                price = c[bar]; value = price * (1.0 - dK); trend = 1
        if trend > 0: tu[bar] = value
        if trend < 0: td[bar] = value
        if trend_prev < 0 and trend > 0: su[bar] = tu[bar]
        if trend_prev > 0 and trend < 0: sd[bar] = td[bar]
        trend_prev = trend
    return tu, td, su, sd


def ind_nrtr(B, period=10):
    """NRTR（收盘版，和第 37 批的 NRTR_extr 一样的 dK 换算，但用收盘而不是最高/最低）。
    缓冲 0 TrendUp、1 TrendDown、2 SignUp、3 SignDown。起点 = 第 period 根，price=value=该根收盘，trend=0。"""
    return _nrtr_close_k(B["h"].astype(float), B["l"].astype(float), B["c"].astype(float), int(period), int(period))


# =====================================================================================
# 指标 12：MaChannel（15619）
# =====================================================================================
@njit(cache=False)
def _machannel_k(h, l, U, Dn, R):
    n = len(h); tu = np.zeros(n); td = np.zeros(n); su = np.zeros(n); sd = np.zeros(n)
    trend_prev = 0; up_prev = 0.0; down_prev = 0.0
    for bar in range(n):
        if not (np.isfinite(U[bar]) and np.isfinite(Dn[bar]) and np.isfinite(R[bar])):
            continue
        trend = trend_prev
        up = U[bar] + R[bar]; down = Dn[bar] + R[bar]          # 源码两条线都是 +dRenge（照字面）
        if trend_prev == 1:
            if down < down_prev and down_prev != 0: down = down_prev
        elif trend_prev == -1:
            if up > up_prev and up_prev != 0: up = up_prev
        if h[bar] > up: trend = 1
        elif l[bar] < down: trend = -1
        if trend == -1: td[bar] = up
        elif trend == 1: tu[bar] = down
        if trend_prev <= 0 and trend > 0: su[bar] = tu[bar]
        if trend_prev >= 0 and trend < 0: sd[bar] = td[bar]
        up_prev = up; down_prev = down; trend_prev = trend
    return tu, td, su, sd


def ind_machannel(B, P, method=7, length=8, phase=15, renge_pts=600):
    """MaChannel（EA 传 T3, 8, 15；Renge 用指标默认 600 points = 60 个 4 位点，oneWay=true）：
    up = XMA(最高价) + Renge、down = XMA(最低价) + Renge（源码下轨也是 +Renge，照字面）；
    oneWay：上一根多头时 down 不许下降，空头时 up 不许上升；最高 > up → 多，否则最低 < down → 空。
    缓冲 0 TrendUp（多头时 = down）、1 TrendDown（空头时 = up）、2 SignUp、3 SignDown。"""
    U = SM.xma(method, B["h"].astype(float), length, phase, begin=0)
    Dn = SM.xma(method, B["l"].astype(float), length, phase, begin=0)
    R = renge_pts / 10.0 * np.asarray(P, float)
    return _machannel_k(B["h"].astype(float), B["l"].astype(float), U, Dn, R)


# =====================================================================================
# 指标 13：Chaikin_Volatility_Stochastic（15780）
# =====================================================================================
def ind_chaikin_vol_stoch(B, m=1, xlen=10, xph=15, stoc=5, wma=5):
    """Chaikin_Volatility_Stochastic：xr = XMA(EMA10)(最高−最低)（begin 0）；最近 stoc=5 根（含本根）xr 的随机值
    (xr−min)/(max−min)（分母 0 时 0）；Ind = 100·LWMA5(随机值)（begin = GetStartBars(EMA)+5 = 5）；触发线 = 前一根 Ind。"""
    xr = SM.xma(m, (B["h"] - B["l"]).astype(float), xlen, xph, begin=0)
    hh = rmax(xr, stoc); ll = rmin(xr, stoc)
    with np.errstate(invalid="ignore", divide="ignore"):
        v = np.where(hh - ll != 0, (xr - ll) / (hh - ll), 0.0)
    v[~np.isfinite(hh)] = 0.0
    b2 = SM.get_start_bars(m, xlen, xph) + stoc
    ind = 100 * SM.lwma(v, wma, begin=b2)
    return ind, sh(ind)


# =====================================================================================
# 指标 14：iStochKomposter（15781）
# =====================================================================================
def ind_istoch_komposter(B, K=5, Dp=3, S=3, up_lv=70, dn_lv=30):
    """iStochKomposter：iStochastic(5,3,3) 主线上穿 30（本根 > 30、前根 ≤ 30）→ 买箭头（缓冲 1）；
    下穿 70（本根 < 70、前根 ≥ 70）→ 卖箭头（缓冲 0）。箭头位置（低−3/8 ATR）不影响信号。"""
    main, _ = stoch_mt5(B, K, Dp, S); pm = sh(main)
    with np.errstate(invalid="ignore"):
        buy = (main > dn_lv) & (pm <= dn_lv); sell = (main < up_lv) & (pm >= up_lv)
    st = K + Dp + S + 2
    buy[:st] = False; sell[:st] = False
    return buy, sell


# =====================================================================================
# 指标 15：i-CAi_StDev（16015）
# =====================================================================================
@njit(cache=False)
def _cai_k(price, xma, sd, mrt):
    n = len(price); line = np.full(n, np.nan)
    for bar in range(1, n):
        if not (np.isfinite(xma[bar]) and np.isfinite(sd[bar])):
            continue
        if bar > mrt and np.isfinite(line[bar - 1]): pv = line[bar - 1]
        else: pv = xma[bar]
        ps = sd[bar] * sd[bar]; pd2 = (pv - xma[bar]) ** 2
        if pd2 < ps or pd2 == 0: k = 0.0
        else: k = 1.0 - ps / pd2
        line[bar] = pv + k * (xma[bar] - pv)
    return line


def ind_cai_stdev(B, xlen=12, ipc=1, k1=1.5, k2=2.5, std_period=9):
    """i-CAi_StDev：xma = SMA12(收)（begin 1）；stdev = sqrt(Σ(价−xma[t])²/12)（StdDevSeries，begin 1）；
    CAi：prev = 上一根 CAi（第 min_rates_total=12+9=21 根以后，否则 = xma），k = 0（(prev−xma)² < stdev² 或 =0）否则 1−stdev²/(prev−xma)²，
    CAi = prev + k·(xma−prev)。d = CAi 一阶差分；最近 9 个 d 的总体标准差 S；
    Bulls1/2（缓冲 3/5）：d > 1.5S；Bears1/2（缓冲 2/4）：d < −1.5S（两档合起来就是越过 1.5S）。返回 (CAi, 多箭头, 空箭头)。
    源码 NormalizeDouble(_Digits+2) 的舍入忽略。"""
    p = PS(B, ipc).astype(float)
    xm = SM.sma(p, xlen, begin=1)
    sd = SM.stddev(p, xm, xlen, 1.0, begin=1)
    mrt = SM.get_start_bars(0, xlen, 15) + std_period
    line = _cai_k(p, xm, sd, int(mrt))
    d = np.r_[np.nan, np.diff(line)]
    S = pd.Series(d).rolling(std_period).std(ddof=0).to_numpy()
    with np.errstate(invalid="ignore"):
        bull = d > k1 * S; bear = d < -k1 * S
    bull[:mrt + 1] = False; bear[:mrt + 1] = False
    return line, bull, bear


# =====================================================================================
# 指标 16：XROC2_VG（18526）
# =====================================================================================
def ind_xroc2_vg(B, r1=8, m1=4, l1=5, p1=15, r2=14, m2=4, l2=5, p2=15):
    """XROC2_VG（ROCType = MOM）：缓冲 0 = XMA1(收−收[8])（JJMA5，相位 15，begin 9），缓冲 1 = XMA2(收−收[14])（begin 15）。"""
    c = B["c"].astype(float); n = len(c)
    def mom(k):
        idx = np.maximum(np.arange(n) - k, 0); return c - c[idx]
    a = SM.xma(m1, mom(r1), l1, p1, begin=r1 + 1)
    b = SM.xma(m2, mom(r2), l2, p2, begin=r2 + 1)
    return a, b


# =====================================================================================
# 指标 17：XDidi_Index_Cloud（19647）
# =====================================================================================
def ind_xdidi(B, cl=3, md=8, lg=20, ipc=1):
    """XDidi_Index_Cloud（Revers=false）：Up（缓冲 0）= SMA3/SMA8，Dn（缓冲 1）= SMA20/SMA8（都是收盘，begin 0）。"""
    p = PS(B, ipc).astype(float)
    cur = SM.sma(p, cl, begin=0); med = SM.sma(p, md, begin=0); lon = SM.sma(p, lg, begin=0)
    return cur / med, lon / med


# =====================================================================================
# 指标 18：AbsolutelyNoLagLwma（20794，照第 38 批 22392）
# =====================================================================================
def ind_abs_nolag_lwma(B, length=7):
    """AbsolutelyNoLagLwma：LWMA(收盘, 7) 再做一次 LWMA(7)；颜色缓冲(1) 2 升 0 降 1 平。"""
    l2 = lwma(lwma(B["c"].astype(float), length), length)
    return color_slope(l2, 2 * length + 1)


# =====================================================================================
# 指标 19：AbsolutelyNoLagLwma_Range_Channel（21540）
# =====================================================================================
def ind_nolag_range_channel(B, length=7):
    """上线 = LWMA7(LWMA7(最高))，下线 = LWMA7(LWMA7(最低))。颜色（缓冲 8）：默认 4；收 > 上线 → 3（阳/平）或 2（阴）；
    收 < 下线 → 0（阴/平）或 1（阳）。"""
    up = lwma(lwma(B["h"].astype(float), length), length); dn = lwma(lwma(B["l"].astype(float), length), length)
    o, c = B["o"], B["c"]
    with np.errstate(invalid="ignore"):
        u = c > up; d = c < dn
    col = np.full(len(c), 4.0)
    col = np.where(u, np.where(c >= o, 3.0, 2.0), col)
    col = np.where(d, np.where(c <= o, 0.0, 1.0), col)
    col[~(np.isfinite(up) & np.isfinite(dn))] = np.nan
    return col


# =====================================================================================
# 指标 20：ColorXPWMA_Digit（21794）
# =====================================================================================
def ind_xpwma_digit(B, P, iPeriod=1, iPower=2.00001, method=0, length=5, phase=15, ipc=1, digit=2):
    """ColorXPWMA_Digit：PWMA = Σ(iPeriod−k)^Power·价[t−k] / Σ权重（EA 传 iPeriod=1 ⇒ 就是收盘价），从第 iPeriod 根起；
    再 XMA(SMA5, begin=iPeriod)，按 _Point·10^Digit（= 10 个 4 位点）取整；颜色（缓冲 1）升 2、降 0、不变沿用。"""
    p = PS(B, ipc).astype(float); n = len(p); N = int(iPeriod)
    w = np.array([(N - k) ** iPower for k in range(N)])
    pw = np.full(n, np.nan)
    if n >= N:
        W = np.lib.stride_tricks.sliding_window_view(p, N)
        pw[N - 1:] = W @ w[::-1] / w.sum()
    pw[:N] = np.nan
    xp = SM.xma(method, pw, length, phase, begin=N)
    u = 10 ** (digit - 1) * np.asarray(P, float)
    return _round_color(xp, u, N + SM.get_start_bars(method, length, phase) + 1, 2.0, 0.0)


# =====================================================================================
# EA 函数
# =====================================================================================
def X22391(D, c):
    """Exp_Skyscraper_Fix_ColorAML_X2MACandle_MMRec（H4）：三套独立系统、各自多空两个 magic（6 本账），止损 100、止盈 200 点。
    A = Skyscraper_Fix 颜色线、B = ColorAML 颜色（两者同已测 22346）、C = X2MACandle 颜色（同已测 22392 的 C 部分，但周期 H4）。"""
    tf = "H4"; B = tf_bars(D, tf); P = tf_points(D, B, tf); ea = "mt5_22391_Skyscraper_ColorAML_X2MACandle"
    _, _, ca = ind_skyscraper(B)
    _, cb = ind_color_aml(B, P)
    cc = ind_x2macandle(B)
    out = []
    a = color_flags(ca, [0.0], [1.0])
    out += exp_duplex(D, B, a[0], a[1], a[2], a[3], P, 100, 200, c, ea, tf, 30)
    for col, warm in ((cb, 30), (cc, 50)):
        f = color_flags(col, [2.0], [0.0])
        out += exp_duplex(D, B, f[0], f[1], f[2], f[3], P, 100, 200, c, ea, tf, warm)
    return sorted(out, key=lambda r: (r["s"], r["d"]))


def X22300(D, c):
    """Exp_JFatlCandle_MMRec（H12）：JFatlCandle 颜色刚变 2 → 开多、颜色 2 → 平空；刚变 0 → 开空、0 → 平多；多空按 magic 分两本账。"""
    tf = "H12"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    f = color_flags(ind_jfatl_candle(B, 5, 100), [2.0], [0.0])
    return exp_duplex(D, B, f[0], f[1], f[2], f[3], P, 100, 200, c, "mt5_22300_JFatlCandle_MMRec", tf, 75)


def X18526(D, c):
    """Exp_XROC2_VG_X2：H6 的 XROC2_VG 快线 > 慢线 → Trend +1，< → −1；M30 快线上穿慢线（前 ≤、本 >）且 Trend>0 → 开多，
    下穿且 Trend<0 → 开空；Trend<0 平多、Trend>0 平空（小周期信号不平仓）。"""
    Bb = tf_bars(D, "H6"); ub, db = ind_xroc2_vg(Bb)
    with np.errstate(invalid="ignore"):
        tb = np.where(ub > db, 1.0, np.where(ub < db, -1.0, 0.0))
    tb[:50] = 0
    tf = "M30"; Bs = tf_bars(D, tf); P = tf_points(D, Bs, tf)
    k = htf_map(Bs, tf, Bb, "H6"); trend = np.where(k >= 0, tb[np.clip(k, 0, None)], 0.0)
    us, ds = ind_xroc2_vg(Bs); pu, pd_ = sh(us), sh(ds)
    with np.errstate(invalid="ignore"):
        bo = (trend > 0) & (us > ds) & (pu <= pd_)
        so = (trend < 0) & (us < ds) & (pu >= pd_)
    return exp_net(D, Bs, bo, trend < 0, so, trend > 0, P, 100, 200, c, "mt5_18526_XROC2_VG_X2", tf, 50)


def X16341(D, c):
    """Exp_ColorXvaMA_Digit（H8）：颜色变 1（升）→ 开多、颜色 1 → 平空；变 0（降）→ 开空、颜色 0 → 平多。"""
    tf = "H8"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    f = color_flags(ind_xvama_digit(B, P), [1.0], [0.0])
    return exp_net(D, B, f[0], f[1], f[2], f[3], P, 100, 200, c, "mt5_16341_ColorXvaMA_Digit", tf, 45)


def X19647(D, c):
    """Exp_XDidi_Index_Cloud_Duplex（H4）：多单簿：Up 上穿 Dn（前 ≤）开多、Up < Dn 平多；空单簿：Up 下穿 Dn（前 ≥）开空、Up > Dn 平空。"""
    tf = "H4"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    u, d = ind_xdidi(B)
    f = cross_flags(u, d, strict=False)
    return exp_duplex(D, B, f[0], f[1], f[2], f[3], P, 100, 200, c, "mt5_19647_XDidi_Index_Cloud_Duplex", tf, 25)


def X15619(D, c):
    """Exp_MaChannel（H1）：SignUp 箭头 → 开多平空，SignDown → 开空平多；另外 TrendUp 线存在 → 平空，TrendDown 线存在 → 平多。"""
    tf = "H1"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    tu, td, su, sd = ind_machannel(B, P)
    return exp_net(D, B, su != 0, td != 0, sd != 0, tu != 0, P, 100, 200, c, "mt5_15619_MaChannel", tf, 20)


def X15010(D, c):
    """Exp_CCI_Histogram（H4）：颜色变 0（CCI 由 ≤100 升到 >100）→ 开多、颜色 0 → 平空；变 2（CCI < −100）→ 开空、2 → 平多。"""
    tf = "H4"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    f = color_flags(ind_cci_hist(B), [0.0], [2.0])
    return exp_net(D, B, f[0], f[1], f[2], f[3], P, 100, 200, c, "mt5_15010_CCI_Histogram", tf, 20)


def X20794(D, c):
    """Exp_AbsolutelyNoLagLwma（H4）：颜色变 2 → 开多、2 → 平空；变 0 → 开空、0 → 平多。"""
    tf = "H4"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    f = color_flags(ind_abs_nolag_lwma(B, 7), [2.0], [0.0])
    return exp_net(D, B, f[0], f[1], f[2], f[3], P, 100, 200, c, "mt5_20794_AbsolutelyNoLagLwma", tf, 20)


def X14463(D, c):
    """Exp_ColorMETRO_Stochastic（H8）：快线上穿慢线（前 ≤、本 >）→ 开多，快 > 慢 → 平空；反之对称。"""
    tf = "H8"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    f1, f2 = ind_color_metro_stoch(B)
    f = cross_flags(f1, f2, strict=False)
    return exp_net(D, B, f[0], f[1], f[2], f[3], P, 100, 200, c, "mt5_14463_ColorMETRO_Stochastic", tf, 30)


def X14065(D, c):
    """Exp_ColorZerolagDeMarker（H3）：Fast 上穿 Slow（前 <、本 >）→ 开多、Fast > Slow → 平空；反之对称。"""
    tf = "H3"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    fa, sl = ind_zerolag_demarker(B)
    f = cross_flags(fa, sl, strict=True)
    return exp_net(D, B, f[0], f[1], f[2], f[3], P, 100, 200, c, "mt5_14065_ColorZerolagDeMarker", tf, 275)


def X15781(D, c):
    """Exp_iStochKomposter（H1）：买箭头 → 开多平空，卖箭头 → 开空平多；本根没箭头时按最近一个箭头平反向仓。"""
    tf = "H1"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    buy, sell = ind_istoch_komposter(B)
    bc, sc = arrow_close(buy, sell)
    return exp_net(D, B, buy, bc, sell, sc, P, 100, 200, c, "mt5_15781_iStochKomposter", tf, 20)


def X21794(D, c):
    """Exp_ColorXPWMA_Digit_NN3_MMRec：同一指标三套系统，各自多空两个 magic：A H8（止损 300/止盈 1000 点）、
    B H4（200/600）、C H1（100/300）。颜色变 2 → 开多、2 → 平空；变 0 → 开空、0 → 平多。MMRec 忽略。"""
    ea = "mt5_21794_ColorXPWMA_Digit_NN3"; out = []
    for tf, slp, tpp in (("H8", 300, 1000), ("H4", 200, 600), ("H1", 100, 300)):
        B = tf_bars(D, tf); P = tf_points(D, B, tf)
        f = color_flags(ind_xpwma_digit(B, P), [2.0], [0.0])
        out += exp_duplex(D, B, f[0], f[1], f[2], f[3], P, slp, tpp, c, ea, tf, 20)
    return sorted(out, key=lambda r: (r["s"], r["d"]))


def X13628(D, c):
    """Exp_FineTuningMA（H4）：FineTuningMA 由降转升（v[j−1] < v[j]、v[j−2] > v[j−1]）→ 开多，升 → 平空；反之对称。"""
    tf = "H4"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    f = slope_flags(ind_finetuning_ma(B), strict_prev=True)
    return exp_net(D, B, f[0], f[1], f[2], f[3], P, 100, 200, c, "mt5_13628_FineTuningMA", tf, 15)


def X16015(D, c):
    """Exp_i-CAi_StDev（H4）：开仓按箭头（POINT）：Bulls1/Bulls2 → 开多，Bears1/Bears2 → 开空；
    平仓按线方向（DIRECT）：CAi 下降 → 平多，上升 → 平空。"""
    tf = "H4"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    line, bull, bear = ind_cai_stdev(B)
    pl = sh(line)
    with np.errstate(invalid="ignore"):
        bc = pl > line; sc = pl < line
    return exp_net(D, B, bull, bc, bear, sc, P, 100, 200, c, "mt5_16015_i-CAi_StDev", tf, 25)


def X15245(D, c):
    """Exp_NRTR（H1）：SignUp 箭头 → 开多平空，SignDown → 开空平多；另外 TrendUp 线存在 → 平空，TrendDown 线存在 → 平多。"""
    tf = "H1"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    tu, td, su, sd = ind_nrtr(B, 10)
    return exp_net(D, B, su != 0, td != 0, sd != 0, tu != 0, P, 100, 200, c, "mt5_15245_NRTR", tf, 15)


def X21540(D, c):
    """Exp_AbsolutelyNoLagLwma_Range_Channel_Tm_Plus（H4）：颜色刚进入 {2,3}（收盘在上线之上）→ 开多、{2,3} → 平空；
    刚进入 {0,1}（收盘在下线之下）→ 开空、{0,1} → 平多；持仓满 960 分钟平仓。"""
    tf = "H4"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    f = color_flags(ind_nolag_range_channel(B, 7), [2.0, 3.0], [0.0, 1.0])
    return exp_net(D, B, f[0], f[1], f[2], f[3], P, 100, 200, c, "mt5_21540_NoLagLwma_Range_Channel_Tm_Plus", tf, 20,
                   maxhold=960)


def X14425(D, c):
    """Exp_Loco（H8）：颜色变 0（Loco 向上）→ 开多、颜色 0 → 平空；变 1 → 开空、1 → 平多。"""
    tf = "H8"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    f = color_flags(ind_loco(B, 1, 1), [0.0], [1.0])
    return exp_net(D, B, f[0], f[1], f[2], f[3], P, 100, 200, c, "mt5_14425_Loco", tf, 20)


def X15780(D, c):
    """Exp_Chaikin_Volatility_Stochastic（H4）：Ind 上穿触发线（= Ind 由降转升，前一根严格 <）→ 开多、Ind > 触发 → 平空；反之对称。"""
    tf = "H4"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    ind, trg = ind_chaikin_vol_stoch(B)
    f = cross_flags(ind, trg, strict=True)
    return exp_net(D, B, f[0], f[1], f[2], f[3], P, 100, 200, c, "mt5_15780_Chaikin_Volatility_Stochastic", tf, 25)


FUNCS = [X22391, X22300, X18526, X16341, X19647, X15619, X15010, X20794, X14463, X14065,
         X15781, X21794, X13628, X16015, X15245, X21540, X14425, X15780]
