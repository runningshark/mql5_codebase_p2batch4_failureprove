# -*- coding: utf-8 -*-
"""第 41 批：list_41.json 里能翻成规则的 EA（含它们用到的自定义指标）。规则见 rules_41.md，25 个的去留见 triage_41.json。
本批全部是 Kositsin 的 Exp_ 系列（TradeAlgorithms.mqh，净额账户；按 Buy/Sell magic 分开的按多空独立两本账）。
每个自定义指标翻成一个 ind_* 函数；Kositsin 平滑库用 smooth.py（SM.xma / SM.jjma / SM.sma / SM.lwma），不自己重写。
BrainTrend2_V2、X2MACandle、SilverTrend 三个指标和已测批次（22392、20943）同源同文，照抄那几批的翻译保持一致。"""
from smooth import *          # 先导入 smooth，再导入 eng，让 eng 的 sma/ema 等同名函数生效；smooth 的平滑一律写 SM.xxx
import smooth as SM
from eng import *
import numpy as np
import pandas as pd
from numba import njit


# =====================================================================================
# 小工具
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
def shf(x, k=1): return sh(np.asarray(x, float), k)


def run_book2(D, B, ent, exl, exs, stops, mode, coin, ea, tf, maxhold=MAXHOLD_MIN, overlap=False):
    """同 eng.run_book，但平多 exl / 平空 exs 是两个独立的布尔数组（同一根可能同时平多和平空）。
    第 j 根收盘出信号，第 j+1 根开盘先平后开（平仓那一分钟可以进新单）。"""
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


TFMS = {"M30": 30 * MIN, "H1": H, "H2": 2 * H, "H4": 4 * H, "H6": 6 * H, "H8": 8 * H, "H12": 12 * H}


def tf_bars(D, tf):
    """H1/H4 照 eng 默认（UTC 整点）；H2/H6/H8/H12 按服务器零点对齐 bars(D, k·H, SRV)（第 40 批起的统一做法）。"""
    if tf in ("H2", "H6", "H8", "H12"):
        return bars(D, TFMS[tf], SRV)
    return bars(D, TFMS[tf])


def tf_points(D, B, tf):
    """1 点（4 位点）：H1/H4 = ATR14/PTS；H2/H6/H8/H12 = 该 K 线收盘时刻之前最后一根已收盘 H4（UTC 整点）的 ATR14/25。"""
    if tf in PTS:
        return atr(B, 14) / PTS[tf]
    B4 = bars(D, 4 * H); P4 = atr(B4, 14) / PTS["H4"]
    idx = np.searchsorted(B4["t"] + 4 * H, B["t"] + TFMS[tf], "right") - 1
    return np.where(idx >= 0, P4[np.clip(idx, 0, None)], np.nan)


def _clean(a, warm):
    a = np.asarray(a, bool).copy(); a[:warm] = False; return a


def exp_net(D, B, bo, bc, so, sc, P, c, ea, tf, warm, slp=100, tpp=200, maxhold=MAXHOLD_MIN):
    """Exp_ 系列净额账户：bo 开多、bc 平多、so 开空、sc 平空（第 j 根收盘的标志，j+1 开盘先平后开）。
    同向已有持仓不再开；反向持仓没被平掉时不开。止损止盈 = slp/tpp 个 4 位点（StopLoss_/TakeProfit_ ÷10）。"""
    bo, so, bc, sc = (_clean(x, warm) for x in (bo, so, bc, sc))
    ent = np.where(bo, 1, np.where(so, -1, 0))
    return run_book2(D, B, ent, bc, sc, stopsP(P, slp, tpp, 0), 0, c, ea, tf, maxhold=maxhold)


def exp_duplex(D, B, bo, bc, so, sc, P, c, ea, tf, warm, slp=100, tpp=200):
    """Buy/Sell 各一个 magic（对冲账户）：多单和空单各自一本账，可以同时一多一空。"""
    n = len(B["c"]); z = np.zeros(n, bool)
    eL = np.where(_clean(bo, warm), 1, 0); eS = np.where(_clean(so, warm), -1, 0)
    st = stopsP(P, slp, tpp, 0)
    return (run_book2(D, B, eL, _clean(bc, warm), z, st, 0, c, ea, tf) +
            run_book2(D, B, eS, z, _clean(sc, warm), st, 0, c, ea, tf))


def arrow_close(up, dn):
    """Exp_ 箭头类 EA 的平仓标志：本根有买箭头 → 平空，有卖箭头 → 平多；本根没箭头时往前找最近一根有箭头的
    （同一根两种箭头时先看买箭头），按它的方向平反向仓。返回 (平多, 平空)。"""
    up = np.asarray(up, bool); dn = np.asarray(dn, bool)
    cur = np.where(up, 1, np.where(dn, -1, 0)).astype(float)
    s = pd.Series(np.where(cur != 0, cur, np.nan)).ffill().shift(1).to_numpy()
    none = ~up & ~dn
    exl = dn | (none & (s == -1)); exs = up | (none & (s == 1))
    return exl, exs


def slope_net(D, B, v, P, c, ea, tf, warm, strict_prev=True):
    """X2MA 型（CopyBuffer 3 根）：v[j] > v[j−1] → 平空，且 v[j−1] < v[j−2] → 开多；v[j] < v[j−1] → 平多，且 v[j−1] > v[j−2] → 开空。"""
    v0, v1, v2 = shf(v, 2), shf(v, 1), np.asarray(v, float)
    with np.errstate(invalid="ignore"):
        rise = v1 < v2; fall = v1 > v2
        if strict_prev:
            bo = rise & (v0 > v1); so = fall & (v0 < v1)
        else:
            bo = rise & (v0 >= v1); so = fall & (v0 <= v1)
    return exp_net(D, B, bo, fall, so, rise, P, c, ea, tf, warm)


def cross_net(D, B, a, b, P, c, ea, tf, warm):
    """两线型：a[j] > b[j] → 平空，且 a[j−1] ≤ b[j−1] → 开多；a[j] < b[j] → 平多，且 a[j−1] ≥ b[j−1] → 开空。"""
    with np.errstate(invalid="ignore"):
        up = a > b; dn = a < b
        bo = up & (shf(a) <= shf(b)); so = dn & (shf(a) >= shf(b))
    return exp_net(D, B, bo, dn, so, up, P, c, ea, tf, warm)


def color_slope(x, start=0):
    """颜色 2 上升 / 0 下降 / 1 持平（与第 38 批 22392 的写法一致）。"""
    x = np.asarray(x, float); p = shf(x)
    col = np.where(p < x, 2.0, np.where(p > x, 0.0, 1.0))
    col[~(np.isfinite(x) & np.isfinite(p))] = np.nan; col[:start] = np.nan
    return col


@njit(cache=False)
def _round_color(x, u, start, upc, dnc, init):
    """*_Digit 指标：线按 u 取整（MathRound），取整后上升 upc、下降 dnc、不变沿用上一根颜色。
    u 随 ATR 变，同一根里前后两个值用同一个 u[i] 取整。"""
    n = len(x); col = np.full(n, np.nan); last = init
    for i in range(max(start, 1), n):
        if not (np.isfinite(x[i]) and np.isfinite(x[i - 1]) and np.isfinite(u[i]) and u[i] > 0):
            continue
        tr = np.floor(x[i] / u[i] + 0.5) - np.floor(x[i - 1] / u[i] + 0.5)
        if tr > 0: last = upc
        elif tr < 0: last = dnc
        col[i] = last
    return col


@njit(cache=False)
def _ring_lwma2(p, L):
    """AbsolutelyNoLagLwma 系列的环形缓冲 LWMA(LWMA)：照源码 Recount_ArrayZeroPos（static count=1 起步，
    第 1 根覆盖第 0 根的槽位）逐根算，所以前 2L 根左右和标准 LWMA 不同，之后完全相同。"""
    n = len(p); out = np.empty(n); Pr = np.zeros(L); Lw = np.zeros(L); Cnt = np.zeros(L, np.int64); count = 1
    for bar in range(n):
        Pr[Cnt[0]] = p[bar]
        s = 0.0; sw = 0.0
        for k in range(L):
            w = L - k; sw += w; s += w * Pr[Cnt[k]]
        Lw[Cnt[0]] = s / sw
        s = 0.0; sw = 0.0
        for k in range(L):
            w = L - k; sw += w; s += w * Lw[Cnt[k]]
        out[bar] = s / sw
        count -= 1
        if count < 0: count = L - 1
        for k in range(L):
            Cnt[k] = (k + count) % L
    return out


# ---------------- MT5 内置指标口径 ----------------
@njit(cache=False)
def rsi_mt5(x, n):
    """MT5 RSI.mq5：前 n 个差值简单平均起步，之后 Wilder 平滑；第 n 根之前为 0（照第 32 批）。"""
    m = len(x); out = np.zeros(m); pos = 0.0; neg = 0.0
    if m <= n: return out
    sp = 0.0; sn = 0.0
    for i in range(1, n + 1):
        d = x[i] - x[i - 1]
        if d > 0: sp += d
        else: sn -= d
    pos = sp / n; neg = sn / n
    out[n] = 100 - 100 / (1 + pos / neg) if neg != 0 else (100.0 if pos != 0 else 50.0)
    for i in range(n + 1, m):
        d = x[i] - x[i - 1]
        pos = (pos * (n - 1) + (d if d > 0 else 0.0)) / n
        neg = (neg * (n - 1) + (-d if d < 0 else 0.0)) / n
        out[i] = 100 - 100 / (1 + pos / neg) if neg != 0 else (100.0 if pos != 0 else 50.0)
    return out


@njit(cache=False)
def _ema0(x, n):
    """MT5 ADX.mq5 里的 ExponentialMA 递推，前值从 0 开始。"""
    pr = 2.0 / (n + 1); out = np.zeros(len(x)); prev = 0.0
    for i in range(1, len(x)):
        prev = x[i] * pr + prev * (1 - pr); out[i] = prev
    return out


def adx_mt5(B, n):
    """MT5 ADX.mq5（照第 32 批）：+DM/−DM 只留大的一个，各 ×100/TR，再 EMA(n) 成 +DI/−DI，DX 再 EMA(n) 成 ADX。"""
    h, l, c = B["h"], B["l"], B["c"]
    pdm = nz(np.maximum(h - sh(h), 0)); ndm = nz(np.maximum(sh(l) - l, 0))
    p2 = np.where(pdm > ndm, pdm, 0.0); n2 = np.where(ndm > pdm, ndm, 0.0)
    pc = sh(c); trv = nz(np.maximum(np.maximum(np.abs(h - l), np.abs(h - pc)), np.abs(l - pc)))
    safe = np.where(trv == 0, 1, trv)
    PD = np.where(trv != 0, 100 * p2 / safe, 0.0); ND = np.where(trv != 0, 100 * n2 / safe, 0.0)
    PDI = _ema0(PD, n); NDI = _ema0(ND, n); sm_ = PDI + NDI
    DX = np.where(sm_ != 0, 100 * np.abs(PDI - NDI) / np.where(sm_ == 0, 1, sm_), 0.0)
    return _ema0(DX, n), PDI, NDI


def cci_x(x, n):
    """MT5 iCCI（单一价格序列）：(x − SMA_n) / (0.015 × 平均绝对偏差_n)。"""
    m = sma(x, n)
    md = pd.Series(x).rolling(n).apply(lambda v: np.abs(v - v.mean()).mean(), raw=True).to_numpy()
    return (x - m) / np.where(md == 0, np.nan, 0.015 * md)


def mom_mt5(x, n):
    """MT5 iMomentum = 100 × x / x[−n]。"""
    x = np.asarray(x, float); return 100.0 * x / shf(x, n)


def ema_from(x, n, begin=0):
    """MT5 MovingAverages.mqh ExponentialMAOnBuffer(begin)：buffer[begin]=price[begin]，之后 EMA 递推，之前为 0（照第 34 批）。"""
    x = np.asarray(x, float); y = np.zeros(len(x)); a = 2.0 / (n + 1)
    if begin >= len(x): return y
    y[begin:] = pd.Series(x[begin:]).ewm(alpha=a, adjust=False).mean().to_numpy()
    return y


def trix_mt5(x, n):
    """MT5 TRIX.mq5：三重 EMA（第二级从 n−1、第三级从 2n−2 起算），TRIX = (E3 − E3[−1]) / E3[−1]，3n−3 根之前为 NaN。"""
    e1 = ema_from(x, n, 0); e2 = ema_from(e1, n, n - 1); e3 = ema_from(e2, n, 2 * n - 2)
    p = shf(e3); t = (e3 - p) / np.where(p == 0, np.nan, p); t[:3 * n - 2] = np.nan
    return t


# =====================================================================================
# 指标
# =====================================================================================
def ind_trendless_ag(B, L1=7, pts=600, in100=90, L2=5, ph2=100):
    """12586 TrendlessAG_Hist（DiNapoli 无趋势振荡器）：Res = C − EMA7(C)；对最近 600 根 |Res|（环形缓冲，含本根）排序，
    取升序第 540 个（In100=90%）为 level_100；Res×100/level_100 再 JJMA(5, 相位 100, begin=600)。600 根之前不输出。"""
    c = B["c"].astype(float); n = len(c)
    res = c - SM.xma(1, c, L1, 15, begin=0)
    a = np.abs(res); k = int(pts * in100 // 100); lvl = np.full(n, np.nan)
    if n > pts:
        W = np.lib.stride_tricks.sliding_window_view(a, pts)          # W[m] = a[m .. m+pts−1]
        for s0 in range(0, len(W), 4000):
            blk = W[s0:s0 + 4000]
            lvl[s0 + pts - 1: s0 + pts - 1 + len(blk)] = np.partition(blk, k, axis=1)[:, k]
    r = np.where(lvl != 0, res * 100.0 / np.where(lvl == 0, 1, lvl), np.nan); r[:pts] = np.nan
    return SM.xma(4, r, L2, ph2, begin=pts)


def ind_abs_nolag_lwma_digit(B, u, length=5):
    """21420 AbsolutelyNoLagLwma_Digit：环形缓冲 LWMA(LWMA(收盘, L), L)，再按 _Point×10^Digit 取整（这里 u = 10^(Digit−1)×P），
    颜色 2 升 / 0 降 / 不变沿用（从第 2L+1 根起，之前颜色按 1）。"""
    x = _ring_lwma2(B["c"].astype(float), int(length))
    return _round_color(x, np.asarray(u, float), 2 * length + 1, 2.0, 0.0, 1.0)


def ind_ema_prediction(B):
    """13589 EMA_Prediction：快 EMA(1)=收盘，慢 EMA(2)；买箭头 = 快线上穿慢线且本根阳线，卖箭头 = 下穿且阴线。"""
    o, c = B["o"], B["c"]; f = ema(c, 1); s = ema(c, 2)
    with np.errstate(invalid="ignore"):
        buy = (shf(f) < shf(s)) & (f > s) & (o < c)
        sell = (shf(f) > shf(s)) & (f < s) & (o > c)
    return buy, sell


def ind_average_change_candle(B, L1=12, L2=5, ph2=100, pw=5.0):
    """20751 AverageChangeCandle：xma = LWMA12(中价)；O、C 各算 (价/xma)^5，再 JJMA(5, 相位 100)。
    第二级 begin = GetStartBars(LWMA,12)−1 = 11（序列模式 begin=rates_total−min_rates_ 换算），第 11 根时 LWMA 还是 EMPTY_VALUE，
    (价/DBL_MAX)^5 = 0，照此喂 0。颜色：平滑开 < 平滑收 2，> 0，= 1。"""
    o, h, l, c = (B[k].astype(float) for k in "ohlc")
    xm = SM.xma(3, SM.price_series(5, o, h, l, c), L1, 15, begin=0)
    fb = SM.get_start_bars(3, L1, 15) - 1
    def sm2(x):
        with np.errstate(invalid="ignore", over="ignore"):
            r = np.where(np.isfinite(xm), (x / xm) ** pw, 0.0)
        r[:fb] = np.nan
        return SM.xma(4, r, L2, ph2, begin=fb)
    xo, xc = sm2(o), sm2(c)
    col = np.where(xo < xc, 2.0, np.where(xo > xc, 0.0, 1.0)); col[~(np.isfinite(xo) & np.isfinite(xc))] = np.nan
    return col


@njit(cache=False)
def _braintrend2(o, h, l, c, P):
    n = len(c); col = np.full(n, np.nan); vals = np.zeros(P); glava = 0; river = False; em = 0.0
    dartp = 7.0; cecf = 0.7
    for i in range(P + 1, n):
        s1 = c[i - 1]; tr = h[i] - l[i]
        if abs(h[i] - s1) > tr: tr = abs(h[i] - s1)
        if abs(l[i] - s1) > tr: tr = abs(l[i] - s1)
        vals[glava] = tr; a = 0.0; w = float(P); cur = glava
        for J in range(P):
            a += vals[cur] * w; w -= 1.0; cur -= 1
            if cur == -1: cur = P - 1
        a = 2.0 * a / (dartp * (dartp + 1.0))
        glava += 1
        if glava == P: glava = 0
        wid = cecf * a
        if river and l[i] < em - wid:
            river = False; em = h[i]
        if (not river) and h[i] > em + wid:
            river = True; em = l[i]
        if river and l[i] > em: em = l[i]
        if (not river) and h[i] < em: em = h[i]
        if river: col[i] = 0.0 if o[i] <= c[i] else 1.0
        else: col[i] = 4.0 if o[i] >= c[i] else 3.0
    return col


def braintrend2(B, atr_period=7):
    """BrainTrend2_V2（与 22392 同文，照第 38 批翻译）：颜色 river 为真 0（阳）/1（阴），否则 4（阴）/3（阳）。"""
    return _braintrend2(B["o"], B["h"], B["l"], B["c"], atr_period)


def stoch_raw(B, n):
    """MT5 iStochastic(n, ·, slowing 1, STO_LOWHIGH) 主线：100×(C−LL_n)/(HH_n−LL_n)，区间为 0 时 100。"""
    hh = rmax(B["h"], n); ll = rmin(B["l"], n); den = hh - ll
    return np.where(den != 0, 100.0 * (B["c"] - ll) / np.where(den == 0, 1, den), 100.0)


@njit(cache=False)
def _jbt1stop(r7, r10, sto, JH, JL, JC, start):
    n = len(JC); buy = np.zeros(n); sell = np.zeros(n); p = 0; r = 0.0
    for i in range(start, n):
        rng = r7[i] / 2.3; rng1 = r10[i] * 1.5
        v1 = 0.0; v2 = 0.0
        v3 = abs(JC[i] - JC[i - 2])
        if v3 > rng:
            if sto[i] < 47 and p != 1:
                v1 = JH[i] + rng1 / 4; p = 1; r = v1; sell[i] = v1
            if sto[i] > 53 and p != 2:
                v2 = JL[i] - rng1 / 4; p = 2; r = v2; buy[i] = v2
        v4 = JH[i] + rng1; v5 = JL[i] - rng1
        if v1 == 0 and v2 == 0:
            if p == 1:
                if v4 < r: r = v4
                sell[i] = r
            if p == 2:
                if v5 > r: r = v5
                buy[i] = r
    return buy, sell


def ind_jbraintrend1stop(B, atrp=7, stop=9, dper=3, jlen=7, jph=100):
    """16894 JBrainTrend1Stop：range = ATR7/2.3，range1 = ATR10×1.5，val3 = |JMA(收)[t] − JMA(收)[t−2]|，JMA = JMA.mq5(7, 相位 100)
    （与 SmoothAlgorithms 的 JJMA 逐行相同，用 SM.jjma）；Stoch(9, slowing 1) 主线 <47 → 空头止损线，>53 → 多头止损线；
    其它根止损线只朝有利方向移动（JH+range1 / JL−range1）。返回 (多头线非 0, 空头线非 0)。"""
    o, h, l, c = (B[k].astype(float) for k in "ohlc")
    JH = SM.jjma(h, jlen, jph, begin=0); JL = SM.jjma(l, jlen, jph, begin=0); JC = SM.jjma(c, jlen, jph, begin=0)
    start = max(atrp, stop, atrp + dper, 30) + 2 - 1
    buy, sell = _jbt1stop(nz(atr(B, atrp)), nz(atr(B, atrp + dper)), nz(stoch_raw(B, stop)), nz(JH), nz(JL), nz(JC), start)
    return buy != 0, sell != 0


def ind_xrsx(B, dlen=15, dph=100):
    """14546 XRSX：up = JJMA15(ΔC)、dn = JJMA15(|ΔC|)（begin=1）；XRSX = 100×clip(up/dn, ±1)。
    JJMA 还没输出（EMPTY_VALUE/EMPTY_VALUE = 1）的前 30 根照源码等于 100。"""
    c = B["c"].astype(float); d = np.r_[np.nan, np.diff(c)]
    up = SM.xma(4, d, dlen, dph, begin=1); dn = SM.xma(4, np.abs(d), dlen, dph, begin=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        x = np.clip(up / dn, -1, 1) * 100
    x = np.where(np.isnan(up) & np.isnan(dn), 100.0, x); x[0] = np.nan
    return x


@njit(cache=False)
def _metro(xr, F, S):
    n = len(xr); L2 = np.full(n, np.nan); L3 = np.full(n, np.nan)
    fmin1 = 999999.0; fmax1 = -999999.0; smin1 = 999999.0; smax1 = -999999.0; ft = 0; st = 0
    for i in range(1, n):
        if not np.isfinite(xr[i]): continue
        X = (xr[i] + 100) / 2.0
        fmax0 = X + 2 * F; fmin0 = X - 2 * F
        if X > fmax1: ft = 1
        if X < fmin1: ft = -1
        if ft > 0 and fmin0 < fmin1: fmin0 = fmin1
        if ft < 0 and fmax0 > fmax1: fmax0 = fmax1
        smax0 = X + 2 * S; smin0 = X - 2 * S
        if X > smax1: st = 1
        if X < smin1: st = -1
        if st > 0 and smin0 < smin1: smin0 = smin1
        if st < 0 and smax0 > smax1: smax0 = smax1
        if ft > 0: L2[i] = fmin0 + F
        elif ft < 0: L2[i] = fmax0 - F
        else: L2[i] = L2[i - 1]
        if st > 0: L3[i] = smin0 + S
        elif st < 0: L3[i] = smax0 - S
        else: L3[i] = L3[i - 1]
        fmin1 = fmin0; fmax1 = fmax0; smin1 = smin0; smax1 = smax0
    return L2, L3


def ind_colormetro_xrsx(B, dlen=15, dph=100, fast=5, slow=15):
    """14546 ColorMETRO_XRSX：X = (XRSX+100)/2，快步长 5、慢步长 15 的阶梯线（StepMA 式）；返回 (MPlus=快线, MMinus=慢线)。"""
    return _metro(ind_xrsx(B, dlen, dph), float(fast), float(slow))


def ind_momentum_candle_sign(B, n=12):
    """14250 MomentumCandleSign：Momentum(开, 12) 与 Momentum(收, 12) 交叉：开 ≥ 收 → 开 < 收 买箭头；反之卖箭头。"""
    mo = mom_mt5(B["o"], n); mc = mom_mt5(B["c"], n)
    with np.errstate(invalid="ignore"):
        buy = (shf(mo) >= shf(mc)) & (mo < mc); sell = (shf(mo) <= shf(mc)) & (mo > mc)
    return buy, sell


@njit(cache=False)
def silvertrend_core(o, h, l, c, SSP=9, RISK=3):
    """SilverTrend（与 20943 同文，照第 35 批）：SsMax = max(低[i], 高[i−SSP+1..i])，SsMin = min(收[i], 低[i−SSP+1..i])，
    K = 33−RISK；收 < SsMin+(SsMax−SsMin)K/100 → 下；收 > SsMax−(SsMax−SsMin)K/100 → 上；否则沿用。"""
    n = len(c); tr = np.zeros(n); K = 33 - RISK; t = 0
    for i in range(SSP, n):
        smx = l[i]; smn = c[i]
        for k in range(i - SSP + 1, i + 1):
            if smx < h[k]: smx = h[k]
            if smn >= l[k]: smn = l[k]
        lo = smn + (smx - smn) * K / 100.0; hi = smx - (smx - smn) * K / 100.0
        if c[i] < lo: t = -1
        if c[i] > hi: t = 1
        tr[i] = t
    return tr


def silvertrend_colors(B, SSP=9, RISK=3):
    """SilverTrend.mq5 彩色 K 线：上升趋势 阳/平 0、阴 1；下降趋势 阴/平 4、阳 3；无趋势 2。"""
    o, c = B["o"], B["c"]; t = silvertrend_core(B["o"], B["h"], B["l"], B["c"], SSP, RISK)
    col = np.full(len(c), 2.0)
    col = np.where(t > 0, np.where(o <= c, 0.0, 1.0), col)
    col = np.where(t < 0, np.where(o >= c, 4.0, 3.0), col)
    col[:SSP] = np.nan
    return col


def ind_color_jfatl_digit(B, u, jlen=5, jph=-100):
    """21214 ColorJFatl_Digit：FATL（39 抽头 FIR，系数与 smooth.FATL_TABLE 相同）从第 38 根起，JJMA(5, 相位 −100, begin=38)，
    按 _Point×100 取整（u = 10×P），颜色 2 升 / 0 降 / 不变沿用（从第 39 根起）。"""
    c = B["c"].astype(float); T = np.asarray(SM.FATL_TABLE, float); n = len(c)
    f = np.convolve(c, T)[:n]; f[:len(T) - 1] = np.nan
    jf = SM.jjma(f, jlen, jph, begin=len(T) - 1)
    return _round_color(jf, np.asarray(u, float), len(T), 2.0, 0.0, 1.0)


def ind_pcc_system(B, percent=1.0, shift=1):
    """18422 PercentageCrossoverChannel_System：中线 M 只在收盘偏离超过 1% 时跟随（C×0.99 > M → M=C×0.99；C×1.01 < M → M=C×1.01），
    上轨 M×1.01、下轨 M×0.99；颜色：C > 上一根上轨 → 阳/平 4、阴 3；C < 上一根下轨 → 阴 0、阳/平 1；否则 2。"""
    o, c = B["o"].astype(float), B["c"].astype(float); n = len(c); v = percent / 100.0
    M = np.full(n, np.nan); mp = c[0]
    for i in range(1, n):
        if c[i] * (1 - v) > mp: m = c[i] * (1 - v)
        elif c[i] * (1 + v) < mp: m = c[i] * (1 + v)
        else: m = mp
        M[i] = m; mp = m
    up = M + M / 100 * percent; dn = M - M / 100 * percent
    pu = shf(up, shift); pd_ = shf(dn, shift)
    with np.errstate(invalid="ignore"):
        col = np.full(n, 2.0)
        col = np.where(c > pu, np.where(o <= c, 4.0, 3.0), col)
        col = np.where(c < pd_, np.where(o > c, 0.0, 1.0), col)
    col[:1 + shift] = np.nan
    return col


def ind_atr_normalize_hist(B, L1=14, L2=14, hi=60, mid=50, lo=40):
    """20830 ATR_Normalize_Histogram：100×SMA14(C−L)/SMA14(TR)（都从第 1 根起，begin=1）；颜色 >60 → 0，>50 → 1，<40 → 4，<50 → 3，=50 → 2。
    SMA 还没输出时源码是 100×DBL_MAX/DBL_MAX = 100（颜色 0），在预热期内。"""
    h, l, c = (B[k].astype(float) for k in "hlc"); pc = shf(c)
    diff = c - l; diff[0] = np.nan
    rng = np.maximum(h, pc) - np.minimum(l, pc)
    xd = SM.xma(0, diff, L1, 15, begin=1); xr = SM.xma(0, rng, L2, 15, begin=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        up = 100 * xd / np.maximum(xr, 1e-12)
    up = np.where(np.isnan(xd) & np.isnan(xr), 100.0, up)
    col = np.full(len(c), 2.0)
    col = np.where(up > hi, 0.0, np.where(up > mid, 1.0, col))
    col = np.where(up < lo, 4.0, np.where(up < mid, 3.0, col))
    col[0] = np.nan
    return col


def ind_ultra_abs_nolag_lwma(B, flen=7, start=3, step=5, steps=10, wph=100, slen=3, sph=100, up_=80, dn_=20):
    """21048 UltraAbsolutelyNoLagLwma：环形缓冲 LWMA(LWMA(收, 7), 7)，再用 11 条 JJMA(周期 3,8,…,53，相位 100, begin=0) 平滑；
    从第 31 根起（源码 min_rates_lwma2 没赋值=0，min_rates_xma=31）数这 11 条线里比上一根高的条数 upsch、其余 dnsch，
    各做 JJMA(3, 相位 100, begin=31) 得 Bulls/Bears。颜色：Bulls>Bears：Bulls>8 或 Bears<2 → 7（Bulls 不降）/8，否则 5/6；
    Bulls<Bears：Bulls<2 或 Bears>8 → 1（Bears 不降）/2，否则 3/4；相等 0。"""
    l2 = _ring_lwma2(B["c"].astype(float), int(flen)); n = len(l2)
    mx = 31
    ups = np.zeros(n)
    for k in range(steps + 1):
        v = SM.xma(4, l2, start + k * step, wph, begin=0)
        with np.errstate(invalid="ignore"):
            ups += (v > shf(v))
    ups[:mx] = np.nan; dns = (steps + 1) - ups
    bu = SM.xma(4, ups, slen, sph, begin=mx); be = SM.xma(4, dns, slen, sph, begin=mx)
    du = steps * up_ / 100.0; dd = steps * dn_ / 100.0
    pbu = shf(bu); pbe = shf(be)
    with np.errstate(invalid="ignore"):
        col = np.zeros(n)
        bull = bu > be; bear = bu < be
        col = np.where(bull, np.where((bu > du) | (be < dd), np.where(pbu <= bu, 7.0, 8.0), np.where(pbu <= bu, 5.0, 6.0)), col)
        col = np.where(bear, np.where((bu < dd) | (be > du), np.where(pbe <= be, 1.0, 2.0), np.where(pbe <= be, 3.0, 4.0)), col)
    col[~(np.isfinite(bu) & np.isfinite(be) & np.isfinite(pbu))] = np.nan
    return col


def x2macandle(B, m1=0, l1=12, p1=15, m2=4, l2=5, p2=15):
    """X2MACandle（与 22392 同文，照第 38 批）：开/收各做 XMA(SMA12) → XMA(JJMA5, phase 15, begin=12)。
    Gap=10 在源码里直接和 |open−close| 的价格差比较（没乘 _Point），外汇上恒成立 ⇒ 烛体开盘 = 上一根的平滑收盘，
    颜色 = 平滑收盘相对上一根：2 升 / 0 降 / 1 平。"""
    sb = SM.get_start_bars(m1, l1, p1)
    C = SM.xma(m2, SM.xma(m1, B["c"], l1, p1, begin=0), l2, p2, begin=sb)
    return color_slope(C, sb + SM.get_start_bars(m2, l2, p2) + 1)


def ind_zerolag_trix_osma(B, s1=15, s2=7, F=(0.05, 0.10, 0.16, 0.26, 0.43), N=(8, 21, 34, 55, 89)):
    """13221 ColorZerolagTriXOSMA：Fast = Σ Factor_k × TRIX(N_k)（源码 Osc3 误用 Factor2=0.10，照字面）；
    Slow = Fast/15 + Slow[−1]×14/15，OSMA = (Fast − Slow)/7 + OSMA[−1]×6/7；在第 3×89+2 = 269 根初始化（Slow=Fast/15，OSMA=(Fast−Slow)/7）。"""
    c = B["c"].astype(float); n = len(c)
    T = [trix_mt5(c, k) for k in N]
    fast = F[0] * T[0] + F[1] * T[1] + F[1] * T[2] + F[3] * T[3] + F[4] * T[4]
    i0 = 3 * max(N) + 2; out = np.full(n, np.nan)
    if n <= i0 + 1: return out
    k1 = (s1 - 1.0) / s1; k2 = (s2 - 1.0) / s2
    sl = fast[i0] / s1; os_ = (fast[i0] - sl) / s2
    for i in range(i0 + 1, n):
        sl = fast[i] / s1 + sl * k1
        os_ = (fast[i] - sl) / s2 + os_ * k2
        out[i] = os_
    return out


@njit(cache=False)
def _pchstop(h, l, c, P, risk):
    n = len(c); bmax = np.zeros(n); bmin = np.zeros(n)
    us = np.zeros(n); ub = np.zeros(n); ds = np.zeros(n); db = np.zeros(n)
    st = P                                           # 源码 limit = rates_total − (P+1) ⇒ 正序从第 P 根起
    for i in range(st, n):
        HH = h[i]; LL = l[i]
        for k in range(i - P + 1, i + 1):
            if h[k] > HH: HH = h[k]
            if l[k] < LL: LL = l[k]
        d = (HH - LL) * risk; bmax[i] = HH - d; bmin[i] = LL + d
    bmax[st - 1] = 0.0; bmin[st - 1] = 0.0; trend = 0
    for i in range(st, n):
        if c[i] > bmax[i - 1]: trend = 1
        if c[i] < bmin[i - 1]: trend = -1
        if trend > 0 and bmin[i] < bmin[i - 1]: bmin[i] = bmin[i - 1]
        if trend < 0 and bmax[i] > bmax[i - 1]: bmax[i] = bmax[i - 1]
        if trend > 0:
            if db[i - 1] > 0: us[i] = bmin[i]
            else: ub[i] = bmin[i]
        if trend < 0:
            if ub[i - 1] > 0: ds[i] = bmax[i]
            else: db[i] = bmax[i]
    return us, ub, ds, db


def ind_pricechannel_stop(B, period=5, risk=0.10):
    """15222 PriceChannel_Stop：5 根高低通道内缩 10%（bsmax = HH − 0.1×区间、bsmin = LL + 0.1×区间）；
    收 > 上一根 bsmax → 上升趋势，收 < 上一根 bsmin → 下降；上升时 bsmin 只升不降，下降时 bsmax 只降不升。
    上一根是"下降趋势线（非信号）"时本根上升 → 上升信号点，否则上升线；下降对称。返回 (升信号, 升线, 降信号, 降线) 布尔。"""
    us, ub, ds, db = _pchstop(B["h"].astype(float), B["l"].astype(float), B["c"].astype(float), int(period), float(risk))
    return us != 0, ub != 0, ds != 0, db != 0


def ind_lsma_angle(B, P, L=25, thr=15, s0=4, s1=0):
    """14046 LSMA_Angle：LSMA(25)[t] = 6/(L(L+1)) Σ_{i=1..L} (i − (L+1)/3)·C[t−L+i]（线性回归终点）；
    角度 = mFactor×(LSMA[t] − LSMA[t−4])/2，mFactor = 1/(_Point×4)。外汇 5 位报价 1/_Point = 10/(4 位点)，这里换成 10/P[t]。
    颜色：角度 > 15：比上一根大 4、小 3、相等 2；< −15：小 0、大 1；其余 2。"""
    c = B["c"].astype(float); n = len(c)
    k = np.arange(L); w = (L - k) - (L + 1) / 3.0
    ls = np.convolve(c, w)[:n] * 6.0 / (L * (L + 1)); ls[:L - 1] = np.nan
    ang = (10.0 / np.asarray(P, float)) / (s0 - s1) * (shf(ls, s1) - shf(ls, s0)) / 2.0
    pa = shf(ang)
    with np.errstate(invalid="ignore"):
        col = np.full(n, 2.0)
        col = np.where(ang > thr, np.where(ang > pa, 4.0, np.where(ang < pa, 3.0, 2.0)), col)
        col = np.where(ang < -thr, np.where(ang < pa, 0.0, np.where(ang > pa, 1.0, 2.0)), col)
    col[~(np.isfinite(ang) & np.isfinite(pa))] = np.nan
    return col


def ind_cog_osma(B, per=10, sp1=3, sp2=3):
    """13215 CenterOfGravityOSMA：res1 = SMA10(C)×LWMA10(C)（源码再 ÷_Point，只是常数缩放，不影响斜率判断，省略）；
    res2 = SMA3(res1, begin=11)，res3 = res1 − res2，输出 = SMA3(res3, begin=14)。"""
    c = B["c"].astype(float)
    r1 = SM.sma(c, per, begin=0) * SM.lwma(c, per, begin=0)
    b1 = per + 1; b2 = b1 + sp1
    r2 = SM.sma(r1, sp1, begin=b1)
    return SM.sma(r1 - r2, sp2, begin=b2)


def ind_binarywave_stdev(B, blen=5, bph=100, k1=1.5, k2=2.5, sp=9):
    """15327 BinaryWave_StDev：7 个 ±1 票之和：C 对 EMA13、MACD(12,26) 主线比上一根、OsMA(12,26,9) 正负、CCI14(中价) 正负、
    Momentum14 对 100、RSI14 对 50、+DI14 对 −DI14（MT5 口径）；JJMA(5, 相位 100, begin=27) 平滑成 wave。
    dW = wave − wave[−1]，σ = 最近 9 个 dW 的总体标准差；dW > 1.5σ 多头点（缓冲 3/5），dW < −1.5σ 空头点（缓冲 2/4）。"""
    o, h, l, c = (B[k].astype(float) for k in "ohlc")
    ma = ema(c, 13); m12 = ema(c, 12) - ema(c, 26); osma = m12 - sma(m12, 9)
    cc = cci_x((h + l) / 2.0, 14); mo = mom_mt5(c, 14); rs = rsi_mt5(c, 14); _, pdi, ndi = adx_mt5(B, 14)
    with np.errstate(invalid="ignore"):
        tmp = (np.sign(nz(c - ma)) + np.sign(nz(m12 - shf(m12))) + np.sign(nz(osma)) + np.sign(nz(cc)) +
               np.sign(nz(mo - 100)) + np.sign(nz(rs - 50)) + np.sign(nz(pdi - ndi)))
    mrt1 = max(13, 26, 14, 26, 14) + 1
    wave = SM.xma(4, tmp, blen, bph, begin=mrt1)
    dW = wave - shf(wave)
    sd = pd.Series(dW).rolling(sp).std(ddof=0).to_numpy()
    with np.errstate(invalid="ignore"):
        bull = dW > k1 * sd; bear = dW < -k1 * sd
    st = mrt1 + 30 + sp - 2
    bull[:st] = False; bear[:st] = False
    return wave, bull, bear


@njit(cache=False)
def _ma_round(ma, R):
    n = len(ma); ind = np.zeros(n); M1 = ma[1] if n > 1 else 0.0; A1 = 0.0
    for b in range(1, n):
        M0 = ma[b]; r1 = ind[b - 1]; RR = R[b]
        if (M0 > M1 + RR or M0 < M1 - RR or M0 > r1 + RR or M0 < r1 - RR
                or (M0 > r1 and A1 == 1.0) or (M0 < r1 and A1 == -1.0)):
            ind[b] = M0
        else:
            ind[b] = r1
        r0 = ind[b]
        if r0 < r1: A0 = -1.0
        elif r0 > r1: A0 = 1.0
        else: A0 = A1
        A1 = A0; M1 = M0
    return ind


def ind_ma_rounding(x, P, xlen=12, maround=50):
    """14095 MA_Rounding：SMA12(价, begin=1)；新值相对上一根 MA 或上一输出偏离超过 MaRo，或顺着上一次方向继续走，才更新，否则保持。
    MaRo = 50×_Point（5 位报价 = 5 个 4 位点）→ 5×P。SMA 还没输出（EMPTY_VALUE）时按极大值参与比较（照源码）。"""
    m = SM.xma(0, np.asarray(x, float), xlen, 15, begin=1)
    m = np.where(np.isfinite(m), m, 1e300)
    out = _ma_round(m, (maround / 10.0) * np.asarray(P, float))
    out[out >= 1e299] = np.nan; out[:xlen + 1] = np.nan
    return out


def ind_ma_rounding_candle(B, P):
    """14095 MA_Rounding_Candle：开、收各做 MA_Rounding；取整后开 < 收 颜色 2，> 0，= 1。"""
    ro = ind_ma_rounding(B["o"], P); rc = ind_ma_rounding(B["c"], P)
    col = np.where(ro < rc, 2.0, np.where(ro > rc, 0.0, 1.0)); col[~(np.isfinite(ro) & np.isfinite(rc))] = np.nan
    return col


def ind_tsicloud(B, L1=12, L2=12):
    """15657 TSICloud：短格式 OnCalculate，iCustom 默认价格 = 收盘。mtm1 = SMA12(ΔC)、abs1 = SMA12(|ΔC|)（begin=1），
    第二级 SMA12（begin=13）；TSI = 100×mtm2/abs2（第 25 根之后）；Trigger = TSI[t−1]（第 26 根之后）。"""
    c = B["c"].astype(float); d = np.r_[np.nan, np.diff(c)]
    m1 = SM.xma(0, d, L1, 15, begin=1); a1 = SM.xma(0, np.abs(d), L1, 15, begin=1)
    b2 = SM.get_start_bars(0, L1, 15) + 1
    m2 = SM.xma(0, m1, L2, 15, begin=b2); a2 = SM.xma(0, a1, L2, 15, begin=b2)
    with np.errstate(invalid="ignore", divide="ignore"):
        tsi = 100.0 * m2 / a2
    tsi[:b2 + SM.get_start_bars(0, L1, 15) + 1] = np.nan
    trig = shf(tsi); trig[:b2 + SM.get_start_bars(0, L2, 15) + 2] = np.nan
    return tsi, trig


def ind_bear_bulls_power(B, L1=12, L2=5, ph2=15):
    """16428 Bear_Bulls_Power：(H + L − 2×SMA12(C))/2 再 JJMA(5, 相位 15, begin=12)；颜色 0 升 / 2 降 / 1 平。"""
    h, l, c = (B[k].astype(float) for k in "hlc")
    x = SM.xma(0, c, L1, 15, begin=0)
    v = SM.xma(4, (h + l - 2 * x) / 2.0, L2, ph2, begin=SM.get_start_bars(0, L1, 15))
    p = shf(v)
    col = np.where(p < v, 0.0, np.where(p > v, 2.0, 1.0)); col[~(np.isfinite(v) & np.isfinite(p))] = np.nan
    return col


def ind_macdcandle(B, f=12, s=26, g=9):
    """14383 MACDCandle（mode = 信号线）：开盘价、收盘价各算 MT5 MACD(12,26,9) 的信号线（SMA9）；开 < 收 颜色 2，> 0，= 1。"""
    def sig(x):
        m = ema(x, f) - ema(x, s); return sma(m, g)
    so_, sc_ = sig(B["o"].astype(float)), sig(B["c"].astype(float))
    col = np.where(so_ < sc_, 2.0, np.where(so_ > sc_, 0.0, 1.0)); col[~(np.isfinite(so_) & np.isfinite(sc_))] = np.nan
    return col


def ind_nonlagdot(B, length=10):
    """15221 NonLagDot：SMA10(C) 再过 NonLagMA 权重（Len = 4×10+9 = 49 抽头，t 先以 1/8 步进到 1，再以 7/39 步进；
    g = 1（t ≤ 0.5）或 1/(3πt+1)，α = g·cos(πt)），线 = Σα·MA / Σα；Filter=0：比上一根高 → 趋势 +1（颜色 2），低 → −1（颜色 1）。"""
    c = B["c"].astype(float); n = len(c); ma = sma(c, length)
    PI = 3.1415926535; Cycle = 4.0; Phase = length - 1; Len = length * Cycle + Phase
    dT1 = (2 * Cycle - 1) / (Cycle * length - 1); dT2 = 1.0 / (Phase - 1)
    t = 0.0; al = []
    for iii in range(int(Len)):
        g = 1.0 / (3 * PI * t + 1)
        if t <= 0.5: g = 1.0
        al.append(g * np.cos(PI * t))
        if t < 1: t += dT2
        elif t < Len - 1: t += dT1
    al = np.array(al)
    nl = np.convolve(np.nan_to_num(ma), al)[:n] / al.sum()
    st = int(length + Len + 1); nl[:st] = np.nan
    col = np.full(n, np.nan); tr = 0
    for i in range(st, n):
        prev = nl[i - 1] if np.isfinite(nl[i - 1]) else 0.0
        if nl[i] - prev > 0: tr = 1
        if prev - nl[i] > 0: tr = -1
        col[i] = 2.0 if tr > 0 else (1.0 if tr < 0 else 0.0)
    return col


def ind_caudate_xperiod_candle(B, period=5, meth=4, length=3, phase=100):
    """21118 CaudateXPeriodCandle：O/H/L/C 各 JJMA(3, 相位 100) 平滑；蜡烛开 = 4 根前的平滑开，收 = 本根平滑收，
    高/低 = 最近 5 根平滑高的最高/平滑低的最低（再含开收）。颜色：开 ≤ 收 2，否则 4；实体都在中点下方（上影线）→ 开 ≥ 收 6、否则 5；
    实体都在中点上方（下影线）→ 开 ≤ 收 0、否则 1。"""
    o, h, l, c = (B[k].astype(float) for k in "ohlc")
    xo = SM.xma(meth, o, length, phase, begin=0); xh = SM.xma(meth, h, length, phase, begin=0)
    xl = SM.xma(meth, l, length, phase, begin=0); xc = SM.xma(meth, c, length, phase, begin=0)
    O = shf(xo, period - 1); C = xc
    Hh = np.fmax(np.fmax(rmax(xh, period), O), C); Ll = np.fmin(np.fmin(rmin(xl, period), O), C)
    half = (Hh + Ll) / 2.0
    with np.errstate(invalid="ignore"):
        col = np.where(O <= C, 2.0, 4.0)
        upper = (O < half) & (C < half); lower = (O > half) & (C > half)
        col = np.where(upper, np.where(O >= C, 6.0, 5.0), col)
        col = np.where(lower, np.where(O <= C, 0.0, 1.0), col)
    col[~(np.isfinite(O) & np.isfinite(C) & np.isfinite(Hh) & np.isfinite(Ll))] = np.nan
    return col


# =====================================================================================
# EA
# =====================================================================================
def X12586(D, c):   # Exp_TrendlessAG_Hist（H12）
    tf = "H12"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    v = ind_trendless_ag(B)
    return slope_net(D, B, v, P, c, "mt5_12586_TrendlessAG_Hist", tf, warm=636)


def X21420(D, c):   # Exp_AbsolutelyNoLagLwma_Digit_NN3_MMRec：A H12 / B H4 / C H2 三套，每套多空各一个 magic
    ea = "mt5_21420_AbsNoLagLwmaDigit_NN3"; out = []
    for tf, dig, slp, tpp in (("H12", 2, 300, 1000), ("H4", 2, 200, 600), ("H2", 1, 100, 300)):
        B = tf_bars(D, tf); P = tf_points(D, B, tf)
        col = ind_abs_nolag_lwma_digit(B, (10 ** (dig - 1)) * P, 5); p = shf(col)
        with np.errstate(invalid="ignore"):
            out += exp_duplex(D, B, (col == 2) & (p < 2), col == 0, (col == 0) & (p > 0), col == 2, P, c, ea, tf,
                              warm=15, slp=slp, tpp=tpp)
    return sorted(out, key=lambda r: (r["s"], r["d"]))


def X13589(D, c):   # Exp_EMA_Prediction（H6）
    tf = "H6"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    up, dn = ind_ema_prediction(B); bc, sc = arrow_close(up, dn)
    return exp_net(D, B, up, bc, dn, sc, P, c, "mt5_13589_EMA_Prediction", tf, warm=17)


def X20751(D, c):   # Exp_AverageChangeCandle（H4）
    tf = "H4"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    col = ind_average_change_candle(B); p = shf(col)
    with np.errstate(invalid="ignore"):
        return exp_net(D, B, (col == 2) & (p != 2), col == 0, (col == 0) & (p != 0), col == 2, P, c,
                       "mt5_20751_AverageChangeCandle", tf, warm=44)


def X20866(D, c):   # Exp_BrainTrend2_V2_Duplex（H4，L/S 两个 magic）
    tf = "H4"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    a = braintrend2(B, 7); p = shf(a)
    with np.errstate(invalid="ignore"):
        return exp_duplex(D, B, (a < 2) & (p > 1), a > 2, (a > 2) & (p > 0), a < 2, P, c,
                          "mt5_20866_BrainTrend2_V2_Duplex", tf, warm=13)


def X16894(D, c):   # Exp_JBrainTrend1Stop_ReOpen（H4，加仓省略）
    tf = "H4"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    up, dn = ind_jbraintrend1stop(B)
    return exp_net(D, B, up & prev_b(dn), dn, dn & prev_b(up), up, P, c, "mt5_16894_JBrainTrend1Stop_ReOpen", tf, warm=36)


def prev_b(x):
    x = np.asarray(x, bool); return np.r_[False, x[:-1]]


def X14546(D, c):   # Exp_ColorMETRO_XRSX（H8）
    tf = "H8"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    a, b = ind_colormetro_xrsx(B)
    return cross_net(D, B, a, b, P, c, "mt5_14546_ColorMETRO_XRSX", tf, warm=36)


def X14250(D, c):   # Exp_MomentumCandleSign（H12）
    tf = "H12"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    up, dn = ind_momentum_candle_sign(B, 12); bc, sc = arrow_close(up, dn)
    return exp_net(D, B, up, bc, dn, sc, P, c, "mt5_14250_MomentumCandleSign", tf, warm=21)


def X21214(D, c):   # Exp_SilverTrend_ColorJFatl_Digit（A SilverTrend H4 + B ColorJFatl_Digit H4，每套多空各一个 magic）
    tf = "H4"; B = tf_bars(D, tf); P = tf_points(D, B, tf); ea = "mt5_21214_SilverTrend_ColorJFatl_Digit"
    a = silvertrend_colors(B, 9, 3); ap = shf(a)
    j = ind_color_jfatl_digit(B, 10 * P); jp = shf(j)
    with np.errstate(invalid="ignore"):
        out = exp_duplex(D, B, (a < 2) & (ap > 1), a > 2, (a > 2) & (ap < 3), a < 2, P, c, ea, tf, warm=15)
        out += exp_duplex(D, B, (j == 2) & (jp < 2), j == 0, (j == 0) & (jp > 0), j == 2, P, c, ea, tf, warm=74)
    return sorted(out, key=lambda r: (r["s"], r["d"]))


def X18422(D, c):   # Exp_PercentageCrossoverChannel_System（H4）
    tf = "H4"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    col = ind_pcc_system(B, 1.0, 1); p = shf(col)
    with np.errstate(invalid="ignore"):
        return exp_net(D, B, (col > 2) & (p < 3), col < 2, (col < 2) & (p > 1), col > 2, P, c,
                       "mt5_18422_PercentageCrossoverChannel_System", tf, warm=5)


def X20830(D, c):   # Exp_ATR_Normalize_Histogram（H4）
    tf = "H4"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    col = ind_atr_normalize_hist(B); p = shf(col)
    with np.errstate(invalid="ignore"):
        return exp_net(D, B, (col == 0) & (p != 0), col == 4, (col == 4) & (p != 4), col == 0, P, c,
                       "mt5_20830_ATR_Normalize_Histogram", tf, warm=20)


def X21048(D, c):   # Exp_UltraAbsolutelyNoLagLwma（H4）
    tf = "H4"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    v = ind_ultra_abs_nolag_lwma(B); p = shf(v)
    with np.errstate(invalid="ignore"):
        bear = (v < 5) & (v != 0)
        return exp_net(D, B, (v > 4) & (p < 5) & (p != 0), bear, bear & (p > 4), v > 4, P, c,
                       "mt5_21048_UltraAbsolutelyNoLagLwma", tf, warm=79)


def X22311(D, c):   # Exp_X2MACandle_MMRec（H6，Buy/Sell 两个 magic）
    tf = "H6"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    col = x2macandle(B); p = shf(col)
    with np.errstate(invalid="ignore"):
        return exp_duplex(D, B, (col == 2) & (p != 2), col == 0, (col == 0) & (p != 0), col == 2, P, c,
                          "mt5_22311_X2MACandle_MMRec", tf, warm=46)


def X13221(D, c):   # Exp_ColorZerolagTriXOSMA（H4）
    tf = "H4"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    return slope_net(D, B, ind_zerolag_trix_osma(B), P, c, "mt5_13221_ColorZerolagTriXOSMA", tf, warm=275)


def X15222(D, c):   # Exp_PriceChannel_Stop（H1）
    tf = "H1"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    us, ub, ds, db = ind_pricechannel_stop(B, 5, 0.10)
    return exp_net(D, B, us, ds | db, ds, us | ub, P, c, "mt5_15222_PriceChannel_Stop", tf, warm=8)


def X14046(D, c):   # Exp_LSMA_Angle（H1）
    tf = "H1"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    col = ind_lsma_angle(B, P); p = shf(col)
    with np.errstate(invalid="ignore"):
        return exp_net(D, B, (col == 4) & (p < 4), col < 2, (col == 0) & (p > 0), col > 1, P, c,
                       "mt5_14046_LSMA_Angle", tf, warm=35)


def X13215(D, c):   # Exp_CenterOfGravityOSMA（H4）
    tf = "H4"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    return slope_net(D, B, ind_cog_osma(B), P, c, "mt5_13215_CenterOfGravityOSMA", tf, warm=23)


def X15327(D, c):   # Exp_BinaryWave_StDev（H4）：开仓 POINT（标准差点），平仓 DIRECT（wave 方向）
    tf = "H4"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    w, bull, bear = ind_binarywave_stdev(B); pw = shf(w)
    with np.errstate(invalid="ignore"):
        return exp_net(D, B, bull, pw > w, bear, pw < w, P, c, "mt5_15327_BinaryWave_StDev", tf, warm=70)


def X14095(D, c):   # Exp_MA_Rounding_Candle（H4）
    tf = "H4"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    col = ind_ma_rounding_candle(B, P); p = shf(col)
    with np.errstate(invalid="ignore"):
        return exp_net(D, B, (col == 2) & (p < 2), col == 0, (col == 0) & (p > 0), col == 2, P, c,
                       "mt5_14095_MA_Rounding_Candle", tf, warm=20)


def X15657(D, c):   # Exp_TSICloud（H4）
    tf = "H4"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    tsi, trig = ind_tsicloud(B)
    return cross_net(D, B, tsi, trig, P, c, "mt5_15657_TSICloud", tf, warm=42)


def X16428(D, c):   # Exp_Bear_Bulls_Power（H4）
    tf = "H4"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    col = ind_bear_bulls_power(B); p = shf(col)
    with np.errstate(invalid="ignore"):
        return exp_net(D, B, (col == 0) & (p > 0), col == 2, (col == 2) & (p < 2), col == 0, P, c,
                       "mt5_16428_Bear_Bulls_Power", tf, warm=71)


def X14383(D, c):   # Exp_MACDCandle（H4）
    tf = "H4"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    col = ind_macdcandle(B); p = shf(col)
    with np.errstate(invalid="ignore"):
        return exp_net(D, B, (col == 2) & (p < 2), col == 0, (col == 0) & (p > 0), col == 2, P, c,
                       "mt5_14383_MACDCandle", tf, warm=39)


def X15221(D, c):   # Exp_NonLagDot（H1）
    tf = "H1"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    col = ind_nonlagdot(B, 10); p = shf(col)
    with np.errstate(invalid="ignore"):
        return exp_net(D, B, (p == 1) & (col == 2), col == 1, (p == 2) & (col == 1), col == 2, P, c,
                       "mt5_15221_NonLagDot", tf, warm=64)


def X21118(D, c):   # Exp_CaudateXPeriodCandle_Tm_Plus（H4，持仓满 480 分钟平仓）
    tf = "H4"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    col = ind_caudate_xperiod_candle(B)
    with np.errstate(invalid="ignore"):
        return exp_net(D, B, col < 2, col > 3, col > 4, col < 3, P, c,
                       "mt5_21118_CaudateXPeriodCandle_Tm_Plus", tf, warm=40, maxhold=480)


FUNCS = [X12586, X21420, X13589, X20751, X20866, X16894, X14546, X14250, X21214, X18422, X20830, X21048,
         X22311, X13221, X15222, X14046, X13215, X15327, X14095, X15657, X16428, X14383, X15221, X21118]
