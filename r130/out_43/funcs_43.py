# -*- coding: utf-8 -*-
"""第 43 批：list_43.json 里能翻成规则的 EA（含它们用到的自定义指标）。规则见 rules_43.md，25 个的去留见 triage_43.json。
本批全部是 Kositsin 的 Exp_ 系列（TradeAlgorithms.mqh，净额账户；Duplex / 多空两个 magic 的按多空独立两本账）。
自定义指标每个翻成一个 ind_* 函数；Kositsin 平滑库用 smooth.py（SM.xma / SM.jjma / SM.jurx / SM.price_series），不自己重写。
通用工具（stopsP、run_book2、tf_bars、tf_points、exp_net、exp_duplex、slope_net、cross_net、arrows_net、rsi_mt5、wpr_mt5）
照抄第 39 批，保持各批一致。"""
from smooth import *          # 先导入 smooth，再导入 eng，让 eng 的 sma/ema 等同名函数生效；smooth 的平滑用 SM.xxx 调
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


def prev(x, k=1):
    """x 的前 k 根（第 j 根位置放 x[j−k]）；布尔数组前面补 False。"""
    x = np.asarray(x)
    if x.dtype == bool:
        return np.r_[np.zeros(k, bool), x[:-k]]
    return sh(x.astype(float), k)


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
    """M30/H1/H4 照统一做法；H2/H6/H8/H12（MT5 按服务器零点对齐）用 bars(D, k·H, SRV)。"""
    if tf in ("H2", "H6", "H8", "H12"):
        return bars(D, TFMS[tf], SRV)
    return bars(D, TFMS[tf])


def tf_points(D, B, tf):
    """1 点（4 位点）在周期 tf 上的价格：M30/H1/H4 = ATR14/PTS；H2/H6/H8/H12 没有 PTS，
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
    """Duplex / 按 magic 分开的两套：多单和空单各自独立（可以同时一多一空）。"""
    n = len(B["c"]); z = np.zeros(n, bool)
    eL = np.where(np.asarray(bo, bool), 1, 0); eL[:warm] = 0
    eS = np.where(np.asarray(so, bool), -1, 0); eS[:warm] = 0
    st = stopsP(P, slp, tpp, 0)
    return (run_book2(D, B, eL, np.asarray(bc, bool), z, st, 0, c, ea, tf) +
            run_book2(D, B, eS, z, np.asarray(sc, bool), st, 0, c, ea, tf))


def arrow_close(up, dn):
    """Exp_ 箭头类 EA 的平仓标志：本根有买箭头 → 平空，有卖箭头 → 平多；本根没箭头时往前找最近一根有箭头的
    （同一根两种箭头时先看买箭头），按它的方向平反向仓。返回 (平多, 平空)。"""
    up = np.asarray(up, bool); dn = np.asarray(dn, bool)
    cur = np.where(up, 1, np.where(dn, -1, 0)).astype(float)
    s = pd.Series(np.where(cur != 0, cur, np.nan)).ffill().shift(1).to_numpy()
    none = ~up & ~dn
    exl = dn | (none & (s == -1)); exs = up | (none & (s == 1))
    return exl, exs


def arrows_net(D, B, up, dn, P, c, ea, tf, warm):
    """箭头型 Exp_：买箭头 → 开多并平空，卖箭头 → 开空并平多；本根没箭头按最近一个箭头平反向。"""
    exl, exs = arrow_close(up, dn)
    return exp_net(D, B, up, exl, dn, exs, P, 100, 200, c, ea, tf, warm)


def slope_net(D, B, v, P, c, ea, tf, warm, strict_prev=True, slp=100, tpp=200):
    """X2MA 型（CopyBuffer 3 根）：v[j] > v[j−1] → 平空，且 v[j−1] 比 v[j−2] 低（strict_prev=True：<；否则 ≤）→ 开多；
    v[j] < v[j−1] → 平多，且 v[j−1] 比 v[j−2] 高 → 开空。"""
    v0, v1, v2 = sh(v, 2), sh(v, 1), v
    with np.errstate(invalid="ignore"):
        rise = v1 < v2; fall = v1 > v2
        if strict_prev:
            bo = rise & (v0 > v1); so = fall & (v0 < v1)
        else:
            bo = rise & (v0 >= v1); so = fall & (v0 <= v1)
    return exp_net(D, B, bo, fall, so, rise, P, slp, tpp, c, ea, tf, warm)


def cross_net(D, B, ind, sig, P, c, ea, tf, warm):
    """主线/信号线型：ind[j] > sig[j] → 平空，且 ind[j−1] ≤ sig[j−1] → 开多；反之对称。"""
    with np.errstate(invalid="ignore"):
        up = ind > sig; dn = ind < sig
        bo = up & (sh(ind) <= sh(sig)); so = dn & (sh(ind) >= sh(sig))
    return exp_net(D, B, bo, dn, so, up, P, 100, 200, c, ea, tf, warm)


def htf_map(Bs, tfs, Bb, tfb):
    """小周期第 j 根收盘时刻，大周期最后一根已收盘 K 线的下标（没有为 −1）。"""
    return np.searchsorted(Bb["t"] + TFMS[tfb], Bs["t"] + TFMS[tfs], "right") - 1


def x2_net(D, Bs, trend, bo_raw, so_raw, P, c, ea, tf, warm):
    """*_X2 EA：大周期趋势 Trend（+1/−1/0）+ 小周期信号。Trend<0 → 平多，且小周期刚转空 → 开空；
    Trend>0 → 平空，且小周期刚转多 → 开多；Trend=0 什么都不做。BuyPosClose_/SellPosClose_ 默认 false（小周期信号不平仓）。"""
    with np.errstate(invalid="ignore"):
        bo = (trend > 0) & bo_raw; so = (trend < 0) & so_raw
    return exp_net(D, Bs, bo, trend < 0, so, trend > 0, P, 100, 200, c, ea, tf, warm)


# =====================================================================================
# MT5 口径的内置指标（照第 32 批）
# =====================================================================================
@njit(cache=False)
def rsi_mt5(x, n):
    """MT5 RSI.mq5：前 n 个差值简单平均起步，之后 Wilder 平滑；第 n 根之前为 0。"""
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
def wpr_mt5(h, l, c, n):
    """MT5 WPR.mq5：−(最高−收)/(最高−最低)×100，最高最低含本根共 n 根；区间为 0 时沿用上一个值。"""
    m = len(c); out = np.full(m, np.nan); pv = -50.0
    for i in range(n - 1, m):
        hh = h[i]; ll = l[i]
        for k in range(1, n):
            if h[i - k] > hh: hh = h[i - k]
            if l[i - k] < ll: ll = l[i - k]
        if hh != ll: pv = -(hh - c[i]) * 100.0 / (hh - ll)
        out[i] = pv
    return out


def atr_mt5(B, n):
    """MT5 iATR = TR 的 n 期简单平均（与 eng.atr 同）。"""
    return atr(B, n)


BIG = 1.7976931348623157e308      # MQL 的 EMPTY_VALUE / DBL_MAX


def demarker_mt5(B, n):
    """MT5 DeMarker.mq5：DeMax = max(H−H[−1],0)，DeMin = max(L[−1]−L,0)（第 0 根为 0），各取 n 期 SMA；DeM = a/(a+b)，分母 0 时为 0。"""
    h, l = B["h"], B["l"]
    dmx = np.r_[0.0, np.maximum(np.diff(h), 0)]; dmn = np.r_[0.0, np.maximum(-np.diff(l), 0)]
    a = sma(dmx, n); b = sma(dmn, n)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(a + b != 0, a / (a + b), 0.0)


def stoch_mt5(B, k=5, d=3, sl=3):
    """MT5 Stochastic.mq5（STO_LOWHIGH，信号线 SMA）：主线分母为 0 时取 100。"""
    hh = rmax(B["h"], k); ll = rmin(B["l"], k)
    num = pd.Series(B["c"] - ll).rolling(sl).sum().to_numpy(); den = pd.Series(hh - ll).rolling(sl).sum().to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        main = np.where(den == 0, 100.0, 100 * num / den)
    return main, sma(main, d)


def momentum_mt5(x, n):
    """MT5 iMomentum = 100 × x / x[−n]。"""
    return 100.0 * x / sh(x, n)


# =====================================================================================
# 指标 1：XRSIDeMarker_Histogram（20741）
# =====================================================================================
def ind_xrsidemarker(B, n=14, method=0, length=5, phase=15):
    """(RSI14 + 100×DeMarker14)/2，再 XMA（默认 SMA 5）；源码 begin = maxbar（倒序）= 正序下标 n。返回缓冲 0（UpBuffer）。"""
    r = rsi_mt5(B["c"].astype(float), n); dm = demarker_mt5(B, n)
    x = nz((r + 100 * dm) / 2)
    return SM.xma(method, x, length, phase, begin=n)


# =====================================================================================
# 指标 2：MA_Rounding（22116）和 MA_Rounding_Candle
# =====================================================================================
@njit(cache=False)
def _ma_round_k(ma, price1, maro):
    """MA_Rounding.mq5 的递推：从第 1 根起；MovAve1 初值 = 第 1 根价格，MovAle1 = 0；IndBuffer[0] 未写按 0。
    XMA 还没出值（EMPTY_VALUE）时按 DBL_MAX 参与比较（照源码）。"""
    n = len(ma); out = np.zeros(n); MovAve1 = price1; MovAle1 = 0.0
    for bar in range(1, n):
        m0 = ma[bar] if np.isfinite(ma[bar]) else BIG
        r = maro[bar]
        res1 = out[bar - 1]
        if (m0 > MovAve1 + r or m0 < MovAve1 - r or m0 > res1 + r or m0 < res1 - r
                or (m0 > res1 and MovAle1 == 1.0) or (m0 < res1 and MovAle1 == -1.0)):
            out[bar] = m0
        else:
            out[bar] = res1
        res0 = out[bar]; a0 = 0.0
        if res0 < res1: a0 = -1.0
        if res0 > res1: a0 = 1.0
        if res0 == res1: a0 = MovAle1
        MovAle1 = a0; MovAve1 = m0
    return out


def ind_ma_rounding(B, P, ipc, method=0, length=12, phase=15, maround=50):
    """MA_Rounding：XMA（默认 SMA12，begin 1）后「取整」：新均线离上一个输出值或上一根均线超过 MaRo 才更新，
    或者沿着上一次的方向继续走。MaRo = 50 points（5 位报价）= 5 个 4 位点 = 5×P。"""
    p = SM.price_series(ipc, B["o"], B["h"], B["l"], B["c"])
    ma = SM.xma(method, p, length, phase, begin=1)
    maro = 0.1 * maround * pd.Series(np.asarray(P, float)).bfill().ffill().to_numpy()
    out = _ma_round_k(ma, float(p[1]), maro)
    out[out >= BIG] = np.nan
    return out


def ind_ma_rounding_candle(B, P, method=0, length=12, phase=15, maround=50, gap=10):
    """MA_Rounding_Candle 颜色（缓冲 4）：开 = MA_Rounding(开盘价)，收 = MA_Rounding(收盘价)；
    若 |K 线开 − 收| ≤ Gap，则开 = 上一根的「收」。开 < 收 → 2，开 > 收 → 0，相等 → 1。
    Gap 源码是 10（直接和价格差比，外汇上恒成立）：按外汇上的实际效果，开恒等于上一根的「收」（与第 38 批 22392、第 42 批 22391 一致）。"""
    rc = ind_ma_rounding(B, P, 1, method, length, phase, maround)
    with np.errstate(invalid="ignore"):
        oo = sh(rc)
        col = np.where(oo < rc, 2.0, np.where(oo > rc, 0.0, 1.0))
    col[~(np.isfinite(oo) & np.isfinite(rc))] = np.nan
    return col


# =====================================================================================
# 指标 3：JCCX / JJRSX 和 ColorSchaff*TrendCycle（22219、22221）
# =====================================================================================
def ind_jccx(B, jma_len=8, jma_phase=100, jurx_len=8, ipc=1):
    """JCCX.mq5：jma = JJMA(价格, JMALength, phase, begin 0)；up = 价格 − jma；
    JCCX = JurX(up, begin 30) / JurX(|up|, begin 30)，夹到 ±1。
    JurX 还没出值时源码两个都是 EMPTY_VALUE，比值 = 1；分母为 0 时源码给 EMPTY_VALUE，这里沿用上一个值（极少见）。"""
    p = SM.price_series(ipc, B["o"], B["h"], B["l"], B["c"])
    jma = SM.jjma(p, jma_len, jma_phase, begin=0)
    up = p - jma
    u = SM.jurx(nz(up), jurx_len, begin=30); d = SM.jurx(nz(np.abs(up)), jurx_len, begin=30)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.clip(u / d, -1, 1)
    r = np.where(np.isfinite(u) & np.isfinite(d), r, 1.0)
    r = np.where(d == 0, np.nan, r)
    return pd.Series(r).ffill().fillna(1.0).to_numpy()


def ind_jjrsx(B, length=8, smooth=8, phase=100, ipc=1):
    """JJRSX.mq5：dp = 价格 − 前价格（从第 1 根起）；jrsx = JurX(dp)/JurX(|dp|)（begin 1），夹到 ±1，再 JJMA(Smooth, phase, begin 1)。
    分母为 0 时源码给 EMPTY_VALUE（会弄坏 JJMA），这里沿用上一个值（极少见）。JJMA 还没出值时按 0（源码 EMPTY−EMPTY=0，见 schaff）。"""
    p = SM.price_series(ipc, B["o"], B["h"], B["l"], B["c"])
    dp = np.r_[0.0, np.diff(p)]
    u = SM.jurx(dp, length, begin=1); d = SM.jurx(np.abs(dp), length, begin=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.clip(u / d, -1, 1)
    r = np.where(d == 0, np.nan, r); r[0] = 0.0
    r = pd.Series(r).ffill().fillna(0.0).to_numpy()
    return SM.jjma(r, smooth, phase, begin=1)


@njit(cache=False)
def _schaff_k(macd, cyc):
    """ColorSchaff*TrendCycle 的 OnCalculate：环形数组 MACD[]/ST[] 长度 Cycle，Count[] 初值全 0、static count=1
    （所以第 1、2 根都写在 0 号格，照源码）；从正序第 1 根起，STC[0] = 0；Factor = 0.5。"""
    n = len(macd); stc = np.zeros(n); M = np.zeros(cyc); ST = np.zeros(cyc)
    cnt_arr = np.zeros(cyc, np.int64); count = 1; st1 = False; st2 = False
    for i in range(1, n):
        b0 = cnt_arr[0]; b1 = cnt_arr[1]
        M[b0] = macd[i]
        lo = M.min(); hi = M.max()
        if hi - lo != 0: ST[b0] = (M[b0] - lo) / (hi - lo) * 100
        else: ST[b0] = ST[b1]
        if st1: ST[b0] = 0.5 * (ST[b0] - ST[b1]) + ST[b1]
        st1 = True
        lo = ST.min(); hi = ST.max()
        if hi - lo != 0: stc[i] = (ST[b0] - lo) / (hi - lo) * 200 - 100
        else: stc[i] = stc[i - 1]
        if st2: stc[i] = 0.5 * (stc[i] - stc[i - 1]) + stc[i - 1]
        st2 = True
        if i < n - 1:
            count -= 1
            if count < 0: count = cyc - 1
            for k in range(cyc):
                v = k + count
                if v > cyc - 1: v -= cyc
                cnt_arr[k] = v
    return stc


def ind_schaff(fast, slow, cycle=10):
    """缓冲 0 = STC（−100..+100）。MACD = 快线 − 慢线；两条线都还没出值时源码是 EMPTY−EMPTY = 0（或 1−1），这里按 0。"""
    m = np.asarray(fast, float) - np.asarray(slow, float)
    return _schaff_k(nz(m), int(cycle))


# =====================================================================================
# 指标 4：2XMA_Ichimoku_Oscillator（20739，用 XMA_Ichimoku）
# =====================================================================================
def ind_xma_ichimoku(B, up_p, dn_p, method, length, phase):
    """XMA_Ichimoku：(最近 up_p 根最高 + 最近 dn_p 根最低)/2（含本根，Up_mode=HIGH、Dn_mode=LOW），
    再 XMA；源码 begin = maxbar（倒序）= 正序下标 max(up_p, dn_p)。"""
    mid = (rmax(B["h"], up_p) + rmin(B["l"], dn_p)) / 2.0
    b = max(up_p, dn_p)
    return SM.xma(method, nz(mid), length, phase, begin=b)


@njit(cache=False)
def _dir_keep(x):
    """颜色型斜率：比上一根高 → +1，低 → −1，相等（或缺值）→ 沿用上一根；起点 0。"""
    n = len(x); d = np.zeros(n); cur = 0.0
    for i in range(1, n):
        if np.isfinite(x[i]) and np.isfinite(x[i - 1]):
            if x[i] > x[i - 1]: cur = 1.0
            elif x[i] < x[i - 1]: cur = -1.0
        d[i] = cur
    return d


def ind_2xma_ichimoku(B):
    """线 = XMA_Ichimoku(6,6,SMA25) − XMA_Ichimoku(9,9,SMA80)（除以 _Point 只是缩放）。
    颜色：上升 → 0（≥0）或 3（<0），下降 → 1 或 4，相等沿用上一根。返回方向 +1（0/3）/−1（1/4）/0（初值 2）。"""
    x1 = ind_xma_ichimoku(B, 6, 6, 0, 25, 15); x2 = ind_xma_ichimoku(B, 9, 9, 0, 80, 15)
    return _dir_keep(x1 - x2)


# =====================================================================================
# 指标 5：ColorXTRIX_Histogram（15491）
# =====================================================================================
def ind_xtrix(B, method=4, length=5, phase=100, smooth=5, mom=1, ipc=1):
    """ln(价格) → XMA(JJMA5, ph100, begin 0) → XMA(同, begin = GetStartBars = 30)；
    trix = 10000×(xx[t] − xx[t−1])；再 XMA(JJMA5, begin = 2×30 + 1 + 1 = 62)。返回缓冲 0。"""
    p = SM.price_series(ipc, B["o"], B["h"], B["l"], B["c"])
    m1 = SM.get_start_bars(method, length, phase); m3 = 2 * m1 + mom + 1
    x1 = SM.xma(method, np.log(p), length, phase, begin=0)
    x2 = SM.xma(method, x1, length, phase, begin=m1)
    tr = 10000 * (x2 - sh(x2, mom))
    return SM.xma(method, nz(tr), smooth, phase, begin=m3)


# =====================================================================================
# 指标 6：XMA_Range_Channel（14234）
# =====================================================================================
def ind_xma_range_channel(B, method=0, length=7, phase=100):
    """上线 = XMA(最高价)，下线 = XMA(最低价)（默认 SMA7，begin 0）。颜色缓冲 8：收 > 上线 → 3（阳/平）/2（阴）；
    收 < 下线 → 0（阴/平）/1（阳）；都不是 → EMPTY（这里 NaN）。"""
    up = SM.xma(method, B["h"], length, phase, begin=0); dn = SM.xma(method, B["l"], length, phase, begin=0)
    o, c = B["o"], B["c"]; col = np.full(len(c), np.nan)
    with np.errstate(invalid="ignore"):
        u = c > up; d = c < dn
    col = np.where(u, np.where(c >= o, 3.0, 2.0), col)
    col = np.where(d, np.where(c <= o, 0.0, 1.0), col)
    return col


# =====================================================================================
# 指标 7：Delta_WPR（16512）
# =====================================================================================
def ind_delta_wpr(B, p1=14, p2=30, level=-50):
    """颜色：wpr2 > maxLevel(= Level = −50) 且 wpr1 > wpr2 → 0（多）；wpr2 < minLevel(= −100−Level = −50) 且 wpr1 < wpr2 → 2（空）；否则 1。"""
    h, l, c = B["h"].astype(float), B["l"].astype(float), B["c"].astype(float)
    w1 = wpr_mt5(h, l, c, p1); w2 = wpr_mt5(h, l, c, p2)
    mx = int(-100 - (-100 - level)); mn = int(-100 - level)
    with np.errstate(invalid="ignore"):
        col = np.where((w2 > mx) & (w1 > w2), 0.0, 1.0)
        col = np.where((w2 < mn) & (w1 < w2), 2.0, col)
    col[~(np.isfinite(w1) & np.isfinite(w2))] = np.nan
    return col


# =====================================================================================
# 指标 8：VolatilityQuality（14312）
# =====================================================================================
@njit(cache=False)
def _vq_k(price, MC, MH, ML, MO, filt, smoothing, start):
    """SumVQ 递推：第 start(=min_rates_total) 根时 SumVQ_prev 重置为上一根价格；
    VQ = |((MC−MC1)/res1 + (MC−MO)/res2)/2| × ((MC−MC1)+(MC−MO))/2，res1 = max(MH−ML, MH−MC1, MC1−ML)，res2 = MH−ML；
    res1 或 res2 为 0 时 VQ = 价格（照源码）。|SumVQ − prev| < Filter 时不变。颜色从 start 起：升 0、降 1、平沿用。"""
    n = len(price); S = np.full(n, np.nan); col = np.full(n, np.nan); prev = price[0]
    for bar in range(n):
        if bar == start: prev = price[bar - 1]
        if bar < smoothing or not (np.isfinite(MC[bar]) and np.isfinite(MC[bar - smoothing]) and np.isfinite(MH[bar])
                                   and np.isfinite(ML[bar]) and np.isfinite(MO[bar])):
            continue
        mc = MC[bar]; mc1 = MC[bar - smoothing]; mh = MH[bar]; ml = ML[bar]; mo = MO[bar]
        res1 = max(mh - ml, max(mh - mc1, mc1 - ml)); res2 = mh - ml
        if res1 != 0 and res2 != 0:
            vq = abs(((mc - mc1) / res1 + (mc - mo) / res2) * 0.5) * ((mc - mc1 + (mc - mo)) * 0.5)
        else:
            vq = price[bar]
        s = prev + vq
        if filt[bar] > 0 and abs(s - prev) < filt[bar]: s = prev
        S[bar] = s; prev = s
    c = 0.0
    for bar in range(start, n):
        if np.isfinite(S[bar]) and np.isfinite(S[bar - 1]):
            if S[bar - 1] < S[bar]: c = 0.0
            elif S[bar - 1] > S[bar]: c = 1.0
        col[bar] = c
    return col


def ind_volatility_quality(B, P, method=3, length=5, phase=15, smoothing=1, filt=5, ipc=5):
    """MC/MH/ML/MO = XMA(中价/高/低/开)（默认 LWMA5，begin 0）；Filter = 5 points = 0.5 个 4 位点 = 0.5×P。返回颜色缓冲 1。
    （源码 SumVQ 在 MC 还没出值时也在累加 EMPTY 垃圾，但第 min_rates_total = 7 根会重置，这里直接从能算的那根起。）"""
    p = SM.price_series(ipc, B["o"], B["h"], B["l"], B["c"])
    MC = SM.xma(method, p, length, phase, begin=0); MH = SM.xma(method, B["h"], length, phase, begin=0)
    ML = SM.xma(method, B["l"], length, phase, begin=0); MO = SM.xma(method, B["o"], length, phase, begin=0)
    start = SM.get_start_bars(method, length, phase) + smoothing + 1
    f = 0.1 * filt * nz(P)
    return _vq_k(p.astype(float), MC, MH, ML, MO, f, smoothing, start)


# =====================================================================================
# 指标 9：Fisher_org_v1_Sign（15887）
# =====================================================================================
@njit(cache=False)
def _fisher_org_k(h, l, price, length, pt, up_lv, dn_lv, first):
    n = len(h); buy = np.zeros(n, np.bool_); sell = np.zeros(n, np.bool_); V1 = 0.0; F1 = 0.0
    for bar in range(first, n):
        smax = 0.0; smin = 9999999999.0
        for k in range(length):
            smax = max(smax, h[bar - k]); smin = min(smin, l[bar - k])
        if smax == smin: smax += pt[bar]
        w = (price[bar] - smin) / (smax - smin)
        V0 = (w - 0.5) + 0.67 * V1
        V0 = min(V0, 999.0); V0 = max(V0, -999.0)
        den = 1.0 - V0
        if den == 0: r2 = 1.0
        else:
            r2 = (1.0 + V0) / den
            if r2 < 0.0000001: r2 = 1.0
        F0 = 0.5 * np.log(r2) + 0.5 * F1
        if F0 > dn_lv and F1 <= dn_lv: buy[bar] = True
        if F0 < up_lv and F1 >= up_lv: sell[bar] = True
        V1 = V0; F1 = F0
    return buy, sell


def ind_fisher_org_sign(B, P, length=7, ipc=1, up_lv=1.5, dn_lv=-1.5, atr_p=14):
    """Fisher_org_v1_Sign：最近 7 根（含本根）最高最低（相等时最高 + _Point = 0.1×P）；
    Value = (wpr − 0.5) + 0.67×Value[−1]（只夹到 ±999，源码没有夹到 ±0.999）；Fish = 0.5·ln((1+V)/(1−V)) + 0.5·Fish[−1]，
    (1+V)/(1−V) < 1e−7（含 |V|>1 时为负）按 1。Fish 上穿 −1.5 → 买箭头，下穿 +1.5 → 卖箭头。从第 max(7,14)+1−1 = 14 根起。"""
    p = SM.price_series(ipc, B["o"], B["h"], B["l"], B["c"])
    pt = 0.1 * pd.Series(np.asarray(P, float)).bfill().ffill().to_numpy()
    first = max(length, atr_p) + 1 - 1
    return _fisher_org_k(B["h"].astype(float), B["l"].astype(float), p.astype(float), length, pt, up_lv, dn_lv, first)


# =====================================================================================
# 指标 10：FisherCyberCycle（12528）
# =====================================================================================
@njit(cache=False)
def _fcc_k(h, l, alpha, L):
    """照源码逐行：Price/Smooth/Value1 环形长度 L+3（Count2），Cycle 长度 L+2（Count1）；初始化时 Count 为恒等排列、
    static count=1（第一次重排后仍是恒等，所以第 3、4 根写同一格）；从第 3 根起，第 < L+3 根用 (Price[Count1[0]] + 2·Price[Count2[1]]
    + Price[Count2[2]])/4 起步（源码混用两个 Count，照抄）。触发线 = 前一根 Fish（第 2 根按 0）。"""
    n = len(h); F = np.zeros(n); T = np.zeros(n)
    K0 = (1.0 - 0.5 * alpha) ** 2; K1 = 2.0; K2 = 2.0 * (1.0 - alpha); K3 = (1.0 - alpha) ** 2
    s1 = L + 2; s2 = L + 3; mr = L + 3
    C1 = np.arange(s1); C2 = np.arange(s2)
    Pr = np.zeros(s2); Sm = np.zeros(s2); V1 = np.zeros(s2); Cy = np.zeros(s1)
    c1 = 1; c2 = 1
    for bar in range(3, n):
        Pr[C2[0]] = (h[bar] + l[bar]) / 2.0
        Sm[C2[0]] = (Pr[C2[0]] + 2.0 * Pr[C2[1]] + 2.0 * Pr[C2[2]] + Pr[C2[3]]) / 6.0
        if bar < mr:
            Cy[C1[0]] = (Pr[C1[0]] + 2.0 * Pr[C2[1]] + Pr[C2[2]]) / 4.0
        else:
            Cy[C1[0]] = K0 * (Sm[C2[0]] - K1 * Sm[C2[1]] + Sm[C2[2]]) + K2 * Cy[C1[1]] - K3 * Cy[C1[2]]
        hh = Cy[C1[0]]; ll = Cy[C1[0]]
        for k in range(L):
            t = Cy[C1[k]]
            if t > hh: hh = t
            if t < ll: ll = t
        if hh != ll: V1[C2[0]] = (Cy[C1[0]] - ll) / (hh - ll)
        else: V1[C2[0]] = 0.0
        f = (4.0 * V1[C2[0]] + 3.0 * V1[C2[1]] + 2.0 * V1[C2[2]] + V1[C2[3]]) / 10.0
        F[bar] = 0.5 * np.log((1.0 + 1.98 * (f - 0.5)) / (1.0 - 1.98 * (f - 0.5)))
        T[bar] = F[bar - 1]
        if bar < n - 1:
            c1 -= 1
            if c1 < 0: c1 = s1 - 1
            for k in range(s1):
                v = k + c1
                if v > s1 - 1: v -= s1
                C1[k] = v
            c2 -= 1
            if c2 < 0: c2 = s2 - 1
            for k in range(s2):
                v = k + c2
                if v > s2 - 1: v -= s2
                C2[k] = v
    F[:3] = np.nan; T[:3] = np.nan
    return F, T


def ind_fisher_cyber_cycle(B, alpha=0.07, length=8):
    return _fcc_k(B["h"].astype(float), B["l"].astype(float), alpha, length)


# =====================================================================================
# 指标 11：ColorMETRO_WPR（14495）
# =====================================================================================
@njit(cache=False)
def _metro_k(x, fast, slow):
    """StepWPR：从第 0 根起（f/s max1 = −999999、min1 = +999999，趋势 0）递推；返回 缓冲 0 = 快线 Line2、缓冲 1 = 慢线 Line3。"""
    n = len(x); L2 = np.full(n, np.nan); L3 = np.full(n, np.nan)
    fmax1 = -999999.0; fmin1 = 999999.0; smax1 = -999999.0; smin1 = 999999.0; ft = 0; st = 0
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
        if ft > 0: L2[i] = fmin0 + fast
        if ft < 0: L2[i] = fmax0 - fast
        if st > 0: L3[i] = smin0 + slow
        if st < 0: L3[i] = smax0 - slow
        fmin1 = fmin0; fmax1 = fmax0; smin1 = smin0; smax1 = smax0
    return L2, L3


def ind_color_metro_wpr(B, n=7, fast=5, slow=15):
    """WPR0 = WPR(7) + 100（MT5 WPR 前 n−1 根为 0，即 WPR0 = 100）。"""
    w = wpr_mt5(B["h"].astype(float), B["l"].astype(float), B["c"].astype(float), n)
    w = np.where(np.isfinite(w), w, 0.0) + 100.0
    return _metro_k(w, float(fast), float(slow))


# =====================================================================================
# 指标 12：XWAMI（21627）
# =====================================================================================
def ind_xwami(B, ip=1, ipc=1):
    """diff = 价格 − 前 iPeriod 根价格（从第 1 根起）；XMA1 = T3(4, 曲率 15, begin 1)，XMA2 = JJMA(13, ph15, begin 1+0)，
    XMA3 = JJMA(13, begin 1+0+30 = 31)，XMA4 = JJMA(4, begin 61)。缓冲 0 = XMA3，缓冲 1 = XMA4（除以 _Point 只是缩放）。"""
    p = SM.price_series(ipc, B["o"], B["h"], B["l"], B["c"])
    d = p - sh(p, ip); d[:ip] = 0.0
    m1 = ip; m2 = m1 + SM.get_start_bars(7, 4, 15); m3 = m2 + SM.get_start_bars(4, 13, 15); m4 = m3 + SM.get_start_bars(4, 13, 15)
    x1 = SM.xma(7, d, 4, 15, begin=m1)
    x2 = SM.xma(4, x1, 13, 15, begin=m2)
    x3 = SM.xma(4, x2, 13, 15, begin=m3)
    x4 = SM.xma(4, x3, 4, 15, begin=m4)
    return x3, x4


# =====================================================================================
# 指标 13：DarvasBoxes_System（15907）
# =====================================================================================
@njit(cache=False)
def _darvas_k(o, h, l, c, sym, shift):
    """状态机 1→5 循环（与行情无关，每 5 根重置一次箱体；相位从正序第 min_rates_total−1 = 3 根起算）：
    1：top = 高（symmetry 时 bottom = 低）；2：高 ≥ top 则 top = 高；3：top > 高 则 bottom = 低，否则 top = 高；
    4、5：top > 高 则 bottom 取更低的低，否则 top = 高；5 之后回到 1。初值 top/bottom = 第 2 根的高/低。
    颜色缓冲 6：收 > shift 根前的 top → 4（阳）/3；收 < shift 根前的 bottom → 0（阴）/1；否则 2。"""
    n = len(c); top = np.full(n, np.nan); bot = np.full(n, np.nan); col = np.full(n, np.nan)
    mr = 2 + shift; i0 = mr - 1
    bt = h[i0 - 1]; bb = l[i0 - 1]; state = 1
    for i in range(i0, n):
        if state == 1:
            bt = h[i]
            if sym: bb = l[i]
        elif state == 2:
            if bt <= h[i]: bt = h[i]
        elif state == 3:
            if bt > h[i]: bb = l[i]
            else: bt = h[i]
        elif state == 4:
            if bt > h[i]:
                if bb >= l[i]: bb = l[i]
            else: bt = h[i]
        elif state == 5:
            if bt > h[i]:
                if bb >= l[i]: bb = l[i]
            else: bt = h[i]
            state = 0
        top[i] = bt; bot[i] = bb
        state += 1
    for i in range(i0 + shift, n):
        k = 2.0
        if c[i] > top[i - shift]:
            k = 4.0 if o[i] < c[i] else 3.0
        if c[i] < bot[i - shift]:
            k = 0.0 if o[i] > c[i] else 1.0
        col[i] = k
    return col


def ind_darvas(B, symmetry=True, shift=2):
    return _darvas_k(B["o"].astype(float), B["h"].astype(float), B["l"].astype(float), B["c"].astype(float), symmetry, shift)


# =====================================================================================
# 指标 14：ColorXMACDCandle（14980）
# =====================================================================================
def ind_xmacd_candle(B, method=7, fast=12, slow=26, phase=100):
    """开 = XMA(开盘价,12) − XMA(开盘价,26)，收 = 同样用收盘价（默认 T3、曲率 100，begin 0）；颜色缓冲 4：开 < 收 → 2，开 > 收 → 0，相等 → 1。"""
    om = SM.xma(method, B["o"], fast, phase, begin=0) - SM.xma(method, B["o"], slow, phase, begin=0)
    cm = SM.xma(method, B["c"], fast, phase, begin=0) - SM.xma(method, B["c"], slow, phase, begin=0)
    with np.errstate(invalid="ignore"):
        col = np.where(om < cm, 2.0, np.where(om > cm, 0.0, 1.0))
    col[~(np.isfinite(om) & np.isfinite(cm))] = np.nan
    return col


# =====================================================================================
# 指标 15：i_Trend（13777）
# =====================================================================================
def ind_i_trend(B, ma_p=13, bb_p=20, ipc=1):
    """缓冲 0 = 价格 − 布林中线（SMA20，BBMode = 基线）；缓冲 1 = −(低 + 高 − 2×EMA13)。"""
    p = SM.price_series(ipc, B["o"], B["h"], B["l"], B["c"])
    a = p - sma(B["c"], bb_p)
    b = -(B["l"] + B["h"] - 2 * ema(B["c"], ma_p))
    a[:max(ma_p, bb_p)] = np.nan; b[:max(ma_p, bb_p)] = np.nan
    return a, b


# =====================================================================================
# 指标 16：i-SpectrAnalysis_WPR（16117，dt_FFT.mqh 的 fastcosinetransform）
# =====================================================================================
def _dct_filter(N=128, keep=20):
    """fastcosinetransform 是 NR cosft1（tnn+1 = 129 点 DCT-I，反变换乘 2/tnn，正反互逆）；
    正变换 → 第 ≥ keep 个系数清零 → 反变换 = 线性投影矩阵 (2/N)·T·diag(mask)·T。"""
    m = np.arange(N + 1)
    T = np.cos(np.pi * np.outer(m, m) / N); T[:, 0] *= 0.5; T[:, N] *= 0.5
    mask = (m < keep).astype(float)
    return (2.0 / N) * T @ np.diag(mask) @ T


def ind_spectr_wpr_signals(B, n=13, N=7, SS=20):
    """会重画的指标：每次计算取最近 M = 2^7+1 = 129 根 WPR(13)（倒序，aa[0] = 当前 K 线），DCT 低通（保留前 20 个系数）后
    写回这 129 根。EA 在新 K 线第一个 tick 读第 1、2、3 根：所以在第 j 根收盘后（j+1 开盘）用窗口
    [j+1 的首个 tick 的 WPR（高=低=收=开）, w[j], w[j−1], ..., w[j−127]] 滤波，取序号 1、2、3（= 第 j、j−1、j−2 根）。
    返回 (v1, v2, v3)：分别是第 j 根决策时滤波后的第 j、j−1、j−2 根值。"""
    h, l, c, o = B["h"].astype(float), B["l"].astype(float), B["c"].astype(float), B["o"].astype(float)
    w = wpr_mt5(h, l, c, n); nb = len(c); M = 2 ** N + 1
    # j+1 根第一个 tick 的 WPR：最高 = max(前 n−1 根最高, 开)，最低同理，收 = 开
    hh = np.maximum(rmax(h, n - 1), np.r_[o[1:], np.nan])
    ll = np.minimum(rmin(l, n - 1), np.r_[o[1:], np.nan])
    o1 = np.r_[o[1:], np.nan]
    with np.errstate(invalid="ignore", divide="ignore"):
        w0 = np.where(hh != ll, -(hh - o1) * 100.0 / (hh - ll), w)       # 区间为 0 沿用上一根（第 j 根）的值
    F = _dct_filter(M - 1, min(SS, M))[1:4]                             # 只要序号 1、2、3 三行
    v = np.full((nb, 3), np.nan)
    win = M - 1                                                         # 128 根已收盘 + 1 个当前
    if nb > win + n:
        W = np.lib.stride_tricks.sliding_window_view(w, win)[:, ::-1]   # 行 k：w[k+win−1], ..., w[k]（倒序）
        X = np.concatenate([w0[win - 1:, None], W], axis=1)             # 第 j = k+win−1 根决策时的倒序窗口
        ok = np.all(np.isfinite(X), axis=1)
        r = X @ F.T
        r[~ok] = np.nan
        v[win - 1:] = r
    return v[:, 0], v[:, 1], v[:, 2]


# =====================================================================================
# 指标 17：KWAN_NRP（20667）
# =====================================================================================
def ind_kwan(B, k=5, d=3, s=3, rsi_n=14, mom_n=14, method=0, length=3, phase=15):
    """kwan = Stoch 信号线(5,3,3) × RSI14 / Momentum14（MT5 动量 = 100·C/C[−14]），动量为 0 时 kwan = 100；
    再 XMA（SMA3），begin = maxbar（倒序）= 正序 min_rates_total = max(5+3+3+1, 14, 14) + GetStartBars(SMA,3) = 17。
    颜色：比上一根高 → 0，低 → 2，相等 → 1。"""
    _, sig = stoch_mt5(B, k, d, s); r = rsi_mt5(B["c"].astype(float), rsi_n); m = momentum_mt5(B["c"].astype(float), mom_n)
    with np.errstate(invalid="ignore", divide="ignore"):
        kw = np.where(m != 0, sig * r / m, 100.0)
    m1 = max(k + d + s + 1, rsi_n, mom_n); begin = m1 + SM.get_start_bars(method, length, phase)
    x = SM.xma(method, nz(kw), length, phase, begin=begin)
    px = sh(x)
    with np.errstate(invalid="ignore"):
        col = np.where(x > px, 0.0, np.where(x < px, 2.0, 1.0))
    col[~(np.isfinite(x) & np.isfinite(px))] = np.nan
    return col


# =====================================================================================
# 指标 18：derivative（13916）
# =====================================================================================
def ind_derivative(B, slowing=34, ipc=7):
    """100 × (价格 − 34 根前价格) / 34，价格 = 加权 (H+L+2C)/4。"""
    p = SM.price_series(ipc, B["o"], B["h"], B["l"], B["c"])
    return 100.0 * (p - sh(p, slowing)) / slowing


# =====================================================================================
# 各 EA
# =====================================================================================
def color_net(D, B, col, bull, bear, P, c, ea, tf, warm, duplex=False):
    """颜色型：第 j 根颜色属于 bull → 平空，且第 j−1 根颜色不属于 bull → 开多；bear 对称。"""
    col = np.asarray(col, float); pc = sh(col)
    isb = np.isin(col, bull); iss = np.isin(col, bear); pb = np.isin(pc, bull); ps = np.isin(pc, bear)
    bo = isb & ~pb; so = iss & ~ps
    if duplex:
        return exp_duplex(D, B, bo, iss, so, isb, P, 100, 200, c, ea, tf, warm)
    return exp_net(D, B, bo, iss, so, isb, P, 100, 200, c, ea, tf, warm)


def X20741(D, c):
    """Exp_XRSIDeMarker_Histogram（H4）：XRSIDeMarker 斜率转折（开仓条件前一根 ≥/≤，非严格）。"""
    tf = "H4"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    v = ind_xrsidemarker(B)
    return slope_net(D, B, v, P, c, "mt5_20741_XRSIDeMarker_Histogram", tf, 25, strict_prev=False)


def X22116(D, c):
    """Exp_MA_Rounding_Candle_MMRec（H1，多空两个 magic 独立）：颜色 2 → 开多/平空，颜色 0 → 开空/平多。"""
    tf = "H1"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    col = ind_ma_rounding_candle(B, P)
    return color_net(D, B, col, [2.0], [0.0], P, c, "mt5_22116_MA_Rounding_Candle_MMRec", tf, 30, duplex=True)


def _schaff_duplex(D, c, stc, ea, warm):
    tf = "H8"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    s = stc(B); ps = sh(s)
    with np.errstate(invalid="ignore"):
        bo = (s > 0) & (ps <= 0); bc = s < 0
        so = (s < 0) & (ps >= 0); sc = s > 0
    return exp_duplex(D, B, bo, bc, so, sc, P, 100, 200, c, ea, tf, warm)


def X22219(D, c):
    """Exp_ColorSchaffJCCXTrendCycle_MMRec_Duplex（H8）：STC 上穿 0 → 开多，STC < 0 → 平多；空单本子对称。"""
    def stc(B):
        return ind_schaff(ind_jccx(B, 23, 100, 8), ind_jccx(B, 50, 100, 8), 10)
    return _schaff_duplex(D, c, stc, "mt5_22219_ColorSchaffJCCXTrendCycle_Duplex", 90)


def X22221(D, c):
    """Exp_ColorSchaffJJRSXTrendCycle_MMRec_Duplex（H8）：同 22219，快慢线换成 JJRSX(23/50, Smooth 8, ph 100)。"""
    def stc(B):
        return ind_schaff(ind_jjrsx(B, 23, 8, 100), ind_jjrsx(B, 50, 8, 100), 10)
    return _schaff_duplex(D, c, stc, "mt5_22221_ColorSchaffJJRSXTrendCycle_Duplex", 90)


def X20739(D, c):
    """Exp_2XMA_Ichimoku_Oscillator（H4）：振荡线方向由降转升 → 开多（升 → 平空）；反之对称。"""
    tf = "H4"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    dr = ind_2xma_ichimoku(B); pd_ = sh(dr)
    up = dr > 0; dn = dr < 0
    return exp_net(D, B, up & (pd_ < 0), dn, dn & (pd_ > 0), up, P, 100, 200, c, "mt5_20739_2XMA_Ichimoku_Oscillator", tf, 95)


def X15491(D, c):
    """Exp_ColorXTRIX_Histogram（H4）：XTRIX 斜率转折（严格）。"""
    tf = "H4"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    return slope_net(D, B, ind_xtrix(B), P, c, "mt5_15491_ColorXTRIX_Histogram", tf, 100)


def X14234(D, c):
    """Exp_XMA_Range_Channel（H4）：收盘刚站上 SMA7(高) → 开多（站上 → 平空）；刚跌破 SMA7(低) → 开空。"""
    tf = "H4"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    col = ind_xma_range_channel(B)
    return color_net(D, B, col, [2.0, 3.0], [0.0, 1.0], P, c, "mt5_14234_XMA_Range_Channel", tf, 12)


def X16512(D, c):
    """Exp_Delta_WPR（H4）：颜色 0 → 开多/平空，2 → 开空/平多。"""
    tf = "H4"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    return color_net(D, B, ind_delta_wpr(B), [0.0], [2.0], P, c, "mt5_16512_Delta_WPR", tf, 35)


def X14312(D, c):
    """Exp_VolatilityQuality（H4）：颜色由 1 变 0 → 开多（0 → 平空）；由 0 变 1 → 开空。"""
    tf = "H4"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    col = ind_volatility_quality(B, P); pc = sh(col)
    up = col == 0; dn = col == 1
    return exp_net(D, B, up & (pc == 1), dn, dn & (pc == 0), up, P, 100, 200, c, "mt5_14312_VolatilityQuality", tf, 15)


def X15887(D, c):
    """Exp_Fisher_org_v1_Sign（H4）：箭头型（买箭头开多平空、卖箭头开空平多，没箭头按最近箭头平反向）。"""
    tf = "H4"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    up, dn = ind_fisher_org_sign(B, P)
    return arrows_net(D, B, up, dn, P, c, "mt5_15887_Fisher_org_v1_Sign", tf, 20)


def X12528(D, c):
    """Exp_FisherCyberCycle（H8）：Fish 上穿/下穿触发线（前一根 Fish）。"""
    tf = "H8"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    f, t = ind_fisher_cyber_cycle(B)
    return cross_net(D, B, f, t, P, c, "mt5_12528_FisherCyberCycle", tf, 20)


def X14495(D, c):
    """Exp_ColorMETRO_WPR（H8）：StepWPR 快线上穿/下穿慢线。"""
    tf = "H8"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    f, s = ind_color_metro_wpr(B)
    return cross_net(D, B, f, s, P, c, "mt5_14495_ColorMETRO_WPR", tf, 15)


def X21627(D, c):
    """Exp_XWAMI_MMRec（H1，多空两个 magic 独立）：Up（XMA3）上穿 Dn（XMA4）→ 开多，Up > Dn → 平空；反之对称。"""
    tf = "H1"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    u, d = ind_xwami(B); pu, pdn = sh(u), sh(d)
    with np.errstate(invalid="ignore"):
        up = u > d; dn = u < d
        bo = up & (pu <= pdn); so = dn & (pu >= pdn)
    return exp_duplex(D, B, bo, dn, so, up, P, 100, 200, c, "mt5_21627_XWAMI_MMRec", tf, 100)


def X15907(D, c):
    """Exp_DarvasBoxes_System（H4）：颜色 > 2（收盘突破 2 根前箱顶）且前一根 < 3 → 开多，> 2 → 平空；< 2 对称。"""
    tf = "H4"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    col = ind_darvas(B)
    return color_net(D, B, col, [3.0, 4.0], [0.0, 1.0], P, c, "mt5_15907_DarvasBoxes_System", tf, 20)


def X14980(D, c):
    """Exp_ColorXMACDCandle（H4，SignalMode = Histogram）：MACD 蜡烛颜色 2 → 开多/平空，0 → 开空/平多（1 不动作）。"""
    tf = "H4"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    return color_net(D, B, ind_xmacd_candle(B), [2.0], [0.0], P, c, "mt5_14980_ColorXMACDCandle", tf, 70)


def X13777(D, c):
    """Exp_i_Trend（H4）：缓冲 0（价格 − 布林中线）上穿/下穿缓冲 1（−(H+L−2·EMA13)）。"""
    tf = "H4"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    a, b = ind_i_trend(B)
    return cross_net(D, B, a, b, P, c, "mt5_13777_i_Trend", tf, 25)


def X16117(D, c):
    """Exp_i-SpectrAnalysis_WPR（H4）：每根决策时重算的 DCT 低通 WPR 斜率转折（非严格）。"""
    tf = "H4"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    v1, v2, v3 = ind_spectr_wpr_signals(B)
    with np.errstate(invalid="ignore"):
        rise = v2 < v1; fall = v2 > v1
        bo = rise & (v3 >= v2); so = fall & (v3 <= v2)
    return exp_net(D, B, bo, fall, so, rise, P, 100, 200, c, "mt5_16117_SpectrAnalysis_WPR", tf, 150)


def X20667(D, c):
    """Exp_KWAN_NRP（H1）：颜色 0（上升）→ 平空，且前一根不是 0 → 开多；颜色 2 对称。"""
    tf = "H1"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    return color_net(D, B, ind_kwan(B), [0.0], [2.0], P, c, "mt5_20667_KWAN_NRP", tf, 25)


def X13916(D, c):
    """Exp_derivative（H4）：derivative 上穿 0 → 开多（> 0 → 平空）；下穿 0 → 开空。"""
    tf = "H4"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    v = ind_derivative(B); pv = sh(v)
    with np.errstate(invalid="ignore"):
        up = v > 0; dn = v < 0
        bo = up & (pv <= 0); so = dn & (pv >= 0)
    return exp_net(D, B, bo, dn, so, up, P, 100, 200, c, "mt5_13916_derivative", tf, 40)


FUNCS = [X20741, X22116, X22219, X22221, X20739, X15491, X14234, X16512, X14312, X15887,
         X12528, X14495, X21627, X15907, X14980, X13777, X16117, X20667, X13916]
