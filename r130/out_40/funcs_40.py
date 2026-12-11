# -*- coding: utf-8 -*-
"""第 40 批：list_40.json 里能翻成规则的 EA（含它们用到的自定义指标）。规则见 rules_40.md，25 个的去留见 triage_40.json。
除 7810（MT4 GMMA）外全部是 Kositsin 的 Exp_ 系列（TradeAlgorithms.mqh 净额单仓；*_MMRec / *_NN3 按 magic 分开 → 多空各自独立的账本）。
每个自定义指标翻成一个 ind_* 函数；Kositsin 平滑库一律用 smooth.py（SM.xma / SM.jjma / SM.t3 / SM.jurx / SM.fatl / SM.satl / SM.stddev）。
SilverTrend、ColorX2MA_Digit 的取整上色、NRTR_ATR_STOP、ColorJJRSX 与第 35/38/32 批同源同文，照抄那几批的翻译保持一致。"""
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


def srv_hm(t):
    """服务器时间（UTC+2）一天里的分钟数。"""
    return ((np.asarray(t) + SRV) // MIN) % 1440


def PS(B, ipc):
    return SM.price_series(ipc, B["o"], B["h"], B["l"], B["c"])


TFMS = {"M30": 30 * MIN, "H1": H, "H2": 2 * H, "H3": 3 * H, "H4": 4 * H, "H6": 6 * H, "H8": 8 * H, "H12": 12 * H, "D1": DAY}


def tf_bars(D, tf):
    """M30/H1/H4 按 eng 默认（UTC 整点，第 40 批起 H4 也如此）；H2/H3/H6/H8/H12 按服务器零点对齐；D1 按服务器日。"""
    if tf == "D1":
        return bars(D, DAY, SRV)
    if tf in ("H2", "H3", "H6", "H8", "H12"):
        return bars(D, TFMS[tf], SRV)
    return bars(D, TFMS[tf])


def tf_points(D, B, tf):
    """1 点（4 位点）的价格：M30/H1/H4 = ATR14/PTS；D1 = 该日线收盘前最后一根已收盘 H1 的 ATR14/12（GUIDE「D1 用 H1 的点」）；
    H2/H3/H6/H8/H12 = 最后一根已收盘 H4 的 ATR14/25。"""
    if tf in PTS:
        return atr(B, 14) / PTS[tf]
    if tf == "D1":
        Bb = bars(D, H); a = atr(Bb, 14) / PTS["H1"]; ms = H
    else:
        Bb = bars(D, 4 * H); a = atr(Bb, 14) / PTS["H4"]; ms = 4 * H
    idx = np.searchsorted(Bb["t"] + ms, B["t"] + TFMS[tf], "right") - 1
    return np.where(idx >= 0, a[np.clip(idx, 0, None)], np.nan)


def htf_map(Bs, tfs, Bb, tfb):
    """小周期第 j 根收盘时刻，大周期最后一根已收盘 K 线的下标（没有为 −1）。"""
    return np.searchsorted(Bb["t"] + TFMS[tfb], Bs["t"] + TFMS[tfs], "right") - 1


def run_book2(D, B, ent, exl, exs, stops, mode, coin, ea, tf, maxhold=MAXHOLD_MIN, overlap=False, capf=None):
    """同 eng.run_book，但平多 exl / 平空 exs 是两个独立的布尔数组（同一根可能同时平多和平空）。
    第 j 根收盘出信号，第 j+1 根开盘先平后开（平仓那一分钟可以进新单）。capf(s)：额外的强制平仓分钟（每天 23:59 平仓）。"""
    o, h, l = D["o"], D["h"], D["l"]; first = B["first"]; nb = len(first); n = len(o); out = []; free_at = 0
    il = np.flatnonzero(exl); isx = np.flatnonzero(exs)
    for j in np.flatnonzero(ent != 0):
        if j + 1 >= nb: break
        s = first[j + 1]
        if not overlap and s < free_at: continue
        d = int(ent[j]); arr = il if d > 0 else isx; k = np.searchsorted(arr, j + 1)
        cap = first[arr[k] + 1] if (k < len(arr) and arr[k] + 1 < nb) else n
        cap = min(cap, s + maxhold, n)
        if capf is not None: cap = min(cap, capf(s))
        if cap <= s: continue
        sl, tp, trl = stops(j, d, o[s])
        if not (np.isfinite(sl) and np.isfinite(tp) and np.isfinite(trl)): continue
        m, px, why = sim(o, h, l, s, cap, d, o[s], sl, tp, trl, mode, False)
        out.append(rec(D, ea, coin, tf, s, m, d, o[s], px, why)); free_at = m if why == 0 else m + 1
    return out


def daily_close_capf(D, hm=23 * 60 + 59):
    """TimeTrade 默认 0:00–23:59：服务器 23:59 那一分钟不在交易时段 → 平掉全部持仓（在这一分钟开盘价平）。"""
    idx = np.flatnonzero(srv_hm(D["t"]) == hm); n = len(D["o"])
    def f(s):
        k = np.searchsorted(idx, s)
        return int(idx[k]) if k < len(idx) else n
    return f


def _b(x): return np.asarray(x, bool)


def exp_net(D, B, bo, bc, so, sc, P, c, ea, tf, warm, slp=100, tpp=200, maxhold=MAXHOLD_MIN, capf=None):
    """Exp_ 系列净额账户：bo 开多、bc 平多、so 开空、sc 平空（第 j 根收盘的标志，j+1 开盘先平后开）。
    同向已有持仓不再开；反向持仓没被平掉时不开；买卖同根都有时买优先。止损止盈 = slp/tpp 个 4 位点（StopLoss_/TakeProfit_ ÷10）。"""
    bo = _b(bo).copy(); so = _b(so).copy(); bc = _b(bc).copy(); sc = _b(sc).copy()
    for a in (bo, so, bc, sc): a[:warm] = False
    ent = np.where(bo, 1, np.where(so, -1, 0))
    return run_book2(D, B, ent, bc, sc, stopsP(P, slp, tpp, 0), 0, c, ea, tf, maxhold=maxhold, capf=capf)


def exp_duplex(D, B, bo, bc, so, sc, P, c, ea, tf, warm, slp=100, tpp=200):
    """按 magic 分开的多空两本账（对冲账户）：多单和空单各自单仓、各自管理，可以同时一多一空。"""
    n = len(B["c"]); z = np.zeros(n, bool)
    eL = np.where(_b(bo), 1, 0); eL[:warm] = 0
    eS = np.where(_b(so), -1, 0); eS[:warm] = 0
    bc = _b(bc).copy(); sc = _b(sc).copy(); bc[:warm] = False; sc[:warm] = False
    st = stopsP(P, slp, tpp, 0)
    return run_book2(D, B, eL, bc, z, st, 0, c, ea, tf) + run_book2(D, B, eS, z, sc, st, 0, c, ea, tf)


def arrow_close(up, dn):
    """Exp_ 箭头类 EA 的平仓标志：本根有买箭头 → 平空，有卖箭头 → 平多；本根没箭头时往前找最近一根有箭头的
    （同一根两种箭头时先看买箭头），按它的方向平反向仓。返回 (平多, 平空)。"""
    up = _b(up); dn = _b(dn)
    cur = np.where(up, 1, np.where(dn, -1, 0)).astype(float)
    s = pd.Series(np.where(cur != 0, cur, np.nan)).ffill().shift(1).to_numpy()
    none = ~up & ~dn
    exl = dn | (none & (s == -1)); exs = up | (none & (s == 1))
    return exl, exs


def state_flags(st):
    """状态型（云/颜色）：st[j] = +1 多头 / −1 空头 / 0 或 NaN 无。返回 (bo, bc, so, sc)：
    st[j]>0 → 平空，且 st[j−1] 不是 >0 → 开多；st[j]<0 → 平多，且 st[j−1] 不是 <0 → 开空。"""
    st = nz(st); p = sh(st)
    with np.errstate(invalid="ignore"):
        up = st > 0; dn = st < 0
        bo = up & ~(p > 0); so = dn & ~(p < 0)
    return bo, dn, so, up


def slope_flags(v, strict_prev=True):
    """X2MA 型（CopyBuffer 3 根）：v[j] > v[j−1] → 平空，且 v[j−1] 比 v[j−2] 低（strict：<；否则 ≤）→ 开多；反之对称。"""
    v0, v1, v2 = sh(v, 2), sh(v, 1), np.asarray(v, float)
    with np.errstate(invalid="ignore"):
        rise = v1 < v2; fall = v1 > v2
        if strict_prev:
            bo = rise & (v0 > v1); so = fall & (v0 < v1)
        else:
            bo = rise & (v0 >= v1); so = fall & (v0 <= v1)
    return bo, fall, so, rise


def cross_flags(a, b, strict_prev=False):
    """主线/信号线：a[j] > b[j] → 平空，且 a[j−1] ≤ b[j−1]（strict：<）→ 开多；反之对称。"""
    a = np.asarray(a, float); b = np.asarray(b, float); pa, pb = sh(a), sh(b)
    with np.errstate(invalid="ignore"):
        up = a > b; dn = a < b
        if strict_prev:
            bo = up & (pa < pb); so = dn & (pa > pb)
        else:
            bo = up & (pa <= pb); so = dn & (pa >= pb)
    return bo, dn, so, up


def color_flags(col, up_c, dn_c):
    """颜色型：col[j] == up_c → 平空，且 col[j−1] != up_c → 开多；col[j] == dn_c → 平多，且 col[j−1] != dn_c → 开空。"""
    col = np.asarray(col, float); p = sh(col)
    up = col == up_c; dn = col == dn_c
    with np.errstate(invalid="ignore"):
        bo = up & (p != up_c) & np.isfinite(p); so = dn & (p != dn_c) & np.isfinite(p)
    return bo, dn, so, up


@njit(cache=False)
def _round_color(x, u, start, up_c, dn_c, init):
    """Digit 版指标：线值按单位 u 取整（MathRound），取整后上升 → up_c，下降 → dn_c，不变沿用上一根颜色（第 start−1 根为 init）。
    同一根里前后两值用同一个单位 u[i] 取整（u 随 ATR 变，见 rules）。"""
    n = len(x); col = np.full(n, np.nan); last = init
    for i in range(start, n):
        if not (np.isfinite(x[i]) and np.isfinite(x[i - 1]) and np.isfinite(u[i]) and u[i] > 0):
            continue
        tr = np.floor(x[i] / u[i] + 0.5) - np.floor(x[i - 1] / u[i] + 0.5)
        if tr > 0: last = up_c
        elif tr < 0: last = dn_c
        col[i] = last
    return col


# =====================================================================================
# MT5 内置指标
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


def rvi_mt5(B, n=10):
    """MT5 RVI.mq5：RVI = Σ_n[(C−O)+2(C1−O1)+2(C2−O2)+(C3−O3)] / Σ_n[(H−L)+2(…)+…]（第 39 批同）。只用主线。"""
    co = B["c"] - B["o"]; hl = B["h"] - B["l"]
    v1 = co + 2 * sh(co) + 2 * sh(co, 2) + sh(co, 3); v2 = hl + 2 * sh(hl) + 2 * sh(hl, 2) + sh(hl, 3)
    s1 = pd.Series(v1).rolling(n).sum().to_numpy(); s2 = pd.Series(v2).rolling(n).sum().to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.where(s2 != 0, s1 / s2, s1)
    return r


def momentum_mt5(x, n):
    """MT5 iMomentum = 100 × x[t] / x[t−n]。"""
    x = np.asarray(x, float); return 100.0 * x / sh(x, n)


# =====================================================================================
# 指标 1：Karpenko（11247）
# =====================================================================================
def ind_karpenko(B, basic_ma=144, history=500):
    """Karpenko：base = SMA144(收)，平均振幅 = 最近 500 根 (H−L) 均值。上轨 Up 从 base 起每次 ×1.618 扩到高于本根最高价，
    下轨同理。若本根最高价 ≤ base（Up 没动）：缓冲0 = base − dw < 缓冲1 = base（空）；否则缓冲0 = base + up > base（多）。
    ⇒ 状态 = 最高价 > SMA144 为多（+1），否则空（−1）。从第 500 根起（min_rates_total = 500）。"""
    base = sma(B["c"], basic_ma); rng = sma(B["h"] - B["l"], history)
    with np.errstate(invalid="ignore"):
        st = np.where(B["h"] > base, 1.0, -1.0)
        st = np.where(rng > 0, st, np.where(B["h"] > base, 1.0, 0.0))     # 振幅为 0 时下轨不扩，两缓冲相等
    st[:max(basic_ma, history)] = np.nan
    return st


# =====================================================================================
# 指标 2：Trading_Channel_Index（21829）
# =====================================================================================
def ind_tci(B, m1=0, l1=60, ph1=15, m2=0, l2=30, ph2=100, coeff=0.015, ipc=1, hi=50, lo=-50):
    """TCI：xma = XMA1(价, begin 0)；b1 = |价 − xma|（为 0 用 _Point）；源码 b2 = (价 − xma)/(b1·Coeff)（用的是 b1 不是 xb1，
    照字面 ⇒ b2 = ±1/0.015 = ±66.7，价=xma 时 0）；TCI = XMA3(b2, begin = 2·GetStartBars)。
    颜色：>50 → 0，>0 → 1，<−50 → 4，<0 → 3，否则 2；从 min_rates_total = 2·GSB1 + GSB2 起。"""
    price = PS(B, ipc); xm = SM.xma(m1, price, l1, ph1, begin=0)
    d = price - xm
    b2 = np.where(d > 0, 1.0, np.where(d < 0, -1.0, 0.0)) / coeff
    b2 = nz(b2)
    g1 = SM.get_start_bars(m1, l1, ph1)
    tci = SM.xma(m2, b2, l2, ph2, begin=2 * g1)
    with np.errstate(invalid="ignore"):
        col = np.full(len(tci), 2.0)
        col = np.where(tci > hi, 0.0, np.where(tci > 0, 1.0, col))
        col = np.where(tci < lo, 4.0, np.where(tci < 0, 3.0, col))
    col[:2 * g1 + SM.get_start_bars(m2, l2, ph2)] = np.nan
    col[~np.isfinite(tci)] = np.nan
    return col


# =====================================================================================
# 指标 3：ColorZerolagMomentum（16981）/ ColorZerolagRVI（13195）——同一个五周期加权 + 递推平滑骨架
# =====================================================================================
@njit(cache=False)
def _zerolag_slow(fast, start, smoothing):
    n = len(fast); slow = np.full(n, np.nan)
    if start >= n: return slow
    c = (smoothing - 1.0) / smoothing
    slow[start] = fast[start] / smoothing
    for i in range(start + 1, n):
        slow[i] = fast[i] / smoothing + slow[i - 1] * c
    return slow


def _zerolag(oscs, factors, start, smoothing):
    """Fast = Σ Factor_k·Osc_k，源码第 3 项误用 Factor2（Osc3 = Factor2·Osc3），照字面；
    Slow[start] = Fast/smoothing，之后 Slow = Fast/smoothing + Slow[−1]·(smoothing−1)/smoothing。"""
    f1, f2, f3, f4, f5 = factors
    fast = f1 * oscs[0] + f2 * oscs[1] + f2 * oscs[2] + f4 * oscs[3] + f5 * oscs[4]
    fast = np.asarray(fast, float)
    slow = _zerolag_slow(np.where(np.isfinite(fast), fast, np.nan), start, float(smoothing))
    fast = fast.copy(); fast[:start] = np.nan
    return fast, slow


def ind_zerolag_momentum(B, smoothing=15, periods=(8, 21, 34, 55, 89), factors=(0.05, 0.10, 0.16, 0.26, 0.43)):
    """ColorZerolagMomentum：五个 MT5 iMomentum(收)（100·C/C[−n]）加权；StartBar = 3·max(周期)+2 = 269。返回 (Fast=缓冲0, Slow=缓冲1)。"""
    c = B["c"]; osc = [momentum_mt5(c, p) for p in periods]
    return _zerolag(osc, factors, 3 * max(periods) + 2, smoothing)


def ind_zerolag_rvi(B, smoothing=15, periods=(8, 21, 34, 55, 89), factors=(0.05, 0.10, 0.16, 0.26, 0.43)):
    """ColorZerolagRVI：五个 MT5 iRVI 主线加权；StartBar = max(周期)+2 = 91。返回 (Fast, Slow)。"""
    osc = [rvi_mt5(B, p) for p in periods]
    return _zerolag(osc, factors, max(periods) + 2, smoothing)


# =====================================================================================
# 指标 4：BlauErgodicMDI（21013）
# =====================================================================================
def ind_blau_mdi(B, method=1, L=20, L1=5, L2=3, L3=8, ph=15, ipc=1):
    """BlauErgodicMDI：xprice = XMA(价, 20)；dif = (价 − xprice)/_Point；xdif = XMA(dif, 5)；xxdif = XMA(xdif, 3) = 柱（缓冲2）；
    xxxdif = XMA(xxdif, 8)（缓冲1）。begin 逐级加 GetStartBars（EMA 都是 0）。/_Point 只是缩放，这里省略。返回 (柱, 信号)。"""
    price = PS(B, ipc)
    g = lambda Ln: SM.get_start_bars(method, Ln, ph)
    m1 = g(L); m2 = m1 + g(L1); m3 = m2 + g(L2)
    xp = SM.xma(method, price, L, ph, begin=0)
    dif = price - xp
    xd = SM.xma(method, dif, L1, ph, begin=m1)
    xxd = SM.xma(method, xd, L2, ph, begin=m2)
    xxxd = SM.xma(method, xxd, L3, ph, begin=m3)
    return xxd, xxxd


# =====================================================================================
# 指标 5：i-CAi（15979）
# =====================================================================================
@njit(cache=False)
def _icai_k(xma, sd, start):
    n = len(xma); out = np.full(n, np.nan)
    for b in range(start, n):
        if not (np.isfinite(xma[b]) and np.isfinite(sd[b])):
            continue
        prev = out[b - 1] if (b > start and np.isfinite(out[b - 1])) else xma[b]
        ps = sd[b] * sd[b]; pd_ = (prev - xma[b]) ** 2
        k = 0.0 if (pd_ < ps or pd_ == 0.0) else 1.0 - ps / pd_
        out[b] = prev + k * (xma[b] - prev)
    return out


def ind_icai(B, method=0, L=12, ph=15, ipc=1):
    """i-CAi：xma = XMA(价, 12, begin 1)；stdev = StdDev(价, xma, 12, begin 1)；
    bar > min_rates(12) 时 prev = 上一根值，否则 prev = xma；koeff = 0（(prev−xma)² < stdev² 或 = 0），否则 1 − stdev²/(prev−xma)²；
    Ind = prev + koeff·(xma − prev)。"""
    price = PS(B, ipc)
    xm = SM.xma(method, price, L, ph, begin=1)
    sd = SM.stddev(price, xm, L, 1.0, begin=1)
    start = SM.get_start_bars(method, L, ph)
    return _icai_k(xm, sd, start)


# =====================================================================================
# 指标 6：SilverTrend（21361，与第 35 批 20885 同文）
# =====================================================================================
def silvertrend_core(o, h, l, c, SSP=9, RISK=3):
    """SsMax = max(低[i], 高[i−SSP+1..i])，SsMin = min(收[i], 低[i−SSP+1..i])，K = 33−RISK；
    收 < SsMin+(SsMax−SsMin)K/100 → 下；收 > SsMax−(SsMax−SsMin)K/100 → 上；否则沿用。从第 SSP 根起算，初始趋势 0。"""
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
    """SilverTrend.mq5（彩色 K 线，缓冲 4）：上升趋势 阳/平 0、阴 1；下降趋势 阴/平 4、阳 3；无趋势 2。"""
    o, c = B["o"], B["c"]; t = silvertrend_core(B["o"], B["h"], B["l"], B["c"], SSP, RISK)
    col = np.full(len(c), 2.0)
    col = np.where(t > 0, np.where(o <= c, 0.0, 1.0), col)
    col = np.where(t < 0, np.where(o >= c, 4.0, 3.0), col)
    col[:SSP] = np.nan
    return col


# =====================================================================================
# 指标 7：ColorJFatl_Digit（21361 / 21409）
# =====================================================================================
def ind_jfatl_digit(B, P, length=5, phase=-100, ipc=1, digit=2):
    """ColorJFatl_Digit：FATL（39 抽头，从第 38 根）→ JJMA(length, phase, begin 38)，按 _Point·10^Digit 取整
    （5 位报价 → 10^(Digit−1) 个 4 位点，这里 = 10^(Digit−1)·P）；颜色：取整后上升 2、下降 0、不变沿用（缓冲 1）。"""
    f = SM.fatl(PS(B, ipc), begin=0)
    j = SM.jjma(f, length, phase, begin=38)
    u = (10.0 ** (digit - 1)) * np.asarray(P, float)
    return _round_color(j, u, 38 + 30 + 1, 2.0, 0.0, 1.0)


# =====================================================================================
# 指标 8：ForecastOscilator（13636）
# =====================================================================================
@njit(cache=False)
def _fosc_k(p, length, w1, w2, c1, c2, c3, c4, Kx, Br):
    n = len(p); ind = np.zeros(n); sig = np.zeros(n)
    buy = np.zeros(n, np.bool_); sell = np.zeros(n, np.bool_)
    e1 = e2 = e3 = e4 = e5 = e6 = 0.0
    for bar in range(length + 2, n):
        s = 0.0
        for i in range(length, 0, -1):
            s += (i - Br) * p[bar - length + i]
        WT = s * Kx
        fo = (p[bar] - WT) / WT * 100.0
        e1 = w1 * fo + w2 * e1; e2 = w1 * e1 + w2 * e2; e3 = w1 * e2 + w2 * e3
        e4 = w1 * e3 + w2 * e4; e5 = w1 * e4 + w2 * e5; e6 = w1 * e5 + w2 * e6
        t3 = c1 * e6 + c2 * e5 + c3 * e4 + c4 * e3
        ind[bar] = fo; sig[bar] = t3
        # 处理第 bar 根时在第 bar−1 根画箭头（只用到 bar−1 及以前的值）
        if ind[bar - 1] > sig[bar - 2] and ind[bar - 2] <= sig[bar - 3] and sig[bar - 1] < 0 and (t3 - 0.05) != 0.0:
            buy[bar - 1] = True
        if ind[bar - 1] < sig[bar - 2] and ind[bar - 2] >= sig[bar - 3] and sig[bar - 1] > 0 and (t3 + 0.05) != 0.0:
            sell[bar - 1] = True
    return buy, sell


def ind_forecast_osc(B, length=15, t3=3, b=0.7, ipc=1):
    """Forecast Oscillator：WT = 线性回归终点（Σ(i−(L+1)/3)·价[t−L+i]·6/(L(L+1))）；FO = (价 − WT)/WT·100；
    信号 = T3(FO)，n = 1 + 0.5·(max(0,t3)−1) = 2 ⇒ w1 = 2/3（源码 n 是未初始化的全局 0）。
    第 t 根买箭头：FO[t] > Sig[t−1] 且 FO[t−1] ≤ Sig[t−2] 且 Sig[t] < 0；卖箭头对称（Sig[t] > 0）。箭头在第 t+1 根开始计算时才画上，
    只依赖第 t 根及以前，所以 EA 在第 t+1 根开盘读 shift 1 能看到。"""
    p = PS(B, ipc).astype(float)
    b2 = b * b; b3 = b2 * b
    c1 = -b3; c2 = 3 * (b2 + b3); c3 = -3 * (2 * b2 + b + b3); c4 = 1 + 3 * b + b3 + 3 * b2
    nn = max(0.0, float(t3)); nn = 1 + 0.5 * (nn - 1); w1 = 2 / (nn + 1); w2 = 1 - w1
    Kx = 6.0 / (length * (length + 1.0)); Br = (length + 1.0) / 3.0
    return _fosc_k(p, int(length), w1, w2, c1, c2, c3, c4, Kx, Br)


# =====================================================================================
# 指标 9：RSI_Histogram（14951）/ Delta_RSI（16487）
# =====================================================================================
def ind_rsi_hist(B, n=14, hi=60, lo=40):
    """RSI_Histogram：MT5 RSI14；> 60 → 颜色 0，< 40 → 2，否则 1（缓冲 2）。"""
    r = rsi_mt5(B["c"].astype(float), n)
    col = np.where(r > hi, 0.0, np.where(r < lo, 2.0, 1.0)); col[:n] = np.nan
    return col


def ind_delta_rsi(B, n1=14, n2=50, level=50):
    """Delta_RSI：RSI50 > 50 且 RSI14 > RSI50 → 颜色 0（Up）；RSI50 < 50 且 RSI14 < RSI50 → 2（Down）；否则 1。"""
    r1 = rsi_mt5(B["c"].astype(float), n1); r2 = rsi_mt5(B["c"].astype(float), n2)
    mx = level; mn = 100 - level
    col = np.ones(len(r1))
    col = np.where((r2 > mx) & (r1 > r2), 0.0, col)
    col = np.where((r2 < mn) & (r1 < r2), 2.0, col)
    col[:max(n1, n2)] = np.nan
    return col


# =====================================================================================
# 指标 10：ColorJSatl_Digit（16408）
# =====================================================================================
def ind_jsatl_digit(B, P, length=5, phase=100, ipc=1, digit=2):
    """ColorJSatl_Digit：SATL（65 抽头，begin 0，首值第 64 根）→ JJMA(5, 100, begin 64)，按 10^(Digit−1)·P 取整；
    颜色：取整后上升 1、下降 0、不变沿用（第 64 根颜色未赋值按 0）。"""
    s = SM.satl(PS(B, ipc), begin=0)
    j = SM.jjma(s, length, phase, begin=64)
    u = (10.0 ** (digit - 1)) * np.asarray(P, float)
    return _round_color(j, u, 65, 1.0, 0.0, 0.0)


# =====================================================================================
# 指标 11：SSL_NRTR（22118）
# =====================================================================================
def ind_ssl_nrtr(B, method=7, L=12, ph=15):
    """SSL_NRTR：上 = XMA(最高, begin 1)，下 = XMA(最低, begin 1)（默认 T3 12、曲率 15）；
    收 < 下 → 颜色 2；收 > 上 → 0；否则 1（缓冲 1，线值本身不影响 EA）。"""
    up = SM.xma(method, B["h"].astype(float), L, ph, begin=1)
    dn = SM.xma(method, B["l"].astype(float), L, ph, begin=1)
    c = B["c"]
    with np.errstate(invalid="ignore"):
        col = np.where(c < dn, 2.0, np.where(c > up, 0.0, 1.0))
    col[~(np.isfinite(up) & np.isfinite(dn))] = np.nan
    return col


# =====================================================================================
# 指标 12：XROC2_VG（18524）
# =====================================================================================
def ind_xroc2(B, r1=8, m1=4, l1=5, p1=15, r2=14, m2=4, l2=5, p2=15):
    """XROC2_VG（ROCType = MOM）：res = C − C[−r]；缓冲0 = XMA(res1, begin r1+1)，缓冲1 = XMA(res2, begin r2+1)（默认 JJMA 5, 相位 15）。"""
    c = B["c"].astype(float)
    res1 = nz(c - sh(c, r1)); res2 = nz(c - sh(c, r2))
    return SM.xma(m1, res1, l1, p1, begin=r1 + 1), SM.xma(m2, res2, l2, p2, begin=r2 + 1)


# =====================================================================================
# 指标 13：GMMA Short/Long（7810，MT4）
# =====================================================================================
def ind_gmma(B):
    """GMMAShort6 = EMA 3/5/8/10/12/15，GMMALong6 = EMA 30/35/40/45/50/60（收盘，MT4 iMA MODE_EMA）。"""
    c = B["c"].astype(float)
    return [ema(c, p) for p in (3, 5, 8, 10, 12, 15)], [ema(c, p) for p in (30, 35, 40, 45, 50, 60)]


# =====================================================================================
# 指标 14：Open_Oscillator_Cloud（21610）
# =====================================================================================
@njit(cache=False)
def _open_osc_raw(o, h, l, per):
    n = len(o); up = np.full(n, np.nan); dn = np.full(n, np.nan)
    for t in range(per - 1, n):
        ih = t; il = t
        for k in range(1, per):
            if h[t - k] > h[ih]: ih = t - k
            if l[t - k] < l[il]: il = t - k
        up[t] = o[t] - o[ih]; dn[t] = o[il] - o[t]
    return up, dn


def ind_open_osc(B, per=20, method=0, L=10, ph=15):
    """Open_Oscillator_Cloud：up = 开[t] − 开[最近 20 根最高价所在根]，dn = 开[最近 20 根最低价所在根] − 开[t]；
    各自 XMA（SMA10），begin = 第 19 根（源码 series 模式 begin = rates_total − 20）。缓冲0 = up，缓冲1 = dn。"""
    up, dn = _open_osc_raw(B["o"].astype(float), B["h"].astype(float), B["l"].astype(float), per)
    return SM.xma(method, nz(up), L, ph, begin=per - 1), SM.xma(method, nz(dn), L, ph, begin=per - 1)


# =====================================================================================
# 指标 15：XPeriodCandleSystem（21539）
# =====================================================================================
def ind_xperiod_candle_sys(B, period=5, method=4, L=3, ph=100, bbm=0, bbl=20, bbph=15, dev=1.001):
    """XPeriodCandleSystem：O/H/L/C 各 XMA（JJMA 3, 相位 100, begin 1）；蜡烛开 = period−1 根前的平滑开，收 = 本根平滑收；
    颜色：开 ≤ 收 → 1，否则 3；再用平滑收盘做布林带（SMA20 begin 37，StdDev×1.001 begin 94）：
    开 ≤ 收 且 收 > 上轨 → 0；开 > 收 且 收 < 下轨 → 4（缓冲 7）。"""
    xo = SM.xma(method, B["o"].astype(float), L, ph, begin=1)
    xc = SM.xma(method, B["c"].astype(float), L, ph, begin=1)
    op = sh(xo, period - 1)
    g1 = SM.get_start_bars(method, L, ph); m2 = g1 + period + 1; m3 = m2 + SM.get_start_bars(bbm, bbl, bbph) + 1
    b2 = 1 + m2; b3 = b2 + m3
    xm = SM.xma(bbm, nz(xc), bbl, bbph, begin=b2)
    sd = SM.stddev(nz(xc), nz(xm), bbl, dev, begin=b3)
    with np.errstate(invalid="ignore"):
        col = np.where(op <= xc, 1.0, 3.0)
        col = np.where((op <= xc) & (xc > xm + sd), 0.0, col)
        col = np.where((op > xc) & (xc < xm - sd), 4.0, col)
    col[~(np.isfinite(op) & np.isfinite(xc))] = np.nan
    col[:b3 + bbl] = np.nan
    return col


# =====================================================================================
# 指标 16：XWAMI（21660）
# =====================================================================================
def ind_xwami(B, ip=1, ms=(7, 4, 4, 4), ls=(4, 13, 13, 4), ps=(15, 15, 15, 15), ipc=1):
    """XWAMI：diff = 价 − 价[−1]；XMA1(T3 4, begin 1) → XMA2(JJMA 13, begin 1+GSB) → XMA3(JJMA 13) = 缓冲0 → XMA4(JJMA 4) = 缓冲1。
    begin 逐级加 GetStartBars（T3 0、JJMA 30）。/_Point 只是缩放。"""
    p = PS(B, ipc).astype(float); d = nz(p - sh(p, ip))
    b = ip; x = d; outs = []
    for k in range(4):
        x = SM.xma(ms[k], x, ls[k], ps[k], begin=b)
        b += SM.get_start_bars(ms[k], ls[k], ps[k])
        outs.append(x)
    return outs[2], outs[3]


# =====================================================================================
# 指标 17：3LineBreak（15185）
# =====================================================================================
@njit(cache=False)
def _3lb(h, l, nb):
    n = len(h); col = np.full(n, np.nan); sw = False
    for i in range(nb, n):
        HH = h[i - 1]; LL = l[i - 1]
        for k in range(2, nb + 1):
            if h[i - k] > HH: HH = h[i - k]
            if l[i - k] < LL: LL = l[i - k]
        if sw and l[i] < LL: sw = False
        if (not sw) and h[i] > HH: sw = True
        col[i] = 0.0 if sw else 1.0
    return col


def ind_3linebreak(B, nb=3):
    """3LineBreak：HH/LL = 前 3 根（不含本根）最高/最低；Swing 为真且 低 < LL → 假；Swing 为假且 高 > HH → 真（同一根可先假后真）。
    颜色 0 = Swing 真（上），1 = 假（下）；Swing 初值假。"""
    return _3lb(B["h"].astype(float), B["l"].astype(float), nb)


# =====================================================================================
# 指标 18：DiNapoliStochastic（13547）
# =====================================================================================
@njit(cache=False)
def _dinapoli(h, l, c, fk, sk, sd, eps):
    n = len(c); sto = np.full(n, np.nan); sig = np.full(n, np.nan)
    if n <= fk: return sto, sig
    sto[fk - 1] = 50.0; sig[fk - 1] = 50.0
    for b in range(fk, n):
        HH = h[b]; LL = l[b]
        for k in range(1, fk):
            if h[b - k] > HH: HH = h[b - k]
            if l[b - k] < LL: LL = l[b - k]
        rg = max(HH - LL, eps)
        res = 100.0 * (c[b] - LL) / rg
        sto[b] = sto[b - 1] + (res - sto[b - 1]) / sk
        sig[b] = sig[b - 1] + (sto[b] - sig[b - 1]) / sd
    return sto, sig


def ind_dinapoli(B, fk=8, sk=3, sd=3):
    """DiNapoli 随机：Res = 100·(C − 8 根最低)/max(8 根最高 − 最低, 1 point)；Sto += (Res − Sto)/3；Sig += (Sto − Sig)/3；第 7 根起点 50。"""
    c = B["c"].astype(float)
    return _dinapoli(B["h"].astype(float), B["l"].astype(float), c, fk, float(sk), float(sd), 1e-12 * float(np.nanmean(c)))


# =====================================================================================
# 指标 19：NRTR_ATR_STOP（19343，与第 35 批 18448 同文）
# =====================================================================================
def nrtr_atr_stop(h, l, A, coef, i0):
    """NRTR_ATR_STOP.mq5 全量递推（前向下标，bar+1 = i−1）。处理第 i 根时会改写第 i−1 根的 Up/Down（翻转时），
    返回的是最终值（= EA 在第 i 根开盘读 shift 1 时看到的值；是否非 0 只取决于第 i−1 根及以前的数据）。"""
    n = len(h); Up = np.zeros(n); Dn = np.zeros(n); Up1 = np.zeros(n); Dn1 = np.zeros(n)
    T = 0; T_ = 0
    for i in range(i0, n):
        Up[i] = 0.0; Dn[i] = 0.0; Up1[i] = 0.0; Dn1[i] = 0.0
        R = coef * A[i]
        if T <= 0 and l[i - 1] > Dn[i - 1]:
            Up[i - 1] = l[i - 1] - R; T = 1
        if T >= 0 and h[i - 1] < Up[i - 1]:
            Dn[i - 1] = h[i - 1] + R; T = -1
        if T >= 0:
            if l[i - 1] > Up[i - 1] + R: Up[i] = l[i - 1] - R
            else: Up[i] = Up[i - 1]
        if T <= 0:
            if h[i - 1] < Dn[i - 1] - R: Dn[i] = h[i - 1] + R
            else: Dn[i] = Dn[i - 1]
        if T > 0 and T_ <= 0: Up1[i] = Up[i]
        if T < 0 and T_ >= 0: Dn1[i] = Dn[i]
        T_ = T
    return Up, Dn, Up1, Dn1


# =====================================================================================
# 指标 20：ColorX2MA_Digit（15792，与第 38 批 16681 同文）
# =====================================================================================
def ind_colorx2ma_digit(B, P, digit=2):
    """ColorX2MA_Digit：XMA(SMA12, begin 0) → XMA(JJMA5, 相位 15, begin 12)，按 10^(Digit−1)·P 取整；
    颜色：取整后上升 0、下降 2、不变沿用（从 min_rates_total = 12+30+2 起）。"""
    sb = SM.get_start_bars(0, 12, 15)
    x2 = SM.xma(4, SM.xma(0, B["c"].astype(float), 12, 15, begin=0), 5, 15, begin=sb)
    u = (10.0 ** (digit - 1)) * np.asarray(P, float)
    return _round_color(x2, u, sb + 30 + 2, 0.0, 2.0, 1.0)


# =====================================================================================
# 指标 21：KalmanFilter / KalmanFilterCandle（14384）
# =====================================================================================
@njit(cache=False)
def _kalman(x, K):
    n = len(x); out = np.empty(n); out[0] = x[0]; v = 0.0; s = np.sqrt(K / 100.0); k = K / 100.0
    for b in range(1, n):
        dd = x[b] - out[b - 1]
        err = out[b - 1] + dd * s
        v += dd * k
        out[b] = err + v
    return out


def ind_kalman_candle(B, K=1.0):
    """KalmanFilterCandle：开、收各自 KalmanFilter(K=1)：D = 价 − 上一值；值 = 上一值 + D·sqrt(K/100) + V，V += D·K/100（V 从 0 起）。
    颜色：K开 < K收 → 2，> → 0，= → 1（缓冲 4）。"""
    ko = _kalman(B["o"].astype(float), K); kc = _kalman(B["c"].astype(float), K)
    return np.where(ko < kc, 2.0, np.where(ko > kc, 0.0, 1.0))


# =====================================================================================
# 指标 22：ColorJJRSX（19666，与第 32 批 16673 同文）
# =====================================================================================
def ind_jjrsx(B, P, JurXPeriod=8, JMAPeriod=3, JMAPhase=100):
    """ColorJJRSX：dP = 收 − 前收（|dP| 为 0 时用 _Point = 0.1 个 4 位点）；RSX = 100×JurX8(dP)/JurX8(|dP|)（begin 1），
    再 JJMA(3, 相位 100, begin 2) = 缓冲 0。"""
    p = B["c"].astype(float); d = nz(p - sh(p)); a = np.abs(d); a = np.where(a == 0, 0.1 * nz(P), a)
    d[0] = 0.0; a[0] = 0.0
    up = SM.jurx(d, JurXPeriod, begin=1); dn = SM.jurx(a, JurXPeriod, begin=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = 100 * up / dn
    r = np.where(np.isfinite(r), r, 0.0)
    return SM.jjma(r, JMAPeriod, JMAPhase, begin=2)


# =====================================================================================
# 各 EA
# =====================================================================================
def X11247(D, c):
    """Exp_Karpenko（H4）：最高价 > SMA144 为多。转多开多、多头状态平空；对称。100/200 点。"""
    tf = "H4"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    bo, bc, so, sc = state_flags(ind_karpenko(B))
    return exp_net(D, B, bo, bc, so, sc, P, c, "mt5_11247_Exp_Karpenko", tf, warm=504)


def X21829(D, c):
    """Exp_Trading_Channel_Index（H4，Length1=60）：颜色 0（TCI>50）开多/平空，颜色 4（TCI<−50）开空/平多。"""
    tf = "H4"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    col = ind_tci(B, l1=60)
    bo, bc, so, sc = color_flags(col, 0.0, 4.0)
    return exp_net(D, B, bo, bc, so, sc, P, c, "mt5_21829_Exp_Trading_Channel_Index", tf, warm=152)


def X16981(D, c):
    """Exp_ColorZerolagMomentum_X2：H6 Fast vs Slow 定趋势，M30 Fast/Slow 交叉进场，趋势反向平仓（小周期信号不平仓）。"""
    Bs = tf_bars(D, "M30"); Bb = tf_bars(D, "H6"); P = tf_points(D, Bs, "M30")
    fb, sb_ = ind_zerolag_momentum(Bb)
    with np.errstate(invalid="ignore"):
        tb = np.where(fb > sb_, 1.0, np.where(fb < sb_, -1.0, 0.0))
    k = htf_map(Bs, "M30", Bb, "H6"); ok = (k >= 0)
    kk = np.clip(k, 0, None)
    trend = np.where(ok & (kk >= 273), tb[kk], 0.0)
    fs, ss = ind_zerolag_momentum(Bs); pf, ps_ = sh(fs), sh(ss)
    with np.errstate(invalid="ignore"):
        so = (trend < 0) & (pf >= ps_) & (fs < ss)
        bo = (trend > 0) & (pf <= ps_) & (fs > ss)
    return exp_net(D, Bs, bo, trend < 0, so, trend > 0, P, c, "mt5_16981_Exp_ColorZerolagMomentum_X2", "M30", warm=274)


def X21013(D, c):
    """Exp_BlauErgodicMDI_Tm（H4，Mode=twist）：柱（xxdif）由降转升开多、升平空；对称。服务器 23:59 全平。"""
    tf = "H4"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    hist, _ = ind_blau_mdi(B)
    bo, bc, so, sc = slope_flags(hist, strict_prev=True)
    return exp_net(D, B, bo, bc, so, sc, P, c, "mt5_21013_Exp_BlauErgodicMDI_Tm", tf, warm=30, capf=daily_close_capf(D))


def X15979(D, c):
    """Exp_i-CAi（H4）：i-CAi 线由降（或平）转升开多（Value[0] ≥ Value[1]），升平空；对称。"""
    tf = "H4"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    bo, bc, so, sc = slope_flags(ind_icai(B), strict_prev=False)
    return exp_net(D, B, bo, bc, so, sc, P, c, "mt5_15979_Exp_i-CAi", tf, warm=16)


def X13195(D, c):
    """Exp_ColorZerolagRVI（H4）：Fast 上穿 Slow（前一根严格 <）开多，Fast > Slow 平空；对称。"""
    tf = "H4"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    f, s = ind_zerolag_rvi(B)
    bo, bc, so, sc = cross_flags(f, s, strict_prev=True)
    return exp_net(D, B, bo, bc, so, sc, P, c, "mt5_13195_Exp_ColorZerolagRVI", tf, warm=95)


def X21361(D, c):
    """Exp_SilverTrend_ColorJFatl_Digit_MMRec：A = SilverTrend(H6)、B = ColorJFatl_Digit(H6)，各自多空两个 magic，共 4 本独立账。
    止损 100、止盈 250 点。"""
    tf = "H6"; B = tf_bars(D, tf); P = tf_points(D, B, tf); ea = "mt5_21361_Exp_SilverTrend_ColorJFatl_Digit_MMRec"
    col = silvertrend_colors(B, 9, 3); pc = sh(col)
    with np.errstate(invalid="ignore"):
        up = col < 2; dn = col > 2
        bo = up & (pc > 1); so = dn & (pc < 3)
    out = exp_duplex(D, B, bo, dn, so, up, P, c, ea, tf, warm=16, slp=100, tpp=250)
    cj = ind_jfatl_digit(B, P, 5, -100, 1, 2); pj = sh(cj)
    with np.errstate(invalid="ignore"):
        up = cj == 2; dn = cj == 0
        bo = up & (pj < 2); so = dn & (pj > 0)
    out += exp_duplex(D, B, bo, dn, so, up, P, c, ea, tf, warm=74, slp=100, tpp=250)
    return sorted(out, key=lambda r: r["s"])


def X13636(D, c):
    """Exp_ForecastOscilator（H12）：买箭头开多并平空，卖箭头开空并平多；本根无箭头按最近一个箭头平反向。"""
    tf = "H12"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    up, dn = ind_forecast_osc(B)
    exl, exs = arrow_close(up, dn)
    return exp_net(D, B, up, exl, dn, exs, P, c, "mt5_13636_Exp_ForecastOscilator", tf, warm=20)


def X14951(D, c):
    """Exp_RSI_Histogram（H4）：RSI14 刚升到 60 以上（颜色变 0）开多、颜色 0 平空；刚跌到 40 以下（变 2）开空、颜色 2 平多。"""
    tf = "H4"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    col = ind_rsi_hist(B); p = sh(col)
    with np.errstate(invalid="ignore"):
        up = col == 0; dn = col == 2
        bo = up & (p > 0); so = dn & (p < 2)
    return exp_net(D, B, bo, dn, so, up, P, c, "mt5_14951_Exp_RSI_Histogram", tf, warm=18)


def X16408(D, c):
    """Exp_ColorJSatl_Digit（H4，DIRECT）：颜色变 1（取整后上升）开多、颜色 1 平空；变 0 开空、颜色 0 平多。"""
    tf = "H4"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    col = ind_jsatl_digit(B, P); p = sh(col)
    with np.errstate(invalid="ignore"):
        up = col == 1; dn = col == 0
        bo = up & (p < 1); so = dn & (p > 0)
    return exp_net(D, B, bo, dn, so, up, P, c, "mt5_16408_Exp_ColorJSatl_Digit", tf, warm=99)


def X22118(D, c):
    """Exp_SSL_NRTR_Tm_Plus（H8）：颜色变 0 开多、颜色 0 平空；变 2 开空、颜色 2 平多；持仓满 1920 分钟平。"""
    tf = "H8"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    bo, bc, so, sc = color_flags(ind_ssl_nrtr(B), 0.0, 2.0)
    return exp_net(D, B, bo, bc, so, sc, P, c, "mt5_22118_Exp_SSL_NRTR_Tm_Plus", tf, warm=30, maxhold=1920)


def X18524(D, c):
    """Exp_XROC2_VG_Tm（H4）：快线（MOM8→JJMA5）上穿慢线（MOM14→JJMA5）开多、快 > 慢平空；对称。服务器 23:59 全平。"""
    tf = "H4"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    a, b = ind_xroc2(B)
    bo, bc, so, sc = cross_flags(a, b, strict_prev=False)
    return exp_net(D, B, bo, bc, so, sc, P, c, "mt5_18524_Exp_XROC2_VG_Tm", tf, warm=48, capf=daily_close_capf(D))


def X7810(D, c):
    """aaaea-gubi（mt4 7810，H1）：GMMA 长短两组均线排列 + 短组回调 → 顺势开仓；短 EMA3 跌破 EMA30 平多、升过 EMA60 平空；
    反向信号平仓并反手。止损 40、止盈 400、移动止损 50 点（2007 年 MT4，按 4 位字面）。加仓（最多 3 单）按单仓。"""
    B = bars(D, H); P = atr(B, 14) / PTS["H1"]
    f, s = ind_gmma(B); C = B["c"]
    f1 = [sh(x) for x in f]; f2 = [sh(x, 2) for x in f]
    with np.errstate(invalid="ignore"):
        sl_up = (s[0] > s[1]) & (s[1] > s[2]) & (s[2] > s[3]) & (s[3] > s[4]) & (s[4] > s[5])
        fs_up = (f[0] > f[1]) & (f[1] > f[2]) & (f[2] > f[3]) & (f[3] > f[4]) & (f[4] > f[5])
        baseL = sl_up & (f[5] > s[0]) & fs_up
        buy = baseL & ((f[2] >= C) | (f1[0] < f1[1]) | ((f1[0] == f1[1]) & (f2[0] < f2[1])))
        sl_dn = (s[0] < s[1]) & (s[1] < s[2]) & (s[2] < s[3]) & (s[3] < s[4]) & (s[4] < s[5])
        fs_dn = (f[0] < f[1]) & (f[1] < f[2]) & (f[2] < f[3]) & (f[3] < f[4]) & (f[4] < f[5])
        baseS = sl_dn & (f[5] < s[0]) & fs_dn
        sell = baseS & ((f[2] <= C) | (f1[0] > f1[1]) | ((f1[0] == f1[1]) & (f2[0] > f2[1])))
        sell = sell & ~buy                                   # buyorsell() 先返回 1
        exs = buy | (f[0] >= s[5])
        exl = sell | (f[0] <= s[0])
    ent = np.where(buy, 1, np.where(sell, -1, 0)); ent[:60] = 0
    return run_book2(D, B, ent, exl, exs, stopsP(P, 40, 400, 50), 1, c, "mt4_7810_GMMA_gubi", "H1")


def X21610(D, c):
    """Exp_Open_Oscillator_Cloud_MMRec（H1）：up 云在 dn 之上为多：转多开多（多 magic），多头状态平空（空 magic）；对称。"""
    tf = "H1"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    u, d = ind_open_osc(B)
    bo, bc, so, sc = cross_flags(u, d, strict_prev=False)
    return exp_duplex(D, B, bo, bc, so, sc, P, c, "mt5_21610_Exp_Open_Oscillator_Cloud_MMRec", tf, warm=34)


def X21539(D, c):
    """Exp_XPeriodCandleSystem_Tm_Plus（H4）：颜色变 0 开多、颜色 < 2 平空；变 4 开空、颜色 > 2 平多；持仓满 960 分钟平。"""
    tf = "H4"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    col = ind_xperiod_candle_sys(B); p = sh(col)
    with np.errstate(invalid="ignore"):
        bo = (col == 0) & (p != 0) & np.isfinite(p); so = (col == 4) & (p != 4) & np.isfinite(p)
        sc = col < 2; bc = col > 2
    return exp_net(D, B, bo, bc, so, sc, P, c, "mt5_21539_Exp_XPeriodCandleSystem_Tm_Plus", tf, warm=115, maxhold=960)


def X21660(D, c):
    """Exp_XWAMI_NN3_MMRec：XWAMI 主线/信号线交叉，A=H8（300/1000 点）、B=H4（200/600）、C=H1（100/300），各自多空 magic，共 6 本账。"""
    ea = "mt5_21660_Exp_XWAMI_NN3_MMRec"; out = []
    for tf, slp, tpp in (("H8", 300, 1000), ("H4", 200, 600), ("H1", 100, 300)):
        B = tf_bars(D, tf); P = tf_points(D, B, tf)
        u, d = ind_xwami(B)
        bo, bc, so, sc = cross_flags(u, d, strict_prev=False)
        out += exp_duplex(D, B, bo, bc, so, sc, P, c, ea, tf, warm=95, slp=slp, tpp=tpp)
    return sorted(out, key=lambda r: r["s"])


def X16487(D, c):
    """Exp_Delta_RSI（H4）：颜色变 0（RSI50>50 且 RSI14>RSI50）开多、颜色 0 平空；变 2 开空、颜色 2 平多。"""
    tf = "H4"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    bo, bc, so, sc = color_flags(ind_delta_rsi(B), 0.0, 2.0)
    return exp_net(D, B, bo, bc, so, sc, P, c, "mt5_16487_Exp_Delta_RSI", tf, warm=53)


def X15185(D, c):
    """Exp_3LineBreak（H12）：颜色 1→0 开多，0→1 开空；颜色 0 平空，颜色 1 平多。"""
    tf = "H12"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    col = ind_3linebreak(B); p = sh(col)
    with np.errstate(invalid="ignore"):
        bo = (p == 1) & (col == 0); so = (p == 0) & (col == 1)
    return exp_net(D, B, bo, col == 1, so, col == 0, P, c, "mt5_15185_Exp_3LineBreak", tf, warm=8)


def X13547(D, c):
    """Exp_DiNapoliStochastic（H6）：Sto 上穿 Sig（前一根 ≤）开多、Sto > Sig 平空；对称。"""
    tf = "H6"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    s, g = ind_dinapoli(B)
    bo, bc, so, sc = cross_flags(s, g, strict_prev=False)
    return exp_net(D, B, bo, bc, so, sc, P, c, "mt5_13547_Exp_DiNapoliStochastic", tf, warm=12)


def X19343(D, c):
    """Exp_NRTR_ATR_STOP_Tm（H1）：同 18448（买箭头开多平空、卖箭头开空平多；上线非 0 平空、下线非 0 平多），加服务器 23:59 全平。"""
    B = bars(D, H); P = atr(B, 14) / PTS["H1"]; A = atr(B, 20)
    Up, Dn, Up1, Dn1 = nrtr_atr_stop(B["h"], B["l"], np.nan_to_num(A, nan=0.0), 2.0, 21)
    bo = Up1 != 0; so = Dn1 != 0
    return exp_net(D, B, bo, (Dn != 0) | so, so, (Up != 0) | bo, P, c, "mt5_19343_Exp_NRTR_ATR_STOP_Tm", "H1", warm=30,
                   capf=daily_close_capf(D))


def X15792(D, c):
    """Exp_ColorX2MA_Digit（H4）：颜色变 0（取整后上升）开多、颜色 0 平空；变 2 开空、颜色 2 平多。"""
    tf = "H4"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    col = ind_colorx2ma_digit(B, P); p = sh(col)
    with np.errstate(invalid="ignore"):
        up = col == 0; dn = col == 2
        bo = up & (p > 0); so = dn & (p < 2)
    return exp_net(D, B, bo, dn, so, up, P, c, "mt5_15792_Exp_ColorX2MA_Digit", tf, warm=46)


def X21409(D, c):
    """Exp_ColorJFatl_Digit_NN3_MMRec：ColorJFatl_Digit 三套：A=D1（Digit 2，300/1000 点）、B=H8（Digit 2，200/600）、
    C=H3（Digit 1，100/300），各自多空 magic，共 6 本账。"""
    ea = "mt5_21409_Exp_ColorJFatl_Digit_NN3_MMRec"; out = []
    for tf, dg, slp, tpp in (("D1", 2, 300, 1000), ("H8", 2, 200, 600), ("H3", 1, 100, 300)):
        B = tf_bars(D, tf); P = tf_points(D, B, tf)
        cj = ind_jfatl_digit(B, P, 5, -100, 1, dg); pj = sh(cj)
        with np.errstate(invalid="ignore"):
            up = cj == 2; dn = cj == 0
            bo = up & (pj < 2); so = dn & (pj > 0)
        out += exp_duplex(D, B, bo, dn, so, up, P, c, ea, tf, warm=74, slp=slp, tpp=tpp)
    return sorted(out, key=lambda r: r["s"])


def X14384(D, c):
    """Exp_KalmanFilterCandle（H4）：颜色变 2（卡尔曼开 < 收）开多、颜色 2 平空；变 0 开空、颜色 0 平多。"""
    tf = "H4"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    col = ind_kalman_candle(B); p = sh(col)
    with np.errstate(invalid="ignore"):
        up = col == 2; dn = col == 0
        bo = up & (p < 2); so = dn & (p > 0)
    return exp_net(D, B, bo, dn, so, up, P, c, "mt5_14384_Exp_KalmanFilterCandle", tf, warm=30)


def X19666(D, c):
    """Exp_ColorJJRSX_Tm_Plus（H4）：JJRSX 由降转升开多、升平空；对称；持仓满 240 分钟平。"""
    tf = "H4"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    bo, bc, so, sc = slope_flags(ind_jjrsx(B, P), strict_prev=True)
    return exp_net(D, B, bo, bc, so, sc, P, c, "mt5_19666_Exp_ColorJJRSX_Tm_Plus", tf, warm=36, maxhold=240)


FUNCS = [X11247, X21829, X16981, X21013, X15979, X13195, X21361, X13636, X14951, X16408, X22118, X18524, X7810,
         X21610, X21539, X21660, X16487, X15185, X13547, X19343, X15792, X21409, X14384, X19666]
