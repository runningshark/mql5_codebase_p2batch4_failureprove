# -*- coding: utf-8 -*-
"""第 28 批：list_28.json 里能翻成规则的 EA。规则见 rules_28.md，全部 25 个的去留见 triage_28.json。
本批用到的自定义指标都翻在这里：i-Regr（多项式回归通道）、ZigAndZag（Bookkeeper）、ima、RKD，
以及 MQL5 向导的 K 线形态库（ACandlePatterns.mqh / CandlePatterns.mqh 两个版本）。"""
from smooth import *          # 本批没有用到 XMA；先导入 smooth，再导入 eng，让 eng 的 sma/ema 等同名函数生效
from eng import *
import numpy as np
import pandas as pd
from numba import njit


# ---------------- 小工具 ----------------
def stopsP(P, slp, tpp, trp):
    def f(j, d, e):
        p = P[j]
        return (e - d * slp * p) if slp else 0.0, (e + d * tpp * p) if tpp else 0.0, (trp * p) if trp else 0.0
    return f


def at_open(cond):
    """第 j 根开盘时就能判断的条件 → 放到 j−1 位置（在 j 开盘进）。"""
    return np.r_[cond[1:], False]


def srv_hm(t):
    """服务器时间（UTC+2）一天里的分钟数。"""
    return ((np.asarray(t) + SRV) // MIN) % 1440


def rmin(x, n): return pd.Series(x).rolling(n).min().to_numpy()
def rmax(x, n): return pd.Series(x).rolling(n).max().to_numpy()


def run_book2(D, B, ent, exl, exs, stops, mode, coin, ea, tf, maxhold=MAXHOLD_MIN, overlap=False, reent=False):
    """同 eng.run_book，但平多 exl / 平空 exs 是两个独立的布尔数组（同一根可能同时平多和平空）。
    reent=True：信号在 j+1 整根内有效，这根里空仓了（止损止盈出场后）就在那一分钟再进，每个信号最多 1 笔。"""
    o, h, l = D["o"], D["h"], D["l"]; first = B["first"]; nb = len(first); n = len(o); out = []; free_at = 0
    il = np.flatnonzero(exl); isx = np.flatnonzero(exs)
    for j in np.flatnonzero(ent != 0):
        if j + 1 >= nb: break
        s = first[j + 1]; bend = first[j + 2] if j + 2 < nb else n
        if not overlap and s < free_at:
            if not reent or free_at >= bend: continue
            s = free_at
        d = int(ent[j]); arr = il if d > 0 else isx; k = np.searchsorted(arr, j + 1)
        cap = first[arr[k] + 1] if (k < len(arr) and arr[k] + 1 < nb) else n
        cap = min(cap, s + maxhold, n)
        if cap <= s: continue
        sl, tp, trl = stops(j, d, o[s])
        if not (np.isfinite(sl) and np.isfinite(tp) and np.isfinite(trl)): continue
        m, px, why = sim(o, h, l, s, cap, d, o[s], sl, tp, trl, mode, False)
        out.append(rec(D, ea, coin, tf, s, m, d, o[s], px, why)); free_at = m if why == 0 else m + 1
    return out


# =====================================================================================
# 指标 1：i-Regr（mt4 8417_i-Regr.mq4）多项式回归通道
# =====================================================================================
def i_regr(B, degree=3, kstd=2.0, nbars=250):
    """每根 K 线 j 当作「当前 K 线」（shift 0）重算一次：对 Close[0..nbars]（共 nbars+1 根，n=0 为最新）
    用 n 的 degree 次多项式做最小二乘（源码用高斯消元解正规方程，这里用 QR，解相同），
    返回 shift 0 处的 fx=x[1]（多项式在 n=0 的值）、上轨 fx+sq、下轨 fx−sq，sq = kstd·sqrt(Σ残差²/(nbars+1))。
    EA 只用 shift 0 的值；指标把 0..nbars 整段都重画，但更早的点 EA 不读。前 nbars 根为 NaN（源码 Bars<bars 时不算）。"""
    c = B["c"]; N = len(c); w = nbars + 1
    fx = np.full(N, np.nan); sq = np.full(N, np.nan)
    if N < w: return fx, fx.copy(), fx.copy()
    nn = (w - 1) - np.arange(w)                  # 滑窗第 m 个元素（时间正序）对应 n = nbars − m
    X = np.vander(nn / float(nbars), degree + 1, increasing=True)   # 列缩放不改变拟合
    Q, _ = np.linalg.qr(X)
    row0 = Q[w - 1]                               # n=0 那一行（窗口最后一个元素）
    W = np.lib.stride_tricks.sliding_window_view(c, w)
    for a in range(0, len(W), 20000):
        Wc = W[a:a + 20000]
        coef = Wc @ Q
        fit = coef @ Q.T
        rss = ((Wc - fit) ** 2).sum(1)
        fx[w - 1 + a: w - 1 + a + len(Wc)] = coef @ row0
        sq[w - 1 + a: w - 1 + a + len(Wc)] = np.sqrt(rss / w) * kstd
    return fx, fx + sq, fx - sq


# =====================================================================================
# 指标 2：ZigAndZag（Bookkeeper 2006，mt4 8304_ZigAndZag.mq4）
# 每次调用都把最近 240 根全部重算（会重画），所以按「决策时刻」逐次重算：t = 当前（未收盘）K 线的下标，
# 已收盘 K 线 = 0..t−1（shift s ↔ 下标 t−s）；shift 0 只用到它的 Navel（Shift_Zerro），由调用方给出。
# 输出缓冲 4（LimitOrders）、5（BuyOrders）、6（SellOrders）在 shift 0..CountBar 的值。
# =====================================================================================
@njit(cache=False)
def _zaz_eval(o, h, l, c, t, navel0, lp, KO, rminS, rmaxS, rminK, rmaxK, B4, B5, B6):
    CB = 240 - KO
    NB = CB + 8
    SZig = np.zeros(NB); SZag = np.zeros(NB); KZig = np.zeros(NB); KZag = np.zeros(NB)
    for q in range(len(B4)):
        B4[q] = 0.0; B5[q] = 0.0; B6[q] = 0.0
    # ---- The_First_Crusade（Last* 全局变量上次调用残留的值按 −1 处理）
    LSZig = -1.0; LSZag = -1.0; LKZig = -1.0; LKZag = -1.0
    for sh in range(CB, 0, -1):
        i = t - sh
        cur = rminS[i]
        if cur == LSZig:
            cur = 0.0
        else:
            LSZig = cur
            if l[i] - cur > lp:
                cur = 0.0
            else:
                for b in range(1, 4):
                    v = SZig[sh + b]
                    if v != 0 and v > cur: SZig[sh + b] = 0.0
        curz = rmaxS[i]
        if curz == LSZag:
            curz = 0.0
        else:
            LSZag = curz
            if curz - h[i] > lp:
                curz = 0.0
            else:
                for b in range(1, 4):
                    v = SZag[sh + b]
                    if v != 0 and v < curz: SZag[sh + b] = 0.0
        SZig[sh] = cur; SZag[sh] = curz
        ck = rminK[i]
        if ck == LKZig:
            ck = 0.0
        else:
            LKZig = ck
            if l[i] - ck > lp:
                ck = 0.0
            else:
                for b in range(1, 4):
                    v = KZig[sh + b]
                    if v != 0 and v > ck: KZig[sh + b] = 0.0
        ckz = rmaxK[i]
        if ckz == LKZag:
            ckz = 0.0
        else:
            LKZag = ckz
            if ckz - h[i] > lp:
                ckz = 0.0
            else:
                for b in range(1, 4):
                    v = KZag[sh + b]
                    if v != 0 and v < ckz: KZag[sh + b] = 0.0
        KZig[sh] = ck; KZag[sh] = ckz
    # ---- The_Second_Crusade
    LSZag = -1.0; LSZagP = -1; LSZig = -1.0; LSZigP = -1
    LKZag = -1.0; LKZagP = -1; LKZig = -1.0; LKZigP = -1
    for sh in range(CB, 0, -1):
        cz = SZig[sh]; cg = SZag[sh]
        if cz == 0 and cg == 0: continue
        if cg != 0:
            if LSZag > 0:
                if LSZag < cg: SZag[LSZagP] = 0.0
                else: SZag[sh] = 0.0
            if LSZag < cg or LSZag < 0:
                LSZag = cg; LSZagP = sh
            LSZig = -1.0
        if cz != 0:
            if LSZig > 0:
                if LSZig > cz: SZig[LSZigP] = 0.0
                else: SZig[sh] = 0.0
            if cz < LSZig or LSZig < 0:
                LSZig = cz; LSZigP = sh
            LSZag = -1.0
        kz = KZig[sh]; kg = KZag[sh]
        if kz == 0 and kg == 0: continue
        if kg != 0:
            if LKZag > 0:
                if LKZag < kg: KZag[LKZagP] = 0.0
                else: KZag[sh] = 0.0
            if LKZag < kg or LKZag < 0:
                LKZag = kg; LKZagP = sh
            LKZig = -1.0
        if kz != 0:
            if LKZig > 0:
                if LKZig > cz: KZig[LKZigP] = 0.0      # 源码笔误：这里比的是 CurSlalomZig，照抄
                else: KZig[sh] = 0.0
            if kz < LKZig or LKZig < 0:
                LKZig = kz; LKZigP = sh
            LKZag = -1.0
    # ---- The_Third_Crusade + Shift_Zerro
    first = True; TrendUp = False; LastZZ = 0          # 0 None, 1 Zig, 2 Zag
    LSZag = -1.0; LSZagP = -1; LSZig = -1.0; LSZigP = -1
    SetBuy = False; SetLim = False; SetSell = False
    for sh in range(CB, -1, -1):
        if sh > 0:
            i = t - sh
            B4[sh] = 0.0; B5[sh] = 0.0; B6[sh] = 0.0
            navel = (5 * c[i] + 2 * o[i] + h[i] + l[i]) / 9.0
            if KZig[sh] != 0:
                TrendUp = True; first = False
            if KZag[sh] != 0:
                TrendUp = False; first = False
            if SZig[sh] != 0:
                LastZZ = 1; LSZig = navel; SetBuy = False; SetLim = False; SetSell = False
            if SZag[sh] != 0:
                LastZZ = 2; LSZag = navel; SetBuy = False; SetLim = False; SetSell = False
            run = (SZig[sh] == 0 and SZag[sh] == 0 and not first)
        else:
            navel = navel0; run = True
        if not run: continue
        # ---- Slalom_With_A_Scalpel
        if LastZZ == 1:
            if TrendUp:
                if navel - LSZig >= lp and not SetBuy:
                    SetBuy = True; B5[sh] = l[t - sh - 1]; LSZigP = sh
                if navel <= LSZig and SetBuy:
                    SetBuy = False
                    if LSZigP >= 0: B5[LSZigP] = 0.0
                    LSZigP = -1
            else:
                if navel > LSZig and not SetLim:
                    SetLim = True; B4[sh] = navel; LSZigP = sh
                if navel <= LSZig and SetLim:
                    SetLim = False
                    if LSZigP >= 0: B4[LSZigP] = 0.0
                    LSZigP = -1
        if LastZZ == 2:
            if not TrendUp:
                if LSZag - navel >= lp and not SetSell:
                    SetSell = True; B6[sh] = h[t - sh - 1]; LSZagP = sh
                if navel >= LSZag and SetSell:
                    SetSell = False
                    if LSZagP >= 0: B6[LSZagP] = 0.0
                    LSZagP = -1
            else:
                if LSZag > navel and not SetLim:
                    SetLim = True; B4[sh] = navel; LSZagP = sh
                if navel >= LSZag and SetLim:
                    SetLim = False
                    if LSZagP >= 0: B4[LSZagP] = 0.0
                    LSZagP = -1


@njit(cache=False)
def _zaz_series(o, h, l, c, ts, navel0, lp, KO, SLM, shift_out):
    """对每个决策时刻 ts[q]（当前 K 线下标）重算一次 ZigAndZag，返回缓冲 4/5/6 在 shift_out 处的值。"""
    n = len(c); nq = len(ts)
    rminS = np.full(n, np.nan); rmaxS = np.full(n, np.nan); rminK = np.full(n, np.nan); rmaxK = np.full(n, np.nan)
    for i in range(n):
        if i >= SLM - 1:
            a = l[i]; b = h[i]
            for k in range(1, SLM):
                if l[i - k] < a: a = l[i - k]
                if h[i - k] > b: b = h[i - k]
            rminS[i] = a; rmaxS[i] = b
        if i >= KO - 1:
            a = l[i]; b = h[i]
            for k in range(1, KO):
                if l[i - k] < a: a = l[i - k]
                if h[i - k] > b: b = h[i - k]
            rminK[i] = a; rmaxK[i] = b
    CB = 240 - KO
    B4 = np.zeros(CB + 8); B5 = np.zeros(CB + 8); B6 = np.zeros(CB + 8)
    r4 = np.zeros(nq); r5 = np.zeros(nq); r6 = np.zeros(nq)
    for q in range(nq):
        t = ts[q]
        if t < 241 or not np.isfinite(lp[q]): continue
        _zaz_eval(o, h, l, c, t, navel0[q], lp[q], KO, rminS, rmaxS, rminK, rmaxK, B4, B5, B6)
        r4[q] = B4[shift_out]; r5[q] = B5[shift_out]; r6[q] = B6[shift_out]
    return r4, r5, r6


def zigandzag(B, ts, navel0, lp, KO=55, SLM=17, shift_out=1):
    """ZigAndZag（Bookkeeper）在每个决策时刻 ts（当前未收盘 K 线在 B 里的下标）的缓冲 4/5/6 的第 shift_out 根。
    navel0：当前 K 线的 Navel=(5C+2O+H+L)/9（按决策时刻已知的部分 K 线算）；lp：LimitPoints（=点差）。"""
    return _zaz_series(B["o"], B["h"], B["l"], B["c"], np.asarray(ts, np.int64), np.asarray(navel0, float),
                       np.asarray(lp, float), KO, SLM, shift_out)


# =====================================================================================
# 指标 3：ima（mt5 149_ima.mq5）  ima = price/SMA(price, n) − 1
# 指标 4：RKD（mt5 126_rkd.mq5）  RSV = (C − LL)/(HH − LL)·100；K = SMA_M1(RSV)；D = SMA_M2(K)
# =====================================================================================
def ima_ind(x, n=5):
    return x / sma(x, n) - 1


def rkd_ind(B, KDPeriod=30, M1=3, M2=6):
    """RSV 用含当根在内的 KDPeriod 根最高/最低（源码 Highest/Lowest 从 i 往回数 range 根）；
    Dsma 是递推的简单均线（首值 = 前 M 根平均），等于滚动 SMA。K 的前 M1−1 根源码置 0，这里让 D 在 K 有效后再开始。"""
    hh = rmax(B["h"], KDPeriod); ll = rmin(B["l"], KDPeriod)
    with np.errstate(invalid="ignore", divide="ignore"):
        rsv = (B["c"] - ll) / (hh - ll) * 100
    K = sma(rsv, M1); Dd = sma(K, M2)
    return rsv, K, Dd


# =====================================================================================
# 指标 5：MQL5 向导 K 线形态库。v="A"：ACandlePatterns.mqh（301/314/288 用，2011.11.10）；
# v="B"：CandlePatterns.mqh（327 用）。两版差别：乌云盖顶的趋势条件 CloseAvg(1)/CloseAvg(2)；
# 刺透形态 A 版写成 Close(2)>Close(1)（源码笔误，照抄），B 版 Close(1)>Close(2)；吊颈线 A 版括号错位
# （MathMin(Open1, Close1>H1−(H1−L1)/3) 实际等于「收盘在上 1/3」），B 版是实体在上 1/3。
# 第 j 根 = shift 1（向导 EA Expert_EveryTick=false，在新 K 线开盘用已收盘的 1、2、3 根）。
# =====================================================================================
def candle_patterns(B, ma_period, v="A"):
    O, Hh, L, C = B["o"], B["h"], B["l"], B["c"]
    def s(x, k): return sh(x, k - 1) if k > 1 else x          # shift k（k≥1）在第 j 根的值
    o1, o2, o3 = s(O, 1), s(O, 2), s(O, 3); c1, c2, c3 = s(C, 1), s(C, 2), s(C, 3)
    h1, h2 = s(Hh, 1), s(Hh, 2); l1, l2 = s(L, 1), s(L, 2)
    body = np.abs(O - C); ab = sma(body, ma_period); ab1 = ab; ab2 = sh(ab, 1)
    ma = sma(C, ma_period); ca1 = ma; ca2 = sh(ma, 1)
    mp1, mp2, mp3 = (h1 + l1) / 2, (h2 + l2) / 2, s((Hh + L) / 2, 3)
    moc2, moc3 = (o2 + c2) / 2, (o3 + c3) / 2
    with np.errstate(invalid="ignore"):
        P = {}
        P["3bc"] = (o3 - c3 > ab1) & (o2 - c2 > ab1) & (o1 - c1 > ab1) & (mp2 < mp3) & (mp1 < mp2)
        P["3ws"] = (c3 - o3 > ab1) & (c2 - o2 > ab1) & (c1 - o1 > ab1) & (mp2 > mp3) & (mp1 > mp2)
        P["dcc"] = (c2 - o2 > ab1) & (c1 < c2) & (c1 > o2) & (moc2 > (ca1 if v == "A" else ca2)) & (o1 > h2)
        P["pl"] = (c1 - o1 > ab1) & (o2 - c2 > ab1) & ((c2 > c1) if v == "A" else (c1 > c2)) & (c1 < o2) & (moc2 < ca2) & (o1 < l2)
        P["mdoji"] = (o3 - c3 > ab1) & (ab2 < ab1 * 0.1) & (c2 < c3) & (o2 < o3) & (o1 > c2) & (c1 > c2)
        P["edoji"] = (c3 - o3 > ab1) & (ab2 < ab1 * 0.1) & (c2 > c3) & (o2 > o3) & (o1 < c2) & (c1 < c2)
        P["bear_eng"] = (o2 < c2) & (o1 - c1 > ab1) & (c1 < o2) & (moc2 > ca2) & (o1 > c2)
        P["bull_eng"] = (o2 > c2) & (c1 - o1 > ab1) & (c1 > o2) & (moc2 < ca2) & (o1 < c2)
        P["estar"] = (c3 - o3 > ab1) & (np.abs(c2 - o2) < ab1 * 0.5) & (c2 > c3) & (o2 > o3) & (c1 < moc3)
        P["mstar"] = (o3 - c3 > ab1) & (np.abs(c2 - o2) < ab1 * 0.5) & (c2 < c3) & (o2 < o3) & (c1 > moc3)
        up3 = h1 - (h1 - l1) / 3.0
        P["hammer"] = (mp1 < ca2) & (np.minimum(o1, c1) > up3) & (c1 < c2) & (o1 < o2)
        if v == "A":
            # MathMin(Open(1), bool) 非零 ⇔ bool 为真（开盘价 > 0）
            P["hanging"] = (mp1 > ca2) & (c1 > up3) & (c1 > c2) & (o1 > o2)
        else:
            P["hanging"] = (mp1 > ca2) & (np.minimum(o1, c1) > up3) & (c1 > c2) & (o1 > o2)
        P["bear_har"] = (c1 < o1) & (c2 - o2 > ab1) & (c1 > o2) & (o1 < c2) & (mp2 > ca2)
        P["bull_har"] = (c1 > o1) & (o2 - c2 > ab1) & (c1 < o2) & (o1 > c2) & (mp2 < ca2)
        P["bear_ml"] = (c2 - o2 > ab1) & (o1 - c1 > ab1) & (np.abs(c1 - c2) < 0.1 * ab1)
        P["bull_ml"] = (o2 - c2 > ab1) & (c1 - o1 > ab1) & (np.abs(c1 - c2) < 0.1 * ab1)
    P["all_bull"] = P["3ws"] | P["pl"] | P["mdoji"] | P["bull_eng"] | P["bull_har"] | P["mstar"] | P["bull_ml"]
    P["all_bear"] = P["3bc"] | P["dcc"] | P["edoji"] | P["bear_eng"] | P["bear_har"] | P["estar"] | P["bear_ml"]
    return P


def wizard_book(D, B, L, S, thr_open, thr_close, P, slp, tpp, c, ea, warm=60):
    """CExpertSignal：direction = 权重1 ×(Long − Short)（主信号自身 0 票不计数）。
    direction ≥ 开仓阈值 → 开多；−direction ≥ 开仓阈值 → 开空；−direction ≥ 平仓阈值 → 平多；direction ≥ 平仓阈值 → 平空。
    反手 = 平仓与开仓同时成立（下一根开盘先平后开）。止损止盈 = StopLevel/TakeLevel × adjusted_point（4 位点）。"""
    dr = (np.asarray(L, float) - np.asarray(S, float))
    ent = np.where(dr >= thr_open, 1, np.where(-dr >= thr_open, -1, 0)); ent[:warm] = 0
    ex = np.where(-dr >= thr_close, 1, np.where(dr >= thr_close, -1, 0))
    return run_book(D, B, ent, ex, stopsP(P, slp, tpp, 0), 0, c, ea, "H1")


def cross_up(x, lev): return (x > lev) & (sh(x) < lev)
def cross_dn(x, lev): return (x < lev) & (sh(x) > lev)


# =====================================================================================
# 各 EA
# =====================================================================================
def X8417(D, c):
    """e-Regr（mt4 8417，H1）：i-Regr(3, 1.0, 250) 回归通道。最低价碰下轨买、最高价碰上轨卖，价格回到中线平仓。"""
    B = bars(D, H); P = atr(B, 14) / PTS["H1"]; n = len(B["c"])
    M, U, Lb = i_regr(B, 3, 1.0, 250)
    with np.errstate(invalid="ignore"):
        buy = B["l"] <= Lb; sell = (B["h"] >= U) & ~buy
        exl = B["c"] >= M; exs = B["c"] <= M
    # 交易时间 3:00–21:20（服务器时间），按进场那一刻（j+1 开盘）判断
    tn = np.r_[B["t"][1:], B["t"][-1] + H]; hm = srv_hm(tn); ok_t = (hm >= 180) & (hm < 21 * 60 + 20)
    # 昨天（按 j+1 所在服务器日）日线振幅 > 150 点 → 交易时间内全部平仓且不开仓
    Dd = bars(D, DAY, SRV); rng = Dd["h"] - Dd["l"]
    di = np.searchsorted(Dd["t"], tn, "right") - 1          # j+1 所在日线
    yr = np.where(di >= 1, rng[np.clip(di - 1, 0, None)], np.nan)
    with np.errstate(invalid="ignore"):
        big = ok_t & (yr > 150 * P)
    ent = np.where(buy, 1, np.where(sell, -1, 0)); ent[~ok_t | big] = 0; ent[:260] = 0
    exl = exl | big; exs = exs | big
    return run_book2(D, B, ent, exl, exs, lambda j, d, e: (0.0, 0.0, 0.0), 0, c, "mt4_8417_e-Regr", "H1")


def _day_partial(D, B):
    """每根 H1 开盘第一笔报价时，当天（服务器日）日线 K 线的部分 O/H/L/C，以及它在日线数组里的下标。"""
    Dd = bars(D, DAY, SRV); dfirst = Dd["first"]; first = B["first"]
    di = np.searchsorted(dfirst, first, "right") - 1
    dayid = np.searchsorted(dfirst, np.arange(len(D["o"])), "right") - 1
    runh = pd.Series(D["h"]).groupby(dayid).cummax().to_numpy(); runl = pd.Series(D["l"]).groupby(dayid).cummin().to_numpy()
    m = first; px = D["o"][m]; same = (m - 1 >= dfirst[di])
    hp = np.where(same, np.maximum(runh[np.maximum(m - 1, 0)], px), px)
    lpx = np.where(same, np.minimum(runl[np.maximum(m - 1, 0)], px), px)
    op = D["o"][dfirst[di]]
    return Dd, di, (5 * px + 2 * op + hp + lpx) / 9.0


def X8304(D, c):
    """ZigAndZag_V2（mt4 8304，图表 H1 → 信号看 D1 的 ZigAndZag(55,17) 第 1 根买卖箭头），每天最多开一次，反向箭头平仓/反手。"""
    B = bars(D, H); P = atr(B, 14) / PTS["H1"]; nb = len(B["c"]); o = D["o"]; first = B["first"]; n = len(o)
    Dd, di, nav0 = _day_partial(D, B)
    lp = 2.0 * sh(P, 1)                                        # LimitPoints = Ask−Bid，按 2 点点差
    b4, b5, b6 = zigandzag(Dd, di, nav0, lp, 55, 17, 1)
    buy = b5 != 0; sell = b6 != 0
    hr0 = srv_hm(B["t"]) < 10                                  # 服务器 0:00–0:09 的新 H1 K 线 → newday
    out = []; pos = 0; s0 = 0; newday = True
    def close(m, why=0):
        out.append(rec(D, "mt4_8304_ZigAndZag_V2", c, "H1", s0, m, pos, o[s0], o[m], why))
    for k in range(nb):
        m = first[k]
        if pos != 0 and m > s0 + MAXHOLD_MIN:
            close(s0 + MAXHOLD_MIN); pos = 0
        if hr0[k]: newday = True
        bk, sk = buy[k], sell[k]
        if not (bk or sk): continue
        if pos == 0:
            if newday:
                d = -1 if sk else 1                            # 两个箭头同时有：先开多再开空，平仓循环删掉多单，剩空单
                pos = d; s0 = m; newday = False
        elif pos == 1:
            if sk:
                close(m); pos = 0
                if newday: pos = -1; s0 = m; newday = False    # 先开空、再平多 = 反手
            elif bk and newday: newday = False                 # 源码这里会同向加仓（Autolot 递增），单仓近似：不加
        else:
            if bk:
                close(m); pos = 0
                if newday: pos = 1; s0 = m; newday = False
            elif sk and newday: newday = False
    if pos != 0: close(min(s0 + MAXHOLD_MIN, n - 1))
    return out


def X8211(D, c):
    """ZigAndZag_trader（mt4 8211，H1）：ZigAndZag(55,17) 第 3 根出现买/卖箭头 → 空仓时开；限价箭头（缓冲 4）→ 平仓标志（不清零，等到有单就平）。"""
    B = bars(D, H); P = atr(B, 14) / PTS["H1"]; nb = len(B["c"]); o = D["o"]; first = B["first"]; n = len(o)
    ts = np.arange(nb); nav0 = B["o"]                         # 新 K 线第一笔：O=H=L=C=开盘价
    lp = 2.0 * sh(P, 1)
    b4, b5, b6 = zigandzag(B, ts, nav0, lp, 55, 17, 3)
    out = []; pos = 0; s0 = 0; cflag = False
    for k in range(nb):
        m = first[k]
        if pos != 0 and m > s0 + MAXHOLD_MIN:
            out.append(rec(D, "mt4_8211_ZigAndZag_trader", c, "H1", s0, s0 + MAXHOLD_MIN, pos, o[s0], o[s0 + MAXHOLD_MIN], 0)); pos = 0
        if b4[k] != 0: cflag = True
        if pos == 0 and b5[k] != 0:
            pos = 1; s0 = m
        if pos == 0 and b6[k] != 0:
            pos = -1; s0 = m
        if cflag and pos != 0:
            out.append(rec(D, "mt4_8211_ZigAndZag_trader", c, "H1", s0, m, pos, o[s0], o[m], 0)); pos = 0; cflag = False
    if pos != 0:
        m = min(s0 + MAXHOLD_MIN, n - 1); out.append(rec(D, "mt4_8211_ZigAndZag_trader", c, "H1", s0, m, pos, o[s0], o[m], 0))
    return out


def X261(D, c):
    """Crossover_2EMA（mt5 261，向导老版 CSignalCrossEMA，H1）：EMA12/EMA24 交叉反手，无止损止盈。"""
    B = bars(D, H); f, s = ema(B["c"], 12), ema(B["c"], 24); st = f - s
    up = (sh(st) < 0) & (st > 0); dn = (sh(st) > 0) & (st < 0)
    ent = np.where(up, 1, np.where(dn, -1, 0)); ent[:50] = 0
    ex = np.where(dn, 1, np.where(up, -1, 0))
    return run_book(D, B, ent, ex, lambda j, d, e: (0.0, 0.0, 0.0), 0, c, "mt5_261_Crossover2EMA", "H1")


def X262(D, c):
    """TestMACD（mt5 262，向导老版 CSignalMACD，H1）：MACD(12,24,9) 主线穿信号线（刚穿过 1 根）反手，止损 90 止盈 110 点。"""
    B = bars(D, H); P = atr(B, 14) / PTS["H1"]; m, s = macd(B["c"], 12, 24, 9); st = m - s
    with np.errstate(invalid="ignore"):
        up = (st > 0) & (sh(st) < 0); dn = (st < 0) & (sh(st) > 0)
    ent = np.where(up, 1, np.where(dn, -1, 0)); ent[:60] = 0
    ex = np.where(dn, 1, np.where(up, -1, 0))
    return run_book(D, B, ent, ex, stopsP(P, 90, 110, 0), 0, c, "mt5_262_TestMACD", "H1")


def X149(D, c):
    """ima expert（mt5 149，H1）：ima = 价/SMA5 − 1；新 K 线开盘、空仓时 k1=(ima0−ima1)/|ima1| ≥ 0.5 买，≤ −0.5 卖。
    ima0 用新 K 线第一笔（收盘=开盘）。移动止损 5 点，亏损 100 点平仓。"""
    B = bars(D, H); P = atr(B, 14) / PTS["H1"]; C = B["c"]; O = B["o"]
    ima1 = ima_ind(C, 5)                                     # 第 j 根（已收盘）
    ma0 = (O + pd.Series(C).rolling(4).sum().shift(1).to_numpy()) / 5   # 第 j 根开盘时的 SMA5（当根收盘价=开盘价）
    ima0 = O / ma0 - 1
    with np.errstate(invalid="ignore", divide="ignore"):
        k1 = (ima0 - sh(ima1)) / np.abs(sh(ima1))
        cb = k1 >= 0.5; cs = k1 <= -0.5
    ent = at_open(np.where(cb, 1, np.where(cs, -1, 0))); ent[:20] = 0
    return run_book(D, B, ent, np.zeros(len(C), int), stopsP(P, 100, 0, 5), 1, c, "mt5_149_ima", "H1")


def X301(D, c):
    """Expert_AMS_ES_Stoch（mt5 301，H1）：启明星/黄昏之星 + Stoch(12,8,29) 信号线；向导投票 开 40 / 平 20，无止损止盈。"""
    B = bars(D, H); P = atr(B, 14) / PTS["H1"]; pt = candle_patterns(B, 4, "A")
    _, sg = stoch(B, 12, 8, 29)
    with np.errstate(invalid="ignore"):
        L = np.where(pt["mstar"] & (sg < 30), 80, 0); L = np.where(cross_up(sg, 20) | cross_up(sg, 80), 40, L)
        S = np.where(pt["estar"] & (sg > 70), 80, 0); S = np.where(cross_dn(sg, 80) | cross_dn(sg, 20), 40, S)
    return wizard_book(D, B, L, S, 40, 20, P, 0, 0, c, "mt5_301_MS_ES_Stoch", warm=80)


def X327(D, c):
    """Expert_CP_Stoch（mt5 327，H1）：全部看涨/看跌形态 或 Stoch(33,37,30) 信号线穿 20/80 → 40 票；开 10 / 平 10，止损止盈各 50 点。"""
    B = bars(D, H); P = atr(B, 14) / PTS["H1"]; pt = candle_patterns(B, 25, "B")
    _, sg = stoch(B, 33, 37, 30)
    with np.errstate(invalid="ignore"):
        L = np.where(pt["all_bull"] & (sg < 30), 70, 0)
        L = np.where(pt["all_bull"] | cross_up(sg, 20) | cross_up(sg, 80), 40, L)
        S = np.where(pt["all_bear"] & (sg > 70), 70, 0)
        S = np.where(pt["all_bear"] | cross_dn(sg, 80) | cross_dn(sg, 20), 40, S)
    return wizard_book(D, B, L, S, 10, 10, P, 50, 50, c, "mt5_327_CP_Stoch", warm=120)


def X314(D, c):
    """Expert_AH_HM_Stoch（mt5 314，H1）：锤头/上吊线 + Stoch(15,49,25) 信号线；开 40 / 平 20，无止损止盈。"""
    B = bars(D, H); P = atr(B, 14) / PTS["H1"]; pt = candle_patterns(B, 15, "A")
    _, sg = stoch(B, 15, 49, 25)
    with np.errstate(invalid="ignore"):
        L = np.where(pt["hammer"] & (sg < 30), 80, 0); L = np.where(cross_up(sg, 20) | cross_up(sg, 80), 40, L)
        S = np.where(pt["hanging"] & (sg > 70), 80, 0); S = np.where(cross_dn(sg, 80) | cross_dn(sg, 20), 40, S)
    return wizard_book(D, B, L, S, 40, 20, P, 0, 0, c, "mt5_314_H_HM_Stoch", warm=120)


def X288(D, c):
    """Expert_ABC_WS_RSI（mt5 288，H1）：三白兵/三乌鸦 + RSI(37)；开 40 / 平 20，无止损止盈。"""
    B = bars(D, H); P = atr(B, 14) / PTS["H1"]; pt = candle_patterns(B, 51, "A")
    r = rsi(B["c"], 37)
    with np.errstate(invalid="ignore"):
        L = np.where(pt["3ws"] & (r < 40), 80, 0); L = np.where(cross_up(r, 30) | cross_up(r, 70), 40, L)
        S = np.where(pt["3bc"] & (r > 60), 80, 0); S = np.where(cross_dn(r, 70) | cross_dn(r, 30), 40, S)
    return wizard_book(D, B, L, S, 40, 20, P, 0, 0, c, "mt5_288_3BC_3WS_RSI", warm=120)


def X126(D, c):
    """autoRKD EA（mt5 126，H1）：RKD(30,3,6) 的 K 上穿 D（shift2 下、shift1 上）→ 买，下穿 → 卖；
    持仓时反向交叉先平再开（同一根内）；止损 31 止盈 50 点（源码 Digits=5 时 ×10，>100 才设）。"""
    B = bars(D, H); P = atr(B, 14) / PTS["H1"]; _, K, Dd = rkd_ind(B, 30, 3, 6)
    with np.errstate(invalid="ignore"):
        up = (K > Dd) & (sh(K) < sh(Dd)); dn = (K < Dd) & (sh(K) > sh(Dd))
    ent = np.where(up, 1, np.where(dn, -1, 0)); ent[:50] = 0
    return run_book2(D, B, ent, dn, up, stopsP(P, 31, 50, 0), 0, c, "mt5_126_autoRKD", "H1", reent=True)


FUNCS = [X8417, X8304, X8211, X261, X262, X149, X301, X327, X314, X288, X126]
