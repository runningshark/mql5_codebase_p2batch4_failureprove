# -*- coding: utf-8 -*-
"""
smooth.py -- SmoothAlgorithms.mqh (Nikolay Kositsin, "MQL5 Version 25 January, 2015 Final",
#property version "3.24") 的 Python/numba 逐行翻译。

用途：翻译 MQL5 代码库里 Exp_ 系列 EA 所依赖的自定义指标时，替代 CXMA / CJJMA / CT3 ... 等类。

------------------------------------------------------------------------------------------
调用约定
------------------------------------------------------------------------------------------
* 输入 x：numpy 一维数组，时间从旧到新（相当于 MQL 指标 OnCalculate 里 set=false、
  bar 从 0 递增到 rates_total-1 的那种写法；Exp_ 系列指标几乎都是这么调用的）。
* begin：MQL 各 *Series(begin, ...) 的第一个参数（"可信数据起点"）。默认取 x 中第一个
  有限值的下标；指标里常见 begin=0 或 begin=min_rates_ 之类，需要时显式传。
* 返回同长度 float64 数组；MQL 返回 EMPTY_VALUE 的位置在这里是 NaN。
* 一次性全量计算（等价于 prev_calculated=0、rates_total=len(x) 的一次 OnCalculate）。
  源码里 BarCheck4/BarCheck5 的"保存/恢复状态"只在最后一根(未完成)K线计算之后才起作用，
  不影响任何一根K线的输出值，所以这里不实现；在 MT5 里收盘后的K线值与这里的全量值一致
  （前提：最后一根K线以收盘价重算一次——MT5 新K线出现时指标会用 prev_calculated-1 重算上一根）。

------------------------------------------------------------------------------------------
方法 <-> 源码函数对照
------------------------------------------------------------------------------------------
xma(method, x, length, phase=15)   CXMA::XMASeries（第3027行）的分派：
  0 MODE_SMA_   -> sma(x, length)                     CMoving_Average::SMASeries   (1127)
  1 MODE_EMA_   -> ema(x, length)                     CMoving_Average::EMASeries   (1193)
  2 MODE_SMMA_  -> smma(x, length)                    CMoving_Average::SMMASeries  (1243)
  3 MODE_LWMA_  -> lwma(x, length)                    CMoving_Average::LWMASeries  (1308)
  4 MODE_JJMA   -> jjma(x, length, phase)             CJJMA::JJMASeries (1458) + JJMAInit (1898)，Din=0
  5 MODE_JurX   -> jurx(x, length)                    CJurX::JurXSeries (2153) + JurXInit (2221)，Din=0
  6 MODE_ParMA  -> parma(x, length)                   CParMA::ParMASeries (2260) + ParMAInit (2350)
  7 MODE_T3     -> t3(x, length, curvature=phase)     CT3::T3Series (2042) + T3Init (2111)，Din=0
  8 MODE_VIDYA  -> vidya(x, cmo_length=phase, ema_length=length)
                                                      CCMO::VIDYASeries (2470) 内调 CCMO::CMOSeries (2377)
  9 MODE_AMA    -> ama(x, length, fast=2, slow=phase, rate=2.0)
                                                      CAMA::AMASeries (2519)
  注意 XMASeries 把同一个 Phase 参数对不同方法当作不同东西用：
    JJMA: 相位 -100..+100（超出时 JJMAInit 里 >100 当 2.5、<-100 当 0.5，即等价于夹到 ±100）
    T3  : Curvature（b = Phase/100，常用 70~ 之类）
    VIDYA: CMO 周期（Length 是 EMA 周期）
    AMA : 慢速 EMA 周期（快速固定 2，Rate 固定 2.0）
    SMA/EMA/SMMA/LWMA/JurX/ParMA: 忽略 Phase
  XMASeries 本身不对 Length/Phase 做任何修正；Length<1 的修正在各 *Series 内部(LengthCheck→1)，
  且有几处是"先用原始 Length 算数组大小、再修正 Length"，这里照搬（只影响 Length<1 的情形）。

其它直接被指标使用的类（不经 XMA）：
  cmo(x, length)                    CCMO::CMOSeries （返回 |CMO|，0..1，不是 ±100 的 CMO）
  momentum(x, length)               CMomentum::MomentumSeries   = x[t]-x[t-L]
  nmomentum(x, length)              CnMomentum::nMomentumSeries = (x[t]-x[t-L])/x[t-L]
  roc(x, length)                    CROC::ROCSeries             = 100*x[t]/x[t-L]   （源码就是这样，没有 -100）
  stddev(x, mov, length, deviation) CStdDeviation::StdDevSeries = deviation*sqrt(Σ(x-mov[t])²/L)
  fatl / satl / rftl / rstl (x)     CFATL/CSATL/CRFTL/CRSTL::*Series（39/65/44/99 抽头 FIR，系数照抄）
  price_series(applied_price, o, h, l, c)  PriceSeries()（第592行，1..12 种价格）
  get_start_bars(method, length, phase)    GetStartBars()（第535行）

------------------------------------------------------------------------------------------
与源码的差异 / 近似
------------------------------------------------------------------------------------------
* 没有近似公式：所有递推均按源码逐行实现（JJMA 的 128 格排序缓冲、二分查找、带"悬空 else"的
  m_Sum2 增减分支都按 C/MQL 语法——else 跟最近的 if——照搬）。
* Din（逐根允许改 Length/Phase）未实现：XMASeries 固定传 Din=0；直接调 JJMA/T3/JurX 的指标
  若传 Din!=0 但参数不变，结果相同。
* 除零：源码在以下情形会除零（MT5 运行时会报 "zero divide" 并停掉指标）：
    SMMA Length=1（(sum-series)/(Length-1)）、ParMA Length=1 或 2（正规方程奇异）。
  这里不报错，按 IEEE 得到 NaN/inf，调用方应避免这些参数。
* ParMA 的 m_sum_x..m_sum_x4 在源码里是 int（32 位），Length>100 时 Σi⁴ 溢出；这里按 32 位回绕模拟，
  结果与 MT5 一样是"错的"。Length<=100 无影响。
* 未初始化的类成员（如 CCMO::m_series1 首次使用、环形数组未写过的格子）按 0 处理；
  按源码逻辑这些值不会进入任何输出。
* VIDYA 的 phase(CMO周期)<1 时，VIDYASeries 用未修正的周期、CMOSeries 用修正后的 1，
  两者初始化K线错开一根，源码会把 EMPTY_VALUE(DBL_MAX) 当数参与运算得到垃圾值；这里同样照搬
  （内部用 DBL_MAX 表示 EMPTY_VALUE，只把恰好等于 DBL_MAX 的输出转成 NaN）。
* 输入中间出现 NaN 会照常进入递推并向后传播（MQL 里不会有 NaN 输入，除非上游返回 EMPTY_VALUE）。
"""
import numpy as np
from numba import njit

EMPTY_VALUE = np.finfo(np.float64).max  # DBL_MAX, MQL5 的 EMPTY_VALUE

MODE_SMA_, MODE_EMA_, MODE_SMMA_, MODE_LWMA_, MODE_JJMA, MODE_JurX, MODE_ParMA, MODE_T3, MODE_VIDYA, MODE_AMA = range(10)
METHOD_NAMES = ["SMA", "EMA", "SMMA", "LWMA", "JJMA", "JurX", "ParMA", "T3", "VIDYA", "AMA"]
_NAME2ID = {n.upper(): i for i, n in enumerate(METHOD_NAMES)}
for _i, _n in enumerate(["MODE_SMA_", "MODE_EMA_", "MODE_SMMA_", "MODE_LWMA_", "MODE_JJMA", "MODE_JURX",
                         "MODE_PARMA", "MODE_T3", "MODE_VIDYA", "MODE_AMA"]):
    _NAME2ID[_n] = _i


# ======================================================================================
# CMovSeriesTools 工具（第3274-3413行）
# ======================================================================================
@njit(cache=False)
def _zero_pos(count, length):
    """Recount_ArrayZeroPos 的移位部分（set=false, prev_calculated=0 => 每根都移位）。"""
    count -= 1
    if count < 0:
        count = length - 1
    return count


@njit(cache=False)
def _arr_num(count, length, number):
    """Recount_ArrayNumber"""
    a = number + count
    if a > length - 1:
        a -= length
    return a


@njit(cache=False)
def _bc1(begin, bar):           # BarCheck1, set=false
    return bar < begin


@njit(cache=False)
def _bc2(begin, bar, length):   # BarCheck2
    return bar == begin + length - 1


@njit(cache=False)
def _bc3(begin, bar, length):   # BarCheck3
    return bar < begin + length - 1


@njit(cache=False)
def _wrap32(v):
    return ((v + 2147483648) & 0xFFFFFFFF) - 2147483648


# ======================================================================================
# CMoving_Average
# ======================================================================================
@njit(cache=False)
def _sma_k(x, begin, Length):
    n = x.shape[0]
    out = np.full(n, EMPTY_VALUE)
    if Length < 1:
        Length = 1                      # LengthCheck
    arr = np.zeros(Length + 1)          # SeriesArrayResize -> Length+1
    count = 0
    s = 0.0
    for bar in range(n):
        if _bc1(begin, bar):
            continue
        series = x[bar]
        count = _zero_pos(count, Length)
        arr[count] = series
        if _bc2(begin, bar, Length):
            s = 0.0
            for iii in range(1, Length):
                s += arr[_arr_num(count, Length, iii)]
        elif _bc3(begin, bar, Length):
            continue
        s += series
        out[bar] = s / Length
        s -= arr[_arr_num(count, Length, Length - 1)]
    return out


@njit(cache=False)
def _ema_k(x, begin, Length):
    n = x.shape[0]
    out = np.full(n, EMPTY_VALUE)
    if Length < 1:
        Length = 1.0
    pr = 0.0
    mv = 0.0
    for bar in range(n):
        if _bc1(begin, bar):
            continue
        series = x[bar]
        if bar == begin:
            pr = 2.0 / (Length + 1.0)
            mv = series
        mv = series * pr + mv * (1 - pr)
        out[bar] = mv
    return out


@njit(cache=False)
def _smma_k(x, begin, Length):
    n = x.shape[0]
    out = np.full(n, EMPTY_VALUE)
    if Length < 1:
        Length = 1
    arr = np.zeros(Length + 1)
    count = 0
    s = 0.0
    mv = 0.0
    for bar in range(n):
        if _bc1(begin, bar):
            continue
        series = x[bar]
        count = _zero_pos(count, Length)
        arr[count] = series
        if _bc2(begin, bar, Length):
            s = 0.0
            for iii in range(Length):      # 源码直接按物理下标 0..Length-1 求和（= 全部 Length 个值）
                s += arr[iii]
            mv = (s - series) / (Length - 1) if Length > 1 else np.nan  # Length=1: 源码 0/0
        elif _bc3(begin, bar, Length):
            continue
        s = mv * (Length - 1) + series
        mv = s / Length
        out[bar] = mv
    return out


@njit(cache=False)
def _lwma_k(x, begin, Length):
    n = x.shape[0]
    out = np.full(n, EMPTY_VALUE)
    Length_ = Length + 1               # 源码：先用原始 Length 算 Length_，再 LengthCheck
    if Length < 1:
        Length = 1
    arr = np.zeros(max(Length_, 1) + 1)
    count = 0
    s = 0.0
    ls = 0.0
    weight = 0
    for bar in range(n):
        if _bc1(begin, bar):
            continue
        series = x[bar]
        count = _zero_pos(count, Length_)
        arr[count] = series
        if _bc2(begin, bar, Length_):
            s = 0.0
            ls = 0.0
            weight = 0
            rrr = Length
            for iii in range(1, Length + 1):
                kkk = _arr_num(count, Length_, iii)
                s += arr[kkk] * rrr
                ls += arr[kkk]
                weight += iii
                rrr -= 1
        elif _bc3(begin, bar, Length_):
            continue
        s += series * Length - ls
        kkk = _arr_num(count, Length_, Length)
        ls += series - arr[kkk]
        out[bar] = s / weight
    return out


# ======================================================================================
# CStdDeviation
# ======================================================================================
@njit(cache=False)
def _stddev_k(x, mov, begin, Length, deviation):
    n = x.shape[0]
    out = np.full(n, EMPTY_VALUE)
    if Length < 1:
        Length = 1
    arr = np.zeros(Length + 1)
    count = 0
    S = 0.0
    S2 = 0.0
    for bar in range(n):
        if _bc1(begin, bar):
            continue
        series = x[bar]
        M = mov[bar]
        count = _zero_pos(count, Length)
        arr[count] = series
        if _bc2(begin, bar, Length):
            S = 0.0
            S2 = 0.0
            for iii in range(1, Length):
                v = arr[_arr_num(count, Length, iii)]
                S += v
                S2 += v * v
        elif _bc3(begin, bar, Length):
            continue
        S += series
        S2 += series * series
        sx2 = Length * M * M - 2 * M * S + S2
        v = arr[_arr_num(count, Length, Length - 1)]
        S2 -= v * v
        S -= v
        out[bar] = deviation * np.sqrt(sx2 / Length) if sx2 >= 0 else np.nan  # MathSqrt(<0) -> nan
    return out


# ======================================================================================
# CJJMA  (第1458-1985行)
# ======================================================================================
@njit(cache=False)
def _jjma_k(x, begin, Phase, Length):
    n = x.shape[0]
    out = np.full(n, EMPTY_VALUE)

    m_array = np.zeros(62)
    m_hoop1 = np.zeros(128)
    m_hoop2 = np.zeros(11)
    m_data = np.zeros(129)     # 源码 128 格；多 1 格只为保险，按源码逻辑不会访问到 [128]

    m_start = False
    m_degree = 0.0; m_Phase = 0.0; m_sense = 0.0
    m_Krx = 0.0; m_Kfd = 0.0; m_Krj = 0.0; m_Kct = 0.0
    m_var1 = 0.0; m_var2 = 0.0
    m_pos2 = 0; m_pos1 = 0
    m_Loop1 = 0; m_Loop2 = 0
    m_midd1 = 0; m_midd2 = 0
    m_count1 = 0; m_count2 = 0; m_count3 = 0
    m_ser1 = 0.0; m_ser2 = 0.0
    m_Sum1 = 0.0; m_Sum2 = 0.0; m_JMA = 0.0
    m_storage1 = 0.0; m_storage2 = 0.0; m_djma = 0.0

    for bar in range(n):
        if _bc1(begin, bar):
            continue
        series = x[bar]

        # ---------------- JJMAInit (Din=0 => 只在 bar==begin) ----------------
        if bar == begin:
            m_midd1 = 63
            m_midd2 = 64
            m_start = False
            for numb in range(0, m_midd1 + 1):
                m_data[numb] = -1000000.0
            for numb in range(m_midd2, 128):
                m_data[numb] = +1000000.0
            m_hoop1[:] = 0.0
            m_hoop2[:] = 0.0
            m_array[:] = 0.0
            m_djma = 0.0
            m_Sum1 = 0.0
            m_Sum2 = 0.0
            m_ser1 = 0.0
            m_ser2 = 0.0
            m_pos1 = 0
            m_pos2 = 0
            m_Loop1 = 0
            m_Loop2 = 0
            m_count1 = 0
            m_count2 = 0
            m_count3 = 0
            m_storage1 = 0.0
            m_storage2 = 0.0
            m_JMA = series

            if Phase >= -100 and Phase <= 100:
                m_Phase = Phase / 100.0 + 1.5
            if Phase > +100:
                m_Phase = 2.5
            if Phase < -100:
                m_Phase = 0.5
            if Length >= 1.0000000002:
                velA = (Length - 1.0) / 2.0
            else:
                velA = 0.0000000001
            velA *= 0.9
            m_Krj = velA / (velA + 2.0)
            velC = np.sqrt(velA)
            velD = np.log(velC)
            m_var1 = velD
            m_var2 = m_var1
            velB = np.log(2.0)
            m_sense = (m_var2 / velB) + 2.0
            if m_sense < 0.0:
                m_sense = 0.0
            m_Kfd = m_sense
            if m_Kfd >= 2.5:
                m_degree = m_Kfd - 2.0
            else:
                m_degree = 0.5
            m_Krx = velC * m_Kfd
            m_Kct = m_Krx / (m_Krx + 1.0)

        # ---------------- JJMASeries 主体 ----------------
        extent = 0.0          # 源码中 extent 是局部变量，每次调用初始化为 0
        posA = 0
        posB = 0
        Res = 0.0
        if m_Loop1 < 61:
            m_Loop1 += 1
            m_array[m_Loop1] = series

        if m_Loop1 > 30:
            if not m_start:
                m_start = True
                back = 29
                m_ser2 = m_array[1]
                m_ser1 = m_ser2
            else:
                back = 0

            for rrr in range(back, -1, -1):
                if rrr == 0:
                    ser0 = series
                else:
                    ser0 = m_array[31 - rrr]
                dser1 = ser0 - m_ser1
                dser2 = ser0 - m_ser2
                if abs(dser1) > abs(dser2):
                    m_var2 = abs(dser1)
                else:
                    m_var2 = abs(dser2)
                Res = m_var2
                newvel = Res + 0.0000000001

                if m_count1 <= 1:
                    m_count1 = 127
                else:
                    m_count1 -= 1
                if m_count2 <= 1:
                    m_count2 = 10
                else:
                    m_count2 -= 1
                if m_count3 < 128:
                    m_count3 += 1

                m_Sum1 += newvel - m_hoop2[m_count2]
                m_hoop2[m_count2] = newvel

                if m_count3 > 10:
                    SmVel = m_Sum1 / 10.0
                else:
                    SmVel = m_Sum1 / m_count3

                if m_count3 > 127:
                    hoop1 = m_hoop1[m_count1]
                    m_hoop1[m_count1] = SmVel
                    numb = 64
                    posB = numb
                    while numb > 1:
                        if m_data[posB] < hoop1:
                            numb = numb // 2          # int numb /= 2.0 截断
                            posB += numb
                        elif m_data[posB] <= hoop1:
                            numb = 1
                        else:
                            numb = numb // 2
                            posB -= numb
                else:
                    m_hoop1[m_count1] = SmVel
                    if m_midd1 + m_midd2 > 127:
                        m_midd2 -= 1
                        posB = m_midd2
                    else:
                        m_midd1 += 1
                        posB = m_midd1
                    if m_midd1 > 96:
                        m_pos2 = 96
                    else:
                        m_pos2 = m_midd1
                    if m_midd2 < 32:
                        m_pos1 = 32
                    else:
                        m_pos1 = m_midd2

                numb = 64
                posA = numb
                while numb > 1:
                    if m_data[posA] >= SmVel:
                        if m_data[posA - 1] <= SmVel:
                            numb = 1
                        else:
                            numb = numb // 2
                            posA -= numb
                    else:
                        numb = numb // 2
                        posA += numb
                    if posA == 127:
                        if SmVel > m_data[127]:
                            posA = 128

                if m_count3 > 127:
                    # ---- 加项：源码 1622-1642 行，悬空 else 按 C 规则绑定最近的 if ----
                    if posB >= posA:
                        if m_pos2 + 1 > posA:
                            if m_pos1 - 1 < posA:
                                m_Sum2 += SmVel
                            elif m_pos1 + 0 > posA:
                                if m_pos1 - 1 < posB:
                                    m_Sum2 += m_data[m_pos1 - 1]
                    else:
                        if m_pos1 >= posA:
                            if m_pos2 + 1 < posA:
                                if m_pos2 + 1 > posB:
                                    m_Sum2 += m_data[m_pos2 + 1]
                        elif m_pos2 + 2 > posA:
                            m_Sum2 += SmVel
                        elif m_pos2 + 1 < posA:
                            if m_pos2 + 1 > posB:
                                m_Sum2 += m_data[m_pos2 + 1]
                    # ---- 减项：源码 1644-1662 行 ----
                    if posB > posA:
                        if m_pos1 - 1 < posB:
                            if m_pos2 + 1 > posB:
                                m_Sum2 -= m_data[posB]
                            elif m_pos2 < posB:
                                if m_pos2 + 1 > posA:
                                    m_Sum2 -= m_data[m_pos2]
                    else:
                        if m_pos2 + 1 > posB and m_pos1 - 1 < posB:
                            m_Sum2 -= m_data[posB]
                        elif m_pos1 + 0 > posB:
                            if m_pos1 - 0 < posA:
                                m_Sum2 -= m_data[m_pos1]

                if posB <= posA:
                    if posB == posA:
                        m_data[posA] = SmVel
                    else:
                        for numb in range(posB + 1, posA):
                            m_data[numb - 1] = m_data[numb]
                        m_data[posA - 1] = SmVel
                else:
                    for numb in range(posB - 1, posA - 1, -1):
                        m_data[numb + 1] = m_data[numb]
                    m_data[posA] = SmVel

                if m_count3 <= 127:
                    m_Sum2 = 0.0
                    for numb in range(m_pos1, m_pos2 + 1):
                        m_Sum2 += m_data[numb]

                resalt = m_Sum2 / (m_pos2 - m_pos1 + 1.0)

                if m_Loop2 > 30:
                    m_Loop2 = 31
                else:
                    m_Loop2 += 1

                if m_Loop2 <= 30:
                    if dser1 > 0.0:
                        m_ser1 = ser0
                    else:
                        m_ser1 = ser0 - dser1 * m_Kct
                    if dser2 < 0.0:
                        m_ser2 = ser0
                    else:
                        m_ser2 = ser0 - dser2 * m_Kct
                    m_JMA = series
                    if m_Loop2 != 30:
                        continue
                    else:
                        m_storage1 = series
                        if np.ceil(m_Krx) >= 1:
                            dSupr = np.ceil(m_Krx)
                        else:
                            dSupr = 1.0
                        if dSupr > 0:
                            Suprem2 = np.floor(dSupr)
                        elif dSupr < 0:
                            Suprem2 = np.ceil(dSupr)
                        else:
                            Suprem2 = 0.0
                        if np.floor(m_Krx) >= 1:
                            m_var2 = np.floor(m_Krx)
                        else:
                            m_var2 = 1.0
                        if m_var2 > 0:
                            Suprem1 = np.floor(m_var2)
                        elif m_var2 < 0:
                            Suprem1 = np.ceil(m_var2)
                        else:
                            Suprem1 = 0.0
                        if Suprem2 == Suprem1:
                            factor = 1.0
                        else:
                            dSupr = Suprem2 - Suprem1
                            factor = (m_Krx - Suprem1) / dSupr
                        if Suprem1 <= 29:
                            shift1 = int(Suprem1)
                        else:
                            shift1 = 29
                        if Suprem2 <= 29:
                            shift2 = int(Suprem2)
                        else:
                            shift2 = 29
                        dser3 = series - m_array[m_Loop1 - shift1]
                        dser4 = series - m_array[m_Loop1 - shift2]
                        m_djma = dser3 * (1.0 - factor) / Suprem1 + dser4 * factor / Suprem2
                else:
                    if resalt != 0.0:
                        ResPow = (Res / resalt) ** m_degree
                    else:
                        ResPow = 0.0
                    if m_Kfd >= ResPow:
                        m_var1 = ResPow
                    else:
                        m_var1 = m_Kfd
                    if m_var1 < 1.0:
                        m_var2 = 1.0
                    else:
                        if m_Kfd >= ResPow:
                            m_sense = ResPow
                        else:
                            m_sense = m_Kfd
                        m_var2 = m_sense
                    extent = m_var2
                    Pow1 = m_Kct ** np.sqrt(extent)
                    if dser1 > 0.0:
                        m_ser1 = ser0
                    else:
                        m_ser1 = ser0 - dser1 * Pow1
                    if dser2 < 0.0:
                        m_ser2 = ser0
                    else:
                        m_ser2 = ser0 - dser2 * Pow1

            if m_Loop2 > 30:
                Pow2 = m_Krj ** extent
                m_storage1 *= Pow2
                m_storage1 += (1.0 - Pow2) * series
                m_storage2 *= m_Krj
                m_storage2 += (series - m_storage1) * (1.0 - m_Krj)
                Extr = m_Phase * m_storage2 + m_storage1
                Pow2x2 = Pow2 * Pow2
                ratio = Pow2x2 - 2.0 * Pow2 + 1.0
                m_djma *= Pow2x2
                m_djma += (Extr - m_JMA) * ratio
                m_JMA += m_djma

        if m_Loop1 <= 30:
            continue
        out[bar] = m_JMA
    return out


# ======================================================================================
# CT3
# ======================================================================================
@njit(cache=False)
def _t3_k(x, begin, Curvature, Length):
    n = x.shape[0]
    out = np.full(n, EMPTY_VALUE)
    if Length < 1:
        Length = 1.0
    e1 = e2 = e3 = e4 = e5 = e6 = 0.0
    c1 = c2 = c3 = c4 = w1 = w2 = 0.0
    for bar in range(n):
        if _bc1(begin, bar):
            continue
        series = x[bar]
        if bar == begin:
            b = Curvature / 100.0
            b2 = b * b
            b3 = b2 * b
            c1 = -b3
            c2 = (3 * (b2 + b3))
            c3 = -3 * (2 * b2 + b + b3)
            c4 = (1 + 3 * b + b3 + 3 * b2)
            nn = 1 + 0.5 * (Length - 1)
            w1 = 2 / (nn + 1)
            w2 = 1 - w1
            e1 = e2 = e3 = e4 = e5 = e6 = series
        e0 = series
        e1 = w1 * e0 + w2 * e1
        e2 = w1 * e1 + w2 * e2
        e3 = w1 * e2 + w2 * e3
        e4 = w1 * e3 + w2 * e4
        e5 = w1 * e4 + w2 * e5
        e6 = w1 * e5 + w2 * e6
        out[bar] = c1 * e6 + c2 * e5 + c3 * e4 + c4 * e3
    return out


# ======================================================================================
# CJurX
# ======================================================================================
@njit(cache=False)
def _jurx_k(x, begin, Length):
    n = x.shape[0]
    out = np.full(n, EMPTY_VALUE)
    if Length < 1:
        Length = 1.0
    f1 = f2 = f3 = f4 = f5 = f6 = 0.0
    Kg = Hg = 0.0
    AB = 0.5
    AC = 1.5
    for bar in range(n):
        if _bc1(begin, bar):
            continue
        series = x[bar]
        if bar == begin:
            Kg = 3 / (Length + 2.0)
            Hg = 1.0 - Kg
            f1 = f2 = f3 = f4 = f5 = f6 = series
            AB = 0.5
            AC = 1.5
        f1 = Hg * f1 + Kg * series
        f2 = Kg * f1 + Hg * f2
        V1 = AC * f1 - AB * f2
        f3 = Hg * f3 + Kg * V1
        f4 = Kg * f3 + Hg * f4
        V2 = AC * f3 - AB * f4
        f5 = Hg * f5 + Kg * V2
        f6 = Kg * f5 + Hg * f6
        out[bar] = AC * f5 - AB * f6
    return out


# ======================================================================================
# CParMA
# ======================================================================================
@njit(cache=False)
def _parma_k(x, begin, Length):
    n = x.shape[0]
    out = np.full(n, EMPTY_VALUE)
    raw = Length
    if Length < 1:
        Length = 1
    arr = np.zeros(max(raw, Length) + 1)
    count = 0
    sx = 0; sx2 = 0; sx3 = 0; sx4 = 0
    for bar in range(n):
        if _bc1(begin, bar):
            continue
        series = x[bar]
        count = _zero_pos(count, Length)
        arr[count] = series
        if _bc2(begin, bar, Length):
            # ParMAInit：int 累加（32 位回绕）
            sx = 0; sx2 = 0; sx3 = 0; sx4 = 0
            for iii in range(1, Length + 1):
                vt = iii
                sx = _wrap32(sx + vt)
                vt = _wrap32(vt * iii)
                sx2 = _wrap32(sx2 + vt)
                vt = _wrap32(vt * iii)
                sx3 = _wrap32(sx3 + vt)
                vt = _wrap32(vt * iii)
                sx4 = _wrap32(sx4 + vt)
        elif _bc3(begin, bar, Length):
            continue
        sum_y = 0.0
        sum_xy = 0.0
        sum_x2y = 0.0
        for iii in range(1, Length + 1):
            vtmp = arr[_arr_num(count, Length, Length - iii)]
            sum_y += vtmp
            sum_xy += iii * vtmp
            sum_x2y += _wrap32(iii * iii) * vtmp
        A = float(Length)
        B = float(sx)
        C = float(sx2)
        F = float(sx3)
        M = float(sx4)
        P = sum_y
        R = sum_xy
        S = sum_x2y
        D = B
        E = C
        K = C
        L = F
        Q = D / A
        E = E - Q * B
        F = F - Q * C
        R = R - Q * P
        Q = K / A
        L = L - Q * B
        M = M - Q * C
        S = S - Q * P
        Q = L / E if E != 0.0 else np.nan
        den = M - F * Q
        B2 = (S - R * Q) / den if den != 0.0 else np.nan
        B1 = (R - F * B2) / E if E != 0.0 else np.nan
        B0 = (P - B * B1 - C * B2) / A
        out[bar] = B0 + (B1 + B2 * A) * A
    return out


# ======================================================================================
# CCMO (CMOSeries / VIDYASeries)
# ======================================================================================
@njit(cache=False)
def _cmo_step(state, darr, begin, CMO_Length_raw, series, bar):
    """CCMO::CMOSeries 的一步。state = [count, UpSum, DnSum, AbsCMO, series1]（float 存）。
    返回 abcmo 或 EMPTY_VALUE。"""
    if _bc1(begin, bar):
        return EMPTY_VALUE
    size = CMO_Length_raw + 1
    L = CMO_Length_raw if CMO_Length_raw >= 1 else 1
    if _bc1(begin + 1, bar):
        return EMPTY_VALUE
    count = int(state[0])
    count = _zero_pos(count, size)
    darr[count] = series - state[4]
    state[0] = count
    if _bc2(begin, bar, L + 3):
        up = 0.0
        dn = 0.0
        for iii in range(1, L):
            d = darr[_arr_num(count, size, iii)]
            if d > 0:
                up += d
            if d < 0:
                dn -= d
        state[1] = up
        state[2] = dn
        state[3] = 0.000000001
    elif _bc3(begin, bar, L + 3):
        state[4] = series
        return EMPTY_VALUE
    d = darr[count]
    if d > 0:
        state[1] += d
    if d < 0:
        state[2] -= d
    if state[1] + state[2] > 0:
        state[3] = abs((state[1] - state[2]) / (state[1] + state[2]))
    abcmo = state[3]
    d = darr[_arr_num(count, size, L - 1)]
    if d > 0:
        state[1] -= d
    if d < 0:
        state[2] += d
    state[4] = series
    return abcmo


@njit(cache=False)
def _cmo_k(x, begin, CMO_Length):
    n = x.shape[0]
    out = np.full(n, EMPTY_VALUE)
    state = np.zeros(5)
    darr = np.zeros(max(CMO_Length + 1, 1) + 1)
    for bar in range(n):
        out[bar] = _cmo_step(state, darr, begin, CMO_Length, x[bar], bar)
    return out


@njit(cache=False)
def _vidya_k(x, begin, CMO_Length, EMA_Length):
    n = x.shape[0]
    out = np.full(n, EMPTY_VALUE)
    state = np.zeros(5)
    darr = np.zeros(max(CMO_Length + 1, 1) + 1)
    vid = 0.0
    sf = 0.0
    for bar in range(n):
        series = x[bar]
        cmo_ = _cmo_step(state, darr, begin, CMO_Length, series, bar)
        if _bc2(begin, bar, CMO_Length + 3):       # 注意：这里用未修正的 CMO_Length（照源码）
            vid = series
            sf = 2.0 / (EMA_Length + 1.0)
        elif _bc3(begin, bar, CMO_Length + 3):
            continue
        cmo_ *= sf
        vid = cmo_ * series + (1 - cmo_) * vid
        out[bar] = vid
    return out


# ======================================================================================
# CAMA
# ======================================================================================
@njit(cache=False)
def _ama_k(x, begin, Length, Fast_Length, Slow_Length, Rate):
    n = x.shape[0]
    out = np.full(n, EMPTY_VALUE)
    size = Length + 1                 # 源码：size 用未修正的 Length
    if Length < 1:
        Length = 1
    arr = np.zeros(max(size, 1) + 1)
    darr = np.zeros(max(size, 1) + 1)
    count = 0
    Ama = 0.0
    slowSC = fastSC = dSC = 0.0
    noise = 0.0
    for bar in range(n):
        if _bc1(begin, bar):
            continue
        series = x[bar]
        count = _zero_pos(count, size)
        arr[count] = series
        if _bc1(begin + 1, bar):
            continue
        dprice = series - arr[_arr_num(count, size, 1)]
        darr[count] = dprice
        if _bc2(begin, bar, Length + 3):
            Ama = arr[_arr_num(count, size, 1)]
            slowSC = 2.0 / (Slow_Length + 1)
            fastSC = 2.0 / (Fast_Length + 1)
            dSC = fastSC - slowSC
            noise = 0.000000001
            for iii in range(1, Length):
                noise += abs(darr[_arr_num(count, size, iii)])
        elif _bc3(begin, bar, Length + 3):
            continue
        noise += abs(dprice)
        signal = abs(series - arr[_arr_num(count, size, Length)])
        ER = signal / noise
        SSC = ER * dSC + slowSC
        Ama = Ama + (SSC ** Rate) * (series - Ama)
        out[bar] = Ama
        noise -= abs(darr[_arr_num(count, size, Length - 1)])
    return out


# ======================================================================================
# CMomentum / CnMomentum / CROC
# ======================================================================================
@njit(cache=False)
def _mom_k(x, begin, Length, kind):
    n = x.shape[0]
    out = np.full(n, EMPTY_VALUE)
    Length_ = Length + 1
    if Length < 1:
        Length = 1
    arr = np.zeros(max(Length_, 1) + 1)
    count = 0
    for bar in range(n):
        if _bc1(begin, bar):
            continue
        series = x[bar]
        count = _zero_pos(count, Length_)
        arr[count] = series
        if _bc3(begin, bar, Length_):
            continue
        old = arr[_arr_num(count, Length_, Length)]
        if kind == 0:
            out[bar] = series - old
        elif kind == 1:
            out[bar] = (series - old) / old
        else:
            out[bar] = 100 * series / old
    return out


# ======================================================================================
# FATL / SATL / RFTL / RSTL
# ======================================================================================
FATL_TABLE = np.array([
    +0.4360409450, +0.3658689069, +0.2460452079, +0.1104506886, -0.0054034585, -0.0760367731,
    -0.0933058722, -0.0670110374, -0.0190795053, +0.0259609206, +0.0502044896, +0.0477818607,
    +0.0249252327, -0.0047706151, -0.0272432537, -0.0338917071, -0.0244141482, -0.0055774838,
    +0.0128149838, +0.0226522218, +0.0208778257, +0.0100299086, -0.0036771622, -0.0136744850,
    -0.0160483392, -0.0108597376, -0.0016060704, +0.0069480557, +0.0110573605, +0.0095711419,
    +0.0040444064, -0.0023824623, -0.0067093714, -0.0072003400, -0.0047717710, +0.0005541115,
    +0.0007860160, +0.0130129076, +0.0040364019])
SATL_TABLE = np.array([
    +0.0982862174, +0.0975682269, +0.0961401078, +0.0940230544, +0.0912437090, +0.0878391006,
    +0.0838544303, +0.0793406350, +0.0743569346, +0.0689666682, +0.0632381578, +0.0572428925,
    +0.0510534242, +0.0447468229, +0.0383959950, +0.0320735368, +0.0258537721, +0.0198005183,
    +0.0139807863, +0.0084512448, +0.0032639979, -0.0015350359, -0.0059060082, -0.0098190256,
    -0.0132507215, -0.0161875265, -0.0186164872, -0.0205446727, -0.0219739146, -0.0229204861,
    -0.0234080863, -0.0234566315, -0.0231017777, -0.0223796900, -0.0213300463, -0.0199924534,
    -0.0184126992, -0.0166377699, -0.0147139428, -0.0126796776, -0.0105938331, -0.0084736770,
    -0.0063841850, -0.0043466731, -0.0023956944, -0.0005535180, +0.0011421469, +0.0026845693,
    +0.0040471369, +0.0052380201, +0.0062194591, +0.0070340085, +0.0076266453, +0.0080376628,
    +0.0083037666, +0.0083694798, +0.0082901022, +0.0080741359, +0.0077543820, +0.0073260526,
    +0.0068163569, +0.0062325477, +0.0056078229, +0.0049516078, +0.0161380976])
RFTL_TABLE = np.array([
    -0.0025097319, +0.0513007762, +0.1142800493, +0.1699342860, +0.2025269304,
    +0.2025269304, +0.1699342860, +0.1142800493, +0.0513007762, -0.0025097319,
    -0.0353166244, -0.0433375629, -0.0311244617, -0.0088618137, +0.0120580088,
    +0.0233183633, +0.0221931304, +0.0115769653, -0.0022157966, -0.0126536111,
    -0.0157416029, -0.0113395830, -0.0025905610, +0.0059521459, +0.0105212252,
    +0.0096970755, +0.0046585685, -0.0017079230, -0.0063513565, -0.0074539350,
    -0.0050439973, -0.0007459678, +0.0032271474, +0.0051357867, +0.0044454862,
    +0.0018784961, -0.0011065767, -0.0031162862, -0.0033443253, -0.0022163335,
    +0.0002573669, +0.0003650790, +0.0060440751, +0.0018747783])
RSTL_TABLE = np.array([
    -0.00514293, -0.00398417, -0.00262594, -0.00107121, +0.00066887, +0.00258172, +0.00465269,
    +0.00686394, +0.00919334, +0.01161720, +0.01411056, +0.01664635, +0.01919533, +0.02172747,
    +0.02421320, +0.02662203, +0.02892446, +0.03109071, +0.03309496, +0.03490921, +0.03651145,
    +0.03788045, +0.03899804, +0.03984915, +0.04042329, +0.04071263, +0.04071263, +0.04042329,
    +0.03984915, +0.03899804, +0.03788045, +0.03651145, +0.03490921, +0.03309496, +0.03109071,
    +0.02892446, +0.02662203, +0.02421320, +0.02172747, +0.01919533, +0.01664635, +0.01411056,
    +0.01161720, +0.00919334, +0.00686394, +0.00465269, +0.00258172, +0.00066887, -0.00107121,
    -0.00262594, -0.00398417, -0.00514293, -0.00609634, -0.00684602, -0.00739452, -0.00774847,
    -0.00791630, -0.00790940, -0.00774085, -0.00742482, -0.00697718, -0.00641613, -0.00576108,
    -0.00502957, -0.00423873, -0.00340812, -0.00255923, -0.00170217, -0.00085902, -0.00004113,
    +0.00073700, +0.00146422, +0.00213007, +0.00272649, +0.00324752, +0.00368922, +0.00405000,
    +0.00433024, +0.00453068, +0.00465046, +0.00469058, +0.00466041, +0.00457855, +0.00442491,
    +0.00423019, +0.00399201, +0.00372169, +0.00342736, +0.00311822, +0.00280309, +0.00249088,
    +0.00219089, +0.00191283, +0.00166683, +0.00146419, +0.00131867, +0.00124645, +0.00126836,
    -0.00401854])
assert FATL_TABLE.size == 39 and SATL_TABLE.size == 65 and RFTL_TABLE.size == 44 and RSTL_TABLE.size == 99


@njit(cache=False)
def _fir_k(x, begin, table):
    n = x.shape[0]
    size = table.shape[0]
    out = np.full(n, EMPTY_VALUE)
    arr = np.zeros(size)
    count = 0
    for bar in range(n):
        if _bc1(begin, bar):
            continue
        count = _zero_pos(count, size)
        arr[count] = x[bar]
        if _bc3(begin, bar, size):
            continue
        v = 0.0
        for iii in range(size):
            v += table[iii] * arr[_arr_num(count, size, iii)]
        out[bar] = v
    return out


# ======================================================================================
# Python 接口
# ======================================================================================
def _prep(x, begin):
    x = np.ascontiguousarray(np.asarray(x, dtype=np.float64))
    if x.ndim != 1:
        raise ValueError("x must be 1-D")
    if begin is None:
        fin = np.flatnonzero(np.isfinite(x))
        begin = int(fin[0]) if fin.size else x.shape[0]
    return x, int(begin)


def _post(out):
    out = out.copy()
    out[out == EMPTY_VALUE] = np.nan
    return out


def _method_id(method):
    if isinstance(method, str):
        return _NAME2ID[method.strip().upper()]
    m = int(method)
    if not 0 <= m <= 9:
        raise ValueError("method must be 0..9")
    return m


def sma(x, length, begin=None):
    x, b = _prep(x, begin); return _post(_sma_k(x, b, int(length)))


def ema(x, length, begin=None):
    x, b = _prep(x, begin); return _post(_ema_k(x, b, float(length)))


def smma(x, length, begin=None):
    x, b = _prep(x, begin); return _post(_smma_k(x, b, int(length)))


def lwma(x, length, begin=None):
    x, b = _prep(x, begin); return _post(_lwma_k(x, b, int(length)))


def jjma(x, length, phase=0, begin=None):
    """CJJMA::JJMASeries, Din=0。length 可为小数（源码是 double）；phase -100..+100。"""
    x, b = _prep(x, begin); return _post(_jjma_k(x, b, float(phase), float(length)))


def jurx(x, length, begin=None):
    x, b = _prep(x, begin); return _post(_jurx_k(x, b, float(length)))


def parma(x, length, begin=None):
    x, b = _prep(x, begin); return _post(_parma_k(x, b, int(length)))


def t3(x, length, curvature, begin=None):
    """CT3::T3Series：curvature 是 b*100（如 70 => b=0.7）。"""
    x, b = _prep(x, begin); return _post(_t3_k(x, b, float(curvature), float(length)))


def vidya(x, cmo_length, ema_length, begin=None):
    x, b = _prep(x, begin); return _post(_vidya_k(x, b, int(cmo_length), float(ema_length)))


def cmo(x, length, begin=None):
    """CCMO::CMOSeries：返回 |Up-Dn|/(Up+Dn)（0..1），首值在 begin+length+2。"""
    x, b = _prep(x, begin); return _post(_cmo_k(x, b, int(length)))


def ama(x, length, fast=2, slow=30, rate=2.0, begin=None):
    x, b = _prep(x, begin); return _post(_ama_k(x, b, int(length), int(fast), int(slow), float(rate)))


def momentum(x, length, begin=None):
    x, b = _prep(x, begin); return _post(_mom_k(x, b, int(length), 0))


def nmomentum(x, length, begin=None):
    x, b = _prep(x, begin); return _post(_mom_k(x, b, int(length), 1))


def roc(x, length, begin=None):
    x, b = _prep(x, begin); return _post(_mom_k(x, b, int(length), 2))


def stddev(x, mov, length, deviation=1.0, begin=None):
    """CStdDeviation::StdDevSeries：mov 是同长度的均线数组（相对它算偏差）。"""
    x, b = _prep(x, begin)
    mov = np.ascontiguousarray(np.asarray(mov, dtype=np.float64))
    return _post(_stddev_k(x, mov, b, int(length), float(deviation)))


def fatl(x, begin=None):
    x, b = _prep(x, begin); return _post(_fir_k(x, b, FATL_TABLE))


def satl(x, begin=None):
    x, b = _prep(x, begin); return _post(_fir_k(x, b, SATL_TABLE))


def rftl(x, begin=None):
    x, b = _prep(x, begin); return _post(_fir_k(x, b, RFTL_TABLE))


def rstl(x, begin=None):
    x, b = _prep(x, begin); return _post(_fir_k(x, b, RSTL_TABLE))


def xma(method, x, length, phase=15, begin=None):
    """CXMA::XMASeries 的等价物。method: 0..9 或 'SMA'/'MODE_JJMA' 等名字。"""
    m = _method_id(method)
    length = int(length)
    phase = int(phase)
    if m == MODE_SMA_:
        return sma(x, length, begin)
    if m == MODE_EMA_:
        return ema(x, length, begin)
    if m == MODE_SMMA_:
        return smma(x, length, begin)
    if m == MODE_LWMA_:
        return lwma(x, length, begin)
    if m == MODE_JJMA:
        return jjma(x, length, phase, begin)
    if m == MODE_JurX:
        return jurx(x, length, begin)
    if m == MODE_ParMA:
        return parma(x, length, begin)
    if m == MODE_T3:
        return t3(x, length, phase, begin)
    if m == MODE_VIDYA:
        return vidya(x, phase, length, begin)
    if m == MODE_AMA:
        return ama(x, length, 2, phase, 2.0, begin)
    raise ValueError(method)


def get_start_bars(method, length, phase=15):
    """GetStartBars()（第535行）：指标里常用来算 min_rates / PlotIndexSetInteger(DRAW_BEGIN)。
    注意它和实际首个非空值位置并不总一致（例如 LWMA 实际首值在 begin+length，EMA/T3/JurX 首值在
    begin，JJMA 在 begin+30，VIDYA 在 begin+phase+2，AMA 在 begin+length+2，SMMA 在 begin+length-1）。"""
    m = _method_id(method)
    return {0: length, 1: 0, 2: length + 1, 3: length, 4: 30, 5: 0, 6: length, 7: 0,
            8: phase + 2, 9: length + 2}[m]


def price_series(applied_price, open_, high, low, close):
    """PriceSeries()（第592行），向量化。applied_price：1 CLOSE,2 OPEN,3 HIGH,4 LOW,5 MEDIAN,
    6 TYPICAL,7 WEIGHTED,8 SIMPL (O+C)/2,9 QUARTER (O+C+H+L)/4,10 TRENDFOLLOW0,11 TRENDFOLLOW1,
    12 DEMARK；其它值 -> CLOSE。"""
    o = np.asarray(open_, float); h = np.asarray(high, float)
    l = np.asarray(low, float); c = np.asarray(close, float)
    ap = int(applied_price)
    if ap == 1: return c.copy()
    if ap == 2: return o.copy()
    if ap == 3: return h.copy()
    if ap == 4: return l.copy()
    if ap == 5: return (h + l) / 2.0
    if ap == 6: return (c + h + l) / 3.0
    if ap == 7: return (2 * c + h + l) / 4.0
    if ap == 8: return (o + c) / 2.0
    if ap == 9: return (o + c + h + l) / 4.0
    if ap == 10: return np.where(c > o, h, np.where(c < o, l, c))
    if ap == 11: return np.where(c > o, (h + c) / 2.0, np.where(c < o, (l + c) / 2.0, c))
    if ap == 12:
        res = h + l + c
        res = np.where(c < o, (res + l) / 2, np.where(c > o, (res + h) / 2, (res + c) / 2))
        return ((res - l) + (res - h)) / 2
    return c.copy()
