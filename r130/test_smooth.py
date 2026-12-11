# -*- coding: utf-8 -*-
"""smooth.py 自检。合成随机游走（种子固定），不读任何外部数据。"""
import time
import numpy as np
import pandas as pd
import smooth as S

rng = np.random.default_rng(20261210)
N = 5000
x = 100.0 + np.cumsum(rng.normal(0.0, 1.0, N))
FAIL = []


def check(cond, msg):
    print(("  OK   " if cond else "  FAIL ") + msg)
    if not cond:
        FAIL.append(msg)


def first_valid(y):
    i = np.flatnonzero(~np.isnan(y))
    return int(i[0]) if i.size else None


# ------------------------------------------------------------------ 1. 每种方法跑通、预热后无 NaN
print("== 1. 全部方法 × 若干 length/phase：首个有效下标、预热后 NaN 个数 ==")
t0 = time.time()
for m in range(10):
    for L in (3, 5, 12, 50):
        for ph in (-100, 0, 15, 100) if m == S.MODE_JJMA else (15, 70) if m == S.MODE_T3 else (15,):
            y = S.xma(m, x, L, ph)
            fv = first_valid(y)
            nn = int(np.isnan(y[fv:]).sum()) if fv is not None else -1
            ok = fv is not None and nn == 0 and np.all(np.isfinite(y[fv:]))
            check(ok, f"{S.METHOD_NAMES[m]:5s} L={L:<3d} phase={ph:<4d} first_valid={fv} nan_after={nn} "
                      f"(GetStartBars={S.get_start_bars(m, L, ph)})")
print(f"  耗时（含 numba 编译）{time.time() - t0:.2f}s")
t0 = time.time()
for m in range(10):
    S.xma(m, x, 20, 15)
print(f"  10 种方法各跑一遍 N={N} 耗时（已编译）{time.time() - t0:.4f}s")

# ------------------------------------------------------------------ 1b. 其它类
print("== 1b. 非 XMA 类 ==")
for name, y, exp_fv in [
    ("FATL", S.fatl(x), 38), ("SATL", S.satl(x), 64), ("RFTL", S.rftl(x), 43), ("RSTL", S.rstl(x), 98),
    ("CMO(14)", S.cmo(x, 14), 16), ("Momentum(10)", S.momentum(x, 10), 10),
    ("nMomentum(10)", S.nmomentum(x, 10), 10), ("ROC(10)", S.roc(x, 10), 10),
]:
    fv = first_valid(y)
    check(fv == exp_fv and not np.isnan(y[fv:]).any(), f"{name:14s} first_valid={fv} (期望 {exp_fv})")
mom = S.momentum(x, 10)
check(np.nanmax(np.abs(mom[10:] - (x[10:] - x[:-10]))) < 1e-9, "Momentum == x[t]-x[t-10]")
rc = S.roc(x, 10)
check(np.nanmax(np.abs(rc[10:] - 100 * x[10:] / x[:-10])) < 1e-9, "ROC == 100*x[t]/x[t-10]（源码无 -100）")
cm = S.cmo(x, 14)
check(np.nanmin(cm) >= 0 and np.nanmax(cm) <= 1, "CMO 返回 |CMO| 落在 [0,1]")
d = np.diff(x)
up = pd.Series(np.where(d > 0, d, 0)).rolling(14).sum().to_numpy()
dn = pd.Series(np.where(d < 0, -d, 0)).rolling(14).sum().to_numpy()
cmo_ref = np.abs((up - dn) / (up + dn))       # cmo_ref[k] 对应 bar k+1
err = np.nanmax(np.abs(cm[16:] - cmo_ref[15:]))
check(err < 1e-9, f"CMO 与 rolling 直接算的 |CMO| 一致（从 begin+L+2 起），max err={err:.2e}")
sd = S.stddev(x, S.sma(x, 20), 20, 2.0)
sd_ref = 2.0 * pd.Series(x).rolling(20).std(ddof=0).to_numpy()
err = np.nanmax(np.abs(sd - sd_ref))
check(err < 1e-6, f"StdDev(20, dev=2, 相对 SMA20) 与 pandas rolling std(ddof=0)*2 一致, max err={err:.2e}")
fat_ref = np.convolve(x, S.FATL_TABLE, mode="full")[:N]
err = np.nanmax(np.abs(S.fatl(x)[38:] - fat_ref[38:]))
check(err < 1e-9, f"FATL == np.convolve(x, 表) , max err={err:.2e}")

# ------------------------------------------------------------------ 2. 与 pandas 标准实现对比
print("== 2. SMA/EMA/SMMA/LWMA vs pandas（误差阈值 1e-9） ==")
s = pd.Series(x)
for L in (1, 2, 3, 7, 20, 100):
    ref_sma = s.rolling(L).mean().to_numpy()
    ref_ema = s.ewm(span=L, adjust=False).mean().to_numpy()
    if L > 1:
        seed = np.concatenate([[x[:L].mean()], x[L:]])
        ref_smma = np.full(N, np.nan)
        ref_smma[L - 1:] = pd.Series(seed).ewm(alpha=1.0 / L, adjust=False).mean().to_numpy()
    w = np.arange(1, L + 1, dtype=float)
    ref_lwma = s.rolling(L).apply(lambda a: np.dot(a, w) / w.sum(), raw=True).to_numpy()
    for nm, ours, ref in [("SMA", S.sma(x, L), ref_sma), ("EMA", S.ema(x, L), ref_ema),
                          ("SMMA", S.smma(x, L), ref_smma if L > 1 else None),
                          ("LWMA", S.lwma(x, L), ref_lwma)]:
        if ref is None:
            continue
        both = ~np.isnan(ours) & ~np.isnan(ref)
        err = np.max(np.abs(ours[both] - ref[both]))
        extra = ""
        if nm == "LWMA":
            extra = f"；本模块首值下标 {first_valid(ours)}，pandas {first_valid(ref)}（源码 LWMA 晚一根出值）"
        if nm == "SMMA":
            extra = f"；首值下标 {first_valid(ours)}"
        check(err < 1e-9, f"{nm:4s} L={L:<3d} max|diff|={err:.2e} 对比点数={both.sum()}{extra}")

# ------------------------------------------------------------------ 3. 退化：length=1/2
print("== 3. length=1/2 退化行为 ==")
for L in (1, 2):
    for m in range(10):
        y = S.xma(m, x, L, 15)
        fv = first_valid(y)
        if fv is None:
            print(f"  {S.METHOD_NAMES[m]:5s} L={L}: 全 NaN（源码此处除零，MT5 会 zero divide）")
            continue
        tail = y[fv:]
        nn = int(np.isnan(tail).sum())
        dev = np.nanmax(np.abs(tail - x[fv:]))
        print(f"  {S.METHOD_NAMES[m]:5s} L={L}: first_valid={fv} nan_after={nn} max|y-x|={dev:.4g}")
check(np.all(np.isnan(S.smma(x, 1))), "SMMA L=1 -> NaN（源码 (sum-series)/(Length-1)=0/0）")
check(np.all(np.isnan(S.parma(x, 1))) and np.all(~np.isfinite(S.parma(x, 2)[1:])),
      "ParMA L=1/2 -> NaN（源码正规方程奇异）")
for m in (S.MODE_SMA_, S.MODE_EMA_, S.MODE_LWMA_, S.MODE_T3, S.MODE_JurX):
    y = S.xma(m, x, 1, 15)
    fv = first_valid(y)
    check(np.max(np.abs(y[fv:] - x[fv:])) < 1e-9, f"{S.METHOD_NAMES[m]} L=1 == 原序列")
yj = S.jjma(x, 1, 0)
check(np.nanmax(np.abs(yj[30:] - x[30:])) < 1e-6, f"JJMA L=1 ≈ 原序列 (max|diff|={np.nanmax(np.abs(yj[30:]-x[30:])):.2e})")
yp3 = S.parma(x, 3)
q = np.array([np.polyval(np.polyfit([1, 2, 3], x[i - 2:i + 1], 2), 3) for i in range(2, 200)])
check(np.max(np.abs(yp3[2:200] - q)) < 1e-6, "ParMA L=3 == 过 3 点抛物线在最新点的值 (= x[t])")
q = np.array([np.polyval(np.polyfit(np.arange(1, 21), x[i - 19:i + 1], 2), 20) for i in range(19, 400)])
err = np.max(np.abs(S.parma(x, 20)[19:400] - q))
check(err < 1e-6, f"ParMA L=20 == np.polyfit 二次回归在最新点的拟合值, max err={err:.2e}")

# ------------------------------------------------------------------ 4. JJMA 常数 / 阶跃
print("== 4. JJMA 常数与阶跃 ==")
c = np.full(600, 1.2345)
for ph in (-100, 0, 15, 100):
    for L in (2, 7, 30):
        y = S.jjma(c, L, ph)
        err = np.nanmax(np.abs(y - 1.2345))
        check(err < 1e-12 and first_valid(y) == 30, f"常数序列 L={L:<2d} phase={ph:<4d} max|y-c|={err:.1e}")
step = np.concatenate([np.zeros(200), np.ones(1500)])
print("  说明：源码 JJMAInit 里 m_Phase = Phase/100+1.5，取值 [0.5, 2.5]，永远 >0，")
print("        输出 = 二阶临界阻尼平滑(storage1 + m_Phase*storage2)，storage2 在阶跃后为正，")
print("        所以即使 phase=-100 阶跃响应也必有超调（这是 JMA 本身的性质，不是翻译错误）。")
print("        因此这里检验的是：先单调上升到唯一峰值、再单调回落收敛到 1（单峰、无振荡）。")
for ph in (-100, -50, 0, 15, 50, 100):
    for L in (5, 14, 30, 100):
        y = S.jjma(step, L, ph)[200:]
        dif = np.diff(y)
        k = int(np.argmax(y))
        unimodal = bool(np.all(dif[:k] >= -1e-12) and np.all(dif[k:] <= 1e-12))
        mono = bool(np.all(dif >= -1e-12))
        over = y.max() - 1.0
        conv = abs(y[-1] - 1.0)
        msg = (f"阶跃 L={L:<3d} phase={ph:<4d} 单峰收敛={unimodal} 严格单调={mono} 超调={over:.4f} "
               f"末值误差={conv:.1e} 到 0.99 用了 {int(np.argmax(y >= 0.99))} 根")
        check(unimodal and conv < 1e-6, msg)
y = S.jjma(-step, 14, 0)[200:]
check(np.allclose(y, -S.jjma(step, 14, 0)[200:], atol=1e-12), "JJMA 对阶跃方向对称（负阶跃 = 正阶跃取负）")

# ------------------------------------------------------------------ 5. begin 处理
print("== 5. begin（前置 NaN）==")
xn = x.copy()
xn[:37] = np.nan
for m in range(10):
    a = S.xma(m, xn, 10, 15)
    b = S.xma(m, x[37:], 10, 15)
    check(np.array_equal(np.isnan(a[37:]), np.isnan(b)) and np.nanmax(np.abs(a[37:] - b)) == 0.0,
          f"{S.METHOD_NAMES[m]}：x 前 37 个 NaN 时等价于从 begin=37 起算")

print()
print("FAILED:" if FAIL else "ALL PASSED", len(FAIL))
for f in FAIL:
    print("   ", f)
