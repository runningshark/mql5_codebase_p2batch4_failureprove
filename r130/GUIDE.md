# 把 MQL4/MQL5 EA 翻成回测函数：子助手说明

你拿到一个 list_K.json，里面是 25 个 EA（平台、代码库 id、标题、下载次数、源码文件路径、页面描述）。逐个读源码，把每个 EA 翻译成一个 Python 函数，或者说明为什么不翻。

**重要纪律**
- 源码只当文本读。绝不运行、编译 .mq4/.mq5/.mqh。
- **不要用真实数据跑你的函数**（data/ 目录不许读，也不许看任何回测结果）。这是事先登记的研究，结果必须在规则定下之后才看。只允许用 `selftest_synth.py` 在合成随机数据上检查函数能跑、不报错、能产生交易。
- 不要改 eng.py。不要联网。只在你自己的输出目录 `./out_K/` 里写文件。

## 输出（在 ./out_K/）
1. `funcs_K.py`：每个可测的 EA 一个函数，`def X<id>(D, c): ... return 交易列表`。开头写 `from eng import *` 和 `import numpy as np`。ea 名用 `"<plat>_<id>_<简短英文名>"`，例如 `"mt4_8995_FractalZigZag"`。文件末尾写 `FUNCS = [X8995, ...]`。
2. `rules_K.md`：每个可测的 EA 一段中文规则说明（像下面的例子），写清周期、进场、出场、止损止盈移动止损（含点数和换算后的 ATR 倍数）、和源码不一样的地方（近似、省略）。
3. `triage_K.json`：25 个全部列出：`[{"id":..., "plat":..., "title":..., "status":"测"|"不测", "reason":"一句中文", "func":"X8995" 或 null}]`。

## 什么时候「不测」
- 策略本身靠加仓、网格、逆势补单、对冲锁仓、亏损后加倍手数，并且去掉这些就不是原来的策略了。（只是手数管理带马丁、开平仓信号独立的 → 测信号，忽略手数，在规则里注明。）
- 需要自定义指标（iCustom）而指标源码不在文件里；或者指标源码在但很长很复杂（超过约 150 行）——写「要自定义指标，留到后面」。指标短而清楚的可以自己用 numpy/pandas 翻过来。
- 代码混淆、参数按品种硬编码优化表、神经网络/机器学习、靠图上手画线/手动输入价位、新闻、多品种套利、纯工具/面板、tick 级剥头皮（每秒级逻辑、点差套利）。
- 逻辑看不懂或含糊到无法确定原意。
- 宁可「不测」也不要瞎猜。不测的要写清原因。

## 统一做法（必须遵守）
- 数据：D = load(coin) 是 1 分钟线 dict（t 毫秒 UTC，o h l c 数组）。用 `bars(D, ms, offset)` 合成周期 K 线（返回 t o h l c first，first 是每根第一分钟在 1 分钟数组里的下标）。日线按服务器时间切：`bars(D, DAY, SRV)`。
- 周期：源码或描述写明的周期；没写就用 1 小时（H1）。支持 M5、M15、M30、H1、H4、D1。M1 的 EA 也用 M5（在规则里注明）。
- **只用已收盘 K 线**：MQL 里用 shift 0（当前未收盘）的指标，一律改成用刚收盘那根（我们的第 j 根），下一根（j+1）开盘进场。如果条件本来就是在新 K 线开盘时判断、只用到 Open[0] 和之前已收盘的数据，用 `at_open(cond)` 那种写法（把第 j 根开盘的条件挪到 j−1 位置）。
- **点数换算**：这些 EA 是给外汇写的。1 点 = 该周期 ATR14 ÷ PTS[周期]（PTS 在 eng.py：M5 3.5、M15 6、M30 6、H1 12、H4 25；D1 用 H1 的点）。ATR 取信号那根已收盘 K 线：`P = atr(B,14)/PTS["H1"]`，止损 30 点 = `30*P[j]`。5 位报价的 EA（Digits==5 时乘 10、或参数明显是 5 位的，比如止损 300）要先除以 10 换成 4 位点，在规则里说明。源码本来就用 ATR 或价格百分比的，照原样。
- **服务器时间** = UTC+2（SRV）。源码里的小时 h（服务器时间）对应 UTC h−2。
- **持仓**：源码一次一单就用 `run_book`（默认单仓，平仓那分钟可以进新单）；多空两套独立管理就分开调用两次；源码允许同时多单（每个信号都开）就 `overlap=True`。最长持有 30 天（MAXHOLD_MIN）。
- **出场**：止损止盈和移动止损交给 `sim`（1 分钟逐笔，同一分钟都碰到算止损）。mode 0 无移动，1 普通移动止损（浮盈超过 trail 后，止损跟在最高价−trail），2 PROphet 式，3 浮盈超过 trail 移到保本。指标型平仓信号写在 ex 数组（ex[j]=1 平多、−1 平空，第 j 根收盘出信号、下一根开盘平）。分批平仓一律当整单在第一个平仓点平。
- **挂单**（限价/止损单）：参照下面例子 F04 自己写循环，限价进场用 `fin=MAKER`，止损进场用 TAKER；挂单成交那一分钟只认止损（`sim(..., True)`）。
- 费用由 `rec` 记，不用你管。
- 指标口径：eng.py 里有 sma ema smma lwma ma(x,n,method) price(B,mode) atr macd stoch rsi demarker bulls bears bands adx cci psar sh。没有的自己写（MT4 定义）：动量 = 100×x/x[−n]；Williams %R；OsMA = MACD 主线 − 信号线；AO = SMA5(中价) − SMA34(中价)；AC = AO − SMA5(AO)；Alligator = SMMA(中价)13/8/5 右移 8/5/3；分形（中间那根高于左右各 2 根，要等右边 2 根收盘才确认，注意不能偷看）；Envelopes；Force；MFI；OBV；Ichimoku 等。**MT4 的 iMACD 信号线是 SMA**；**MT5 的 iMACD 信号线也是 SMA**；MT5 iStochastic 默认 slowing 用 SMA。
- 不能偷看未来：任何指标、分形、ZigZag 在第 j 根只能用到 j 及以前。ZigZag 类必须用确认后的转折点（会重画的就按确认时刻用）。

## eng.py 关键接口
```python
D = load(c)                       # 1 分钟
B = bars(D, H)                    # 1 小时；bars(D, 5*MIN)、bars(D, 4*H)、bars(D, DAY, SRV)
run_book(D, B, ent, ex, stops, mode, c, ea, tf, maxhold=MAXHOLD_MIN, overlap=False)
  # ent[j]=±1 第 j 根收盘信号，j+1 开盘进；stops(j, d, e) -> (止损价, 止盈价, 移动距离)，0 表示没有
sim(o, h, l, s, cap, d, e, sl, tp, trail, mode, skip_tp_first) -> (出场分钟, 出场价, 原因)
rec(D, ea, c, tf, s, m, d, e, px, why, fin=TAKER, tp_maker=False)
```

## 例子（第 119 轮已经写好的，照这个风格）
见 `./mql5_src/r119.py`（F01–F13）和 `./mql5_src/登记.md`（规则写法）。比如：
```python
def stopsP(P, slp, tpp, trp):
    def f(j, d, e):
        p = P[j]
        return (e - d*slp*p) if slp else 0.0, (e + d*tpp*p) if tpp else 0.0, (trp*p) if trp else 0.0
    return f

def at_open(cond): return np.r_[cond[1:], False]

def X9348(D, c):   # RobotPowerM5
    B = bars(D, 5*MIN); P = atr(B, 14)/PTS["M5"]; v = bulls(B, 5) + bears(B, 5)
    ent = np.where(v > 0, 1, np.where(v < 0, -1, 0)); ent[:30] = 0
    return run_book(D, B, ent, np.zeros_like(ent), stopsP(P, 45, 150, 15), 1, c, "mt4_9348_RobotPowerM5", "M5")
```
把 stopsP、at_open 这类小工具也写进你的 funcs_K.py（不要 import r119）。

## 自检
写完运行 `cd r127 && python3 selftest_synth.py out_K/funcs_K.py`：它用合成随机游走数据跑每个函数，报告报错和交易笔数。每个「测」的函数都要能跑通、产生交易（合成数据上 0 笔说明条件写错了，回去查）。

## 最后汇报
回复里只写：测几个、不测几个、文件路径、你拿不准需要我核对的地方（每个一行）。不要贴代码。

## 补充（第 2 批核对后加的）
- 点数位数：源码没有 Digits 处理、发布在 2009 年以前的 MT4 EA，一律按 4 位报价字面理解（哪怕点数很大，等于基本没有止损）。有 Digits==5 / Digits==3 处理的按它的处理。2010 年以后的 MT5 EA 参数明显是 5 位的（止损几百）除以 10，在规则里写明。
- 同一份源码和已测过的重复：在 triage 里标「不测：和 xxx 重复」。已测过的 id 列表见 ./tested_ids.txt。
- 源码有明显 bug 导致永远不平仓/不开仓：照字面测；只有字面结果完全没有交易时才按原意修，并在规则里写清楚。
- numba 函数一律 `@njit(cache=False)`（动态导入时缓存会报错）。
- 日线（D1）EA 的 tf 写 "D1"；周线写 "D1" 也可以。
- 查重复只许看 tested_ids.txt 和 ./mql5_src/ 下的源码，**不要 grep 或打开任何 r1xx 目录下的 结果*.md、results*.json、trades*.csv、run.log、runlog*.json**（上一批有人误看到结果）。
- 随机方向开单（随机数决定买卖）的一律不测。
- 已测 EA 的移植版或新版本：源码规则和默认参数都相同才算重复；只要有一项不同就测，并在规则里写明和哪个已测 id 的区别。
- 没有行情信号、机械地多空交替或一直在场的，按随机方向同类处理，不测。

## 第二阶段补充：要自定义指标的 EA（本批起）
- 这批 EA 都要用自定义指标（iCustom），指标源码多数在同一页的文件里（list 的 files 里有 .mq5/.mq4 指标和 .mqh）。**你要把指标也翻成 Python**（写在 funcs_K.py 里），再按 EA 的规则回测。前面「指标源码在但超过约 150 行就不测」那条在本阶段取消：只要指标逻辑能确定，长也要翻；只有指标源码缺失、依赖缺失的 .mqh/DLL、或逻辑确实无法确定时才不测。
- **平滑算法库**：Kositsin 的指标大量 `#include <SmoothAlgorithms.mqh>` 并用 CXMA::XMASeries。这个库已经逐行翻好：`from smooth import xma, jjma, ...`（./smooth.py，顶部有方法对照表；注意串联两级 XMA 时第二级要显式传 begin，见 TRADEALGO.md）。不要自己重写这些平滑方法。
- **Exp_ 系列 EA 的统一处理**：先完整读 ./TRADEALGO.md。要点：
  - 指标周期用 EA 的默认输入（很多是 InpInd_Timeframe=PERIOD_H4），没有就用图表默认 H1。
  - SignalBar 默认 1：信号取刚收盘那根，下一根开盘成交（正好就是我们的统一做法）。
  - StopLoss_/TakeProfit_ 默认 1000/2000 points：这些 MT5 EA 按 5 位报价，÷10 当 100/200 点（再按 ATR÷PTS 换算）。
  - 按净额账户：同方向已有持仓不再开；反向信号先平（若 BuyPosClose/SellPosClose 开着）再按开仓开关开反向。
  - 价格版 SellPositionOpen 漏设止损止盈的 bug 照字面（这类空单没有止损止盈）。
  - MM/手数一律忽略。
- 向导生成的 EA（CExpert + CSignal 模块）：按模块的默认阈值和权重组合；看不出最终开仓阈值的就不测。

## 第二阶段补充 2（第 32 批起，照前一批的做法统一）
- MQL5 向导「形态 + 振荡器」EA（CandlePatterns.mqh / ACandlePatterns.mqh + RSI/CCI/Stoch/MFI）：形态库和向导框架直接复用 out_28/funcs_28.py 里的 `candle_patterns` 和向导打分写法（两版形态库的差别写在 out_28/rules_28.md 开头），不要自己重写一遍，保持各批一致。振荡器的 m_applied 没初始化按 PRICE_CLOSE；开仓/平仓阈值、40 分规则都照字面。
- 要成交量的（MFI、OBV、Volumes、tick volume）一律不测。
- 终端自带指标（ZigZag、Examples 目录下的指标、标准库 Signal*.mqh）源码不在文件里的，仍然不测。
- 逐 tick 判断的条件统一改成「第 j 根收盘判断、第 j+1 根开盘执行」；只有在这样做几乎不可能出信号时（例如价格碰到挂单位），才用 1 分钟线模拟，并在 rules 里写明。
- 源码 bug、写反的比较照字面；同向加仓按单仓处理（只测信号）。
- （第 36 批起）H6/H8/H12 等 PTS 里没有的周期：1 点统一用「最近已收盘 H4 的 ATR14 ÷ 25」；K 线按服务器零点对齐（bars(D, k·H, SRV)）；tf 字段照实际写（"H6"/"H8"/"H12"），eng.EXCL 已有这些键。
- 对冲账户、每个箭头各开一单各自止损止盈的，按「每个信号独立一笔」（overlap=True）；净额账户的同向加仓按单仓。
- out_28/funcs_28.py 只作参考格式和向导形态库，复制需要的部分到自己的文件里，不要 import 它。
- （第 40 批起）H4 统一按 eng 默认 bars(D, 4*H)（UTC 整点）；H2/H6/H8/H12 按服务器零点对齐，1 点 = 最近已收盘 H4 ATR14 ÷ 25；eng.EXCL 已有 H2/H6/H8/H12。
- 同一个 EA 另一个 id、规则和默认参数相同、只差手数管理（MMRec 等）→ 算重复不测；周期或止损止盈默认值不同 → 照测。
- 只靠开盘跳空的信号不测（加密货币没有跳空）。外汇专用的绝对价格阈值（如 0.001）在加密货币上失去意义时，换成点数（×P）并在 rules 写明。
- 已测 EA 的指标翻译可以从 ./out_*/funcs_*.py、./out_*/funcs_*.py 复制（只看 .py 文件），保持一致。
- 不要在 funcs 里写 sys.path 或绝对路径。
