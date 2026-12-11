# TradeAlgorithms.mqh 行为说明（供翻译 Exp_ 系列 EA 统一使用）

来源：`p2/TradeAlgorithms.mqh`（Nikolay Kositsin，`#property version "1.21"`，© 2013）。
只按源码文本阅读，未运行。行号指该文件。

> 结论先行：这套函数是**"每个品种只持有一个仓位、净额(netting)账户、市价单"**的写法。
> 不加仓、不对冲、不挂单；止损止盈是"点数 × _Point"挂在开仓价上的服务器端 SL/TP；
> 平仓只靠信号（或 SL/TP 被打到）。Deviation、成交方式、MarginMode 对回测价格路径没有影响，
> 只有 MM/MarginMode 影响手数。

---

## 1. 函数逐个说明

### 1.1 `CIsNewBar::IsNewBar(symbol, timeframe)`（第25-48行）
* 取 `SeriesInfoInteger(symbol,timeframe,SERIES_LASTBAR_DATE)`（**指定周期**最新一根K线的开盘时间），和上次记住的不同就返回 true。
* 初值 `m_TOld=-1`，所以 **EA 启动后的第一个 tick 一定返回 true**（会立刻按现有K线算一次信号）。
* 注意它看的是 **指标周期**（EA 里传的是 `InpInd_Timeframe`，默认常为 H4），不是图表周期。

### 1.2 `BuyPositionOpen / SellPositionOpen`（点数版，第57行 / 第175行）
签名：`(bool &Signal, symbol, const datetime &TimeLevel, double Money_Management, int Margin_Mode, uint deviation, int StopLoss, int Takeprofit)`

执行顺序：
1. `if(!Signal) return(true);` —— 信号标志为 false 什么都不做。
2. `TradeTimeLevelCheck`：若 `TimeLevel>0` 且 `TimeCurrent() < 全局变量[该品种+该方向]`，直接返回（不开）。
   全局变量的值是**上一次本方向成功开仓时**传进来的 `TimeLevel`（见第5步）。
3. **`if(PositionSelect(symbol)) return(true);`** —— 只要该品种上**有任何持仓（不论方向）就不开**。
   * ⇒ **不允许同向加仓**，也**不会自动反手**：已有反向仓位时开仓被挡住，必须先由 Close 函数平掉。
   * 标志 `Signal` 此时**保持 true**（只有成功开仓才置 false），所以同一根K线内、之后的 tick 若仓位消失（比如被 SL 打掉），会在那一刻补开。
4. 手数：`BuyLotCount/SellLotCount`（见 1.6）。≤0 则打印并返回 false。
5. 价格：买用 `SYMBOL_ASK`，卖用 `SYMBOL_BID`；`TRADE_ACTION_DEAL` 市价单，`type_filling=ORDER_FILLING_FOK`，`deviation` 写进请求。
6. **止损止盈（单位：点 points）**：
   * `StopLoss!=0` 时：`StopCorrect` 把它抬到至少 `SYMBOL_TRADE_STOPS_LEVEL`（点），然后
     买：`sl = NormalizeDouble(Ask - StopLoss*_Point, Digits)`；卖：`sl = NormalizeDouble(Bid + StopLoss*_Point, Digits)`。
   * `Takeprofit!=0` 时同理：买 `tp = Ask + TP*_Point`，卖 `tp = Bid - TP*_Point`。
   * 为 0 表示不设。负数会被 `StopCorrect` 抬到 stops level（若 stops level=0，则 SL=开仓价本身，`OrderCheck` 大概率拒单）。
7. `OrderCheck` 失败 → 返回 false（不重试，标志保持 true，下个 tick 会再试）。
8. `OrderSend` 成功（`TRADE_RETCODE_DONE`）→ `TradeTimeLevelSet(symbol, 方向, TimeLevel)`、`Signal=false`。

### 1.3 `BuyPositionOpen / SellPositionOpen`（价格版重载，第292行 / 第395行）
签名最后两个参数是 `double dStopLoss, double dTakeprofit`。**虽然注释写"在价格单位"，实际是绝对价位**：
`request.sl = dStopLoss`，并用 `StopLoss=int((Ask-dStopLoss)/point)` 反推点数给手数计算；`dStopCorrect` 把太近的价位推到 stops level 外。
* **源码缺陷：价格版 `SellPositionOpen` 没有把 `request.sl / request.tp` 赋值（第447-454行），开出的空单不带 SL/TP。** 翻译用到它的 EA 时要照此处理（空单无服务器端止损止盈），或在报告里注明。
* Exp_ 系列里绝大多数用的是点数版（见第3节统计）。

### 1.4 `BuyPositionClose / SellPositionClose`（第496行 / 第583行）
签名：`(bool &Signal, symbol, uint deviation)`
* `Signal` 为 false 不动作。
* `PositionSelect(symbol)` 失败（无仓）或仓位方向不对 → 返回 false，**标志保持 true**（本根K线内一直有效，直到新K线重算信号时被清零）。
* 以反向市价单平掉 `POSITION_VOLUME`（超过 `SYMBOL_VOLUME_MAX` 时只平最大手数）：平多用 Bid 卖，平空用 Ask 买；`sl=tp=0`。
* 成功 → `Signal=false`。（`SellPositionClose` 的"已平仓"打印写在了失败分支里，只是日志问题。）
* 请求里**没有填 `request.position`**：在净额账户上就是平仓；**在对冲(hedging)账户上会变成新开一张反向单**。本库只适用于净额账户语义，回测一律按净额处理。

### 1.5 `BuyPositionModify / SellPositionModify`（第670行 / 第777行）
`TRADE_ACTION_SLTP`，按**当前** Ask/Bid ± 点数×_Point 计算新 SL/TP，且只朝有利方向移动：
多单新 SL 只在高于旧 SL 时采用，新 TP 只在高于旧 TP 时采用；空单新 SL 只在低于旧 SL（或旧 SL=0）时采用，TP 同理。等于旧值则不发单。
（Exp_ 里只有 6 个文件调用，属于跟踪止损类。）

### 1.6 手数：`BuyLotCount / SellLotCount`（第986 / 1118行）+ `LotCorrect` + `LotFreeMarginCorrect`
* `Money_Management<0` → 手数 = |MM|（忽略 Margin_Mode）。
* 否则按 `Margin_Mode`（enum `MarginMode`，第14行）：
  * `FREEMARGIN=0`：可用保证金×MM 能开多少手（`OrderCalcMargin` 每手保证金）。
  * `BALANCE=1`：余额×MM 能开多少手。
  * `LOSSFREEMARGIN=2` / `LOSSBALANCE=3`：可用保证金或余额×MM ÷ |每手打到止损时的亏损|（需要 StopLoss>0，否则抬到 stops level，若为 0 则返回 -1 → 不开仓）。
  * `LOT=4`：手数 = |MM|。
  * 其它值 → 同 0。
* 之后 `LotCorrect`：向下取整到 `VOLUME_STEP`，夹到 [MIN, MAX]，再用可用保证金能开的最大手数封顶；连最小手都开不起 → 返回 -1 → 不开仓。

### 1.7 时间闸门 `TradeTimeLevelCheck / TradeTimeLevelSet`（第902 / 921行）
* 全局变量名 = `TimeLevel_<账号>_<品种>_<方向>[_Test_]`，按方向分开。
* EA 传进来的 `UpSignalTime / DnSignalTime` = `SERIES_LASTBAR_DATE + PeriodSeconds(指标周期)` = **信号所在那根"当前K线"的收盘时刻**。
* 效果：**同一方向在一根指标K线内最多成功开一次**（开了以后被 SL 打掉，本根K线内不会再开同向）。下一根K线起放行。
* EA 的 `OnDeinit` 里 `GlobalVariableDel_` 在测试模式下删除这些变量。

### 1.8 没有 `GetTradeSignal`
这个版本的 TradeAlgorithms.mqh **没有** `GetTradeSignal` 之类的信号函数；信号逻辑全部写在各个 Exp_ EA 的 `OnTick` 里（见第2节）。`LoadHistory/CheckLoadHistory`（第1480行起）只是确保历史数据已下载，对回测无影响。

---

## 2. 典型 Exp_ EA 结构

### 2.1 统计（`./mql5_src/src5/` 中文件名匹配 `^数字_exp_*.mq5` 的 540 个文件，grep 源码文本）
| 项 | 结果 |
|---|---|
| include TradeAlgorithms.mqh | 520 |
| 使用 `IsNewBar` | 520 |
| include SmoothAlgorithms.mqh（EA 本身） | 215（指标里更多） |
| `SignalBar` 默认值 | 全部为 1（494 个声明，含 `SignalBar_`） |
| `MM` 默认 | `0.1`（367 个）或 `-0.1`（79 个） |
| `MMMode` 默认 | `LOT`（390 个，另有多套参数 `A_/B_/L_/S_MMMode` 也都是 LOT）；另有 89 个 EA 在 Open 调用里直接传 `0`（FREEMARGIN）：其中 79 个 MM=-0.1 ⇒ 仍是固定 0.1 手；**3 个 MM=0.1（15188_Exp_Candles_Smoothed、1987_exp_blauergodicmdi、21013_Exp_BlauErgodicMDI_Tm）⇒ 真按可用保证金的 10% 开仓（会复利）**，翻译时单独注明；其余 7 个 MM 变量名不同，未统计 |
| `StopLoss_ / TakeProfit_` 默认 | 1000 / 2000 点（绝大多数） |
| `Deviation_` 默认 | 10 点 |
| 调用 `*PositionModify` | 6 |

⇒ **默认配置下几乎全部是固定 0.1 手、SL 1000 点、TP 2000 点、看 SignalBar=1（上一根已收盘K线）**。

### 2.2 OnTick 骨架（几乎所有 Exp_ 都是这一模板）
```
if(BarsCalculated(InpInd_Handle) < min_rates_total) return;
static bool Recount=true, BUY_Open, BUY_Close, SELL_Open, SELL_Close;
static datetime UpSignalTime, DnSignalTime;  static CIsNewBar NB;

if(!SignalBar || NB.IsNewBar(Symbol(),InpInd_Timeframe) || Recount) {
    四个标志全部清零; Recount=false;
    CopyBuffer(...SignalBar...)；失败则 Recount=true; return;
    if(买条件){ if(BuyPosOpen && 开多条件) BUY_Open=true; if(SellPosClose) SELL_Close=true; UpSignalTime=本K线收盘时刻; }
    if(卖条件){ if(SellPosOpen && 开空条件) SELL_Open=true; if(BuyPosClose) BUY_Close=true; DnSignalTime=本K线收盘时刻; }
}
BuyPositionClose(BUY_Close,...);  SellPositionClose(SELL_Close,...);      // 先平
BuyPositionOpen(BUY_Open,...,UpSignalTime,MM,MMMode,Deviation_,StopLoss_,TakeProfit_);
SellPositionOpen(SELL_Open,...,DnSignalTime,MM,MMMode,Deviation_,StopLoss_,TakeProfit_);   // 后开
```
要点：
* **信号只在指标周期出新K线的那个 tick 计算一次**（SignalBar≥1 时）；SignalBar=0 时每个 tick 都重算（会重绘）。
* 四个开关 `BuyPosOpen/SellPosOpen/BuyPosClose/SellPosClose` 默认全 true：只控制"是否置标志"。
* **平仓条件通常比开仓条件宽**：开仓要求"转折/穿越"这一事件，平仓只要求"当前状态是反向"。例如下面的 X2MA：只要均线在上升就平空，但只有"由降转升"那一根才开多。
* **先平后开**：同一个 tick 里先平反向仓再开新仓，所以反手发生在同一价格（新K线第一个 tick）。若对应 Close 开关为 false，反向仓不平，`PositionSelect` 挡住开仓 ⇒ 不反手。
* 标志在整根K线内保持（开仓/平仓失败或被挡住时），新K线到来时被清零重算。

### 2.3 常见三类信号写法（CopyBuffer 注意数组方向）
`CopyBuffer(handle, buf, SignalBar, n, arr)` 而 `arr` **没有** `ArraySetAsSeries`，所以 **`arr[0]` 是最旧的**，`arr[n-1]` 才是第 SignalBar 根。
1. **斜率转折型**（如 X2MA，`CopyBuffer(H,0,SignalBar,3,Value)`，67 个）：
   `Value[2]`=第 SignalBar 根，`Value[1]`=前一根，`Value[0]`=再前一根。
   买状态 `Value[1]<Value[2]`（在升），开多需再加 `Value[0]>Value[1]`（之前在降）；卖对称。
2. **颜色型**（`CopyBuffer(H,颜色缓冲,SignalBar,2,Col)`）：`Col[1]`=第 SignalBar 根颜色，`Col[0]`=前一根。
   例：`Col[1]==0` 为多头状态（平空），且 `Col[0]==1` 才开多（颜色刚由 1 变 0）。颜色编号含义各指标不同，要看指标源码。
3. **箭头型**（`CopyBuffer(H,1,SignalBar,1,UpValue)` 等）：值非 0 且非 `EMPTY_VALUE` 即有箭头 → 开仓并平反向；
   若这根没有任何箭头，多数 EA 会**往前回溯找最近一个箭头**，按其方向置平仓标志（如 11208_exp_wlxbwwiseman-2.mq5）。

### 2.4 具体例子：`1062_exp_x2ma.mq5` + 指标 `1062_x2ma.mq5`
* 指标 X2MA：`price = PriceSeries(IPC, ...)`；
  `x1 = XMA1.XMASeries(begin=0, ..., MA_Method1=MODE_SMA, Phase1=15, Length1=12, price)`；
  `x2 = XMA2.XMASeries(begin=StartBars1, ..., MA_Method2=MODE_JJMA, Phase2=15, Length2=5, x1)`，缓冲 0 = x2。
  其中 `StartBars1 = GetStartBars(MODE_SMA,12,15) = 12`。
  Python 等价：`x1 = smooth.xma(0, price, 12, 15, begin=0)`；`x2 = smooth.xma(4, x1, 5, 15, begin=smooth.get_start_bars(0,12,15))`。
  **第二级的 begin 必须显式传 GetStartBars 的值**（SMA 实际首值在下标 11，但第二级从 12 开始），不能用默认的"第一个非 NaN"。
* EA 输入默认：`MM=-0.1`（固定 0.1 手）、`StopLoss_=1000`、`TakeProfit_=2000`、`Deviation_=10`、四个开关 true、`InpInd_Timeframe=H4`、`SignalBar=1`；Open 调用里 Margin_Mode 直接写 0（因 MM<0 无影响）。
* `min_rates_total = StartBars1 + StartBars2 + 3 + SignalBar`（= 12+30+3+1 = 46），指标算出的K线数不够前不交易。
* 信号：H4 新K线第一个 tick，取已收盘的上一根（SignalBar=1）及其前两根的 x2：
  * `x2[t] > x2[t-1]` ⇒ 平空；且 `x2[t-1] < x2[t-2]` ⇒ 开多。
  * `x2[t] < x2[t-1]` ⇒ 平多；且 `x2[t-1] > x2[t-2]` ⇒ 开空。
  * 相等时什么都不做（不平也不开）。

---

## 3. 回测翻译统一约定（建议）

1. **时间轴**：在指标周期上逐根走。第 t 根收盘后用 `ind[t], ind[t-1], ...`（SignalBar=1 对应"刚收盘的这根"）判断；**在第 t+1 根开盘价成交**（新K线第一个 tick）。SignalBar=k 时用 `ind[t-k+1]...`。不要用第 t 根收盘价成交。
2. **指标值**：收盘K线上的值等于对全量历史一次性计算的值（SmoothAlgorithms 的保存/恢复机制保证了这一点），可直接用 `smooth.py` 全量计算后按下标取。指标里的 `begin` 按源码传（见 2.4）。
3. **仓位模型**：每品种至多 1 个仓位；不加仓；先处理平仓信号再处理开仓信号；有反向仓且未平时不开新仓。
4. **SL/TP**：距离 = `StopLoss_ × point`、`TakeProfit_ × point`，从**实际开仓价**算（买：Ask=开盘价+点差；卖：Bid=开盘价）。买单 SL/TP 由 Bid 触发、卖单由 Ask 触发。参数为 0 表示不设。同一根K线内 SL 和 TP 都可能触及时，统一按"先 SL"保守处理并在报告注明。`point` 要用 MT5 该品种的 `_Point`（外汇 5 位报价 0.00001 ⇒ 1000 点 = 100 pips；若是加密/指数，1000 点可能小得离谱或大得离谱，需在报告写明所用 point，或另行换算）。
5. **SL/TP 打掉后**：开仓标志已在成功开仓时清零，所以不会在同一信号上立刻再进；时间闸门也阻止同方向同一根K线内二次开仓。⇒ 回测中"止损后等下一个开仓信号"。（唯一例外：开仓标志因已有持仓被挡住而一直为 true、仓位又在同一根K线内被 SL/TP 平掉时，源码会当根补开；这种情况很少，可忽略或单独处理。）
6. **不影响回测的参数**：`Deviation_`（滑点上限，测试器按价成交）、`ORDER_FILLING_FOK`、`LoadHistory`、打印/声音。
7. **影响回测的资金参数**：只有 `MM` 与 `MarginMode`。默认（MM=0.1 且 LOT，或 MM<0）就是固定手数，回测统一按固定 1 单位仓位记收益（或固定 0.1 手），不做复利。若某 EA 默认 MM>0 且 MarginMode≠LOT（FREEMARGIN/BALANCE/LOSS*），说明它按资金比例下单，单独注明。
8. **账户类型**：按净额(netting)语义；不要按对冲账户模拟（对冲账户下这套 Close 函数会变成开反向单）。
9. **EA 启动第一根**：`IsNewBar` 首次返回 true、`Recount=true`，回测起点处会按已有数据立刻算一次信号；回测从指标预热完成（`min_rates_total`）后的第一根K线开始即可。
