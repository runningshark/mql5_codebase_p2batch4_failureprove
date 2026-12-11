# 第 42 批规则（list_42.json，25 个：18 个测 / 7 个不测）

统一做法照 GUIDE.md 和 TRADEALGO.md：全部是 Kositsin 的 Exp_ 系列（TradeAlgorithms.mqh）。只用已收盘 K 线：指标周期第 j 根收盘出信号（SignalBar=1），第 j+1 根开盘先平后开。净额账户：同向已有仓不再开，反向仓没被平掉不开新仓。用 *_M / *_M1（按 magic）函数或 Duplex 的，多单、空单各自一本账（exp_duplex）。止损止盈 StopLoss_/TakeProfit_ 默认 1000/2000 points（5 位报价）÷10 = 100/200 个 4 位点；1 点 = ATR14/PTS[周期]，H3/H6/H8/H12 用最近已收盘 H4 的 ATR14/25。止损止盈从实际开仓价算，交给 sim（同一分钟都碰到算止损）。MM、MMRec（亏损后减手数）一律忽略。没有移动止损。

几种信号写法（下面各 EA 直接引用）：
- **颜色型**：第 j 根颜色属于多方 → 平空，且第 j−1 根不属于多方 → 开多；空方对称。
- **主线/信号线型**：主线[j] > 信号[j] → 平空，且前一根 主线 < 信号（"严格"）或 ≤（"非严格"）→ 开多；反之对称。
- **斜率转折型**（CopyBuffer 3 根）：v[j] > v[j−1] → 平空，且 v[j−1] < v[j−2] → 开多；反之对称；相等什么都不做。
- **箭头 + 趋势线型**（NRTR、MaChannel）：SignUp 箭头 → 开多并平空，SignDown → 开空并平多；另外本根有 TrendUp 线 → 平空，有 TrendDown 线 → 平多。
- **箭头型（带回溯平仓）**：买箭头 → 开多平空，卖箭头 → 开空平多；本根没箭头时往前找最近一个箭头，按它的方向平反向仓。

## 测

- **X22391 Exp_Skyscraper_Fix_ColorAML_X2MACandle_MMRec（mt5 22391，H4）**：三套独立系统，每套多空各一个 magic（6 本账），止损 100、止盈 200 点（4/8 个 H4 ATR）。A = Skyscraper_Fix(Length 10, Kv 0.9, High/Low) 颜色线（缓冲 5，0 多 / 1 空），颜色型；B = ColorAML(Fractal 6, Lag 7) 颜色（缓冲 1，2 升 / 0 降），颜色型。A、B 的指标和开平规则与已测 22346 逐行相同（指标翻译照抄第 39 批，含"Step 不按 _Point 取整""AML 平滑从价格起步"两处近似）。C = X2MACandle(SMA12 → JJMA5 相位 15，Gap 10) 颜色（缓冲 4，2 升 / 0 降），颜色型；指标照抄第 38 批（22392）：Gap=10 源码直接拿价格差比较、外汇上恒成立，所以烛体开盘 = 上一根平滑收盘，颜色 = 平滑收盘的斜率。和已测的区别：22346 只有 A、B；22392 的 C 在 H6，这里 H4。MMRec 忽略。
- **X22300 Exp_JFatlCandle_MMRec（mt5 22300，H12）**：JFatl(Length 5, Phase 100) = FATL 39 抽头 FIR（从第 38 根起）→ JJMA(5, 100, begin 38)；JFatlCandle 对开盘、收盘各算一条，颜色（缓冲 4）开 < 收 → 2、开 > 收 → 0、相等 → 1。颜色型（2 多 / 0 空），多空按 magic 两本账。止损 100、止盈 200 点（4/8 个 H4 ATR）。H12 按服务器零点对齐。MMRec 忽略。
- **X18526 Exp_XROC2_VG_X2（mt5 18526，H6 定趋势 + M30 进场）**：XROC2_VG(ROCType MOM)：快线 = JJMA5(相位 15)(收 − 收[8])（begin 9），慢线 = JJMA5(收 − 收[14])（begin 15）。H6 新 K 线时用刚收盘那根：快 > 慢 → Trend +1，< → −1，相等 → 0。每根 M30 收盘：Trend<0 → 平多，且 M30 快线下穿慢线（前 ≥、本 <）→ 开空；Trend>0 → 平空，且上穿（前 ≤、本 >）→ 开多。小周期信号平仓开关默认 false（不用）。止损 100、止盈 200 点（M30 ATR 16.7/33.3 倍）。
- **X16341 Exp_ColorXvaMA_Digit（mt5 16341，H8）**：X = EMA15(收)；用 3 根前、1 根前的 X（XLength/4=3、/8=1、/12=1）：vel = X−X₃，acc = X−2X₃+X₁，aaa = X−3X₃+3X₁−X₁，vama = X+vel+acc/2+aaa/6；JJMA(5, 相位 100, begin 0)；按 _Point·10² = 10 个 4 位点取整（用当根的 P，前后两值同一单位）。颜色：取整后升 1、降 0、不变沿用。颜色型（1 多 / 0 空）。止损 100、止盈 200 点（4/8 个 H4 ATR）。H8 按服务器零点对齐。近似：环形缓冲里开头没写过的格子按 0（只影响最初几根，预热期内）。
- **X19647 Exp_XDidi_Index_Cloud_Duplex（mt5 19647，H4）**：XDidi_Index_Cloud：Up = SMA3/SMA8、Dn = SMA20/SMA8（收盘）。多单簿：Up > Dn 且前一根 Up ≤ Dn → 开多，Up < Dn → 平多；空单簿：Up < Dn 且前一根 Up ≥ Dn → 开空，Up > Dn → 平空（源码空单平仓开关误用 L_PosClose，默认都 true，无影响）。止损 100、止盈 200 点（4/8 ATR）。
- **X15619 Exp_MaChannel（mt5 15619，H1）**：MaChannel(T3, 8, 相位 15)，Renge 用指标默认 600 points = 60 个 4 位点（÷10），oneWay=true：up = T3(最高价) + 60 点，down = T3(最低价) + 60 点（**源码下轨也是 +Renge，照字面**）；上一根多头时 down 不许下降，空头时 up 不许上升；最高 > up → 多，否则最低 < down → 空。箭头 + 趋势线型。止损 100、止盈 200 点（8.3/16.7 个 H1 ATR）。照字面的后果：几乎一直是空头，偶尔最高价冲破（只降不升的）上轨才出一次多头箭头，下一根通常立刻转回空头。
- **X15010 Exp_CCI_Histogram（mt5 15010，H4）**：MT5 iCCI(14, 收盘)；颜色 CCI > 100 → 0，< −100 → 2，其余 1。颜色型（0 多 / 2 空）：CCI 刚升破 100 → 开多，CCI > 100 → 平空；刚跌破 −100 → 开空，CCI < −100 → 平多。止损 100、止盈 200 点（4/8 ATR）。
- **X20794 Exp_AbsolutelyNoLagLwma（mt5 20794，H4）**：AbsolutelyNoLagLwma(7, 收盘) = LWMA7(LWMA7(收))，颜色 2 升 / 0 降 / 1 平（指标与已测 20976、21363、22392 用的同一文件）。颜色型（2 多 / 0 空）。止损 100、止盈 200 点。和已测的区别：20976 是 H6+M30 的 X2 版，21363/22392 是组合版，这里是单独 H4。
- **X14463 Exp_ColorMETRO_Stochastic（mt5 14463，H8）**：iStochastic(5,3,3,SMA,Low/High) 的**信号线**（指标源码就是复制缓冲 1）做 METRO 阶梯：快步 5、慢步 15（递推照第 35 批 ColorMETRO，初值 ±999999），缓冲 0 = 快线、1 = 慢线。主线/信号线型（非严格：前一根快 ≤ 慢）。止损 100、止盈 200 点（4/8 个 H4 ATR）。H8 按服务器零点对齐。
- **X14065 Exp_ColorZerolagDeMarker（mt5 14065，H3）**：Fast = 0.05·DeM8 + 0.10·DeM21 + **0.10**·DeM34（源码误用 Factor2，照字面）+ 0.26·DeM55 + 0.43·DeM89（MT5 iDeMarker = SMA(DeMax)/(SMA(DeMax)+SMA(DeMin))，分母 0 时沿用上一值）；Slow 从第 269 根起，首值 Fast/15，之后 Slow = Fast/15 + Slow前·14/15。主线/信号线型（严格：前一根 Fast < Slow 才开多）。止损 100、止盈 200 点（4/8 个 H4 ATR）。H3 按服务器零点对齐（bars(D, 3H, SRV)），1 点用最近已收盘 H4 的 ATR14/25，tf 记 "H3"。
- **X15781 Exp_iStochKomposter（mt5 15781，H1）**：iStochastic(5,3,3) 主线上穿 30（本 > 30、前 ≤ 30）→ 买箭头，下穿 70（本 < 70、前 ≥ 70）→ 卖箭头。箭头型（带回溯平仓）。止损 100、止盈 200 点（8.3/16.7 个 H1 ATR）。
- **X21794 Exp_ColorXPWMA_Digit_NN3_MMRec（mt5 21794）**：ColorXPWMA_Digit，EA 传 iPeriod=1（PWMA 就是收盘价）→ SMA5（begin 1）→ 按 10 个 4 位点取整；颜色升 2、降 0、不变沿用。三套系统、每套多空两个 magic：A H8 止损 300 / 止盈 1000 点（12/40 个 H4 ATR），B H4 200/600（8/24 ATR），C H1 100/300（8.3/25 ATR）。颜色型（2 多 / 0 空）。MMRec 忽略。三套的交易合在一个函数里，tf 字段按各自周期记。
- **X13628 Exp_FineTuningMA（mt5 13628，H4）**：FineTuningMA(10, rank 2/2/2, shift 1/1/1, 典型价)：权重公式照源码算，默认 shift=1 时全部相等 ⇒ 典型价 10 根 SMA。斜率转折型（严格）。止损 100、止盈 200 点（4/8 ATR）。
- **X16015 Exp_i-CAi_StDev（mt5 16015，H4）**：xma = SMA12(收)（begin 1），stdev = √(Σ(价−xma[t])²/12)；CAi：prev = 上一根 CAi（21 根以后），(prev−xma)² < stdev² 时 k=0，否则 k = 1 − stdev²/(prev−xma)²，CAi = prev + k(xma−prev)。d = CAi 一阶差分，S = 最近 9 个 d 的总体标准差。开仓用默认 POINT 模式：d > 1.5S（Bulls1 或 Bulls2）→ 开多，d < −1.5S → 开空；平仓用默认 DIRECT 模式：CAi 下降 → 平多，上升 → 平空。止损 100、止盈 200 点。源码 NormalizeDouble(_Digits+2) 舍入忽略。
- **X15245 Exp_NRTR（mt5 15245，H1）**：NRTR(period 10, iDig 0)，按收盘：dK = 10 根平均(最高−最低)。源码把它除以 10^(EURUSD 位数−本品种位数−iDig)（外汇上 = 1，即 dK 就是价格差，乘在价格上当比例用）；这里换成 平均振幅/收盘（和第 37 批 NRTR_extr 同口径）。多头：price = max(price, 收)、value = max(value, price(1−dK))，收 < value → 转空（price=收、value=收(1+dK)）；空头对称。箭头 + 趋势线型。止损 100、止盈 200 点（8.3/16.7 个 H1 ATR）。
- **X21540 Exp_AbsolutelyNoLagLwma_Range_Channel_Tm_Plus（mt5 21540，H4）**：上线 = LWMA7(LWMA7(最高))、下线 = LWMA7(LWMA7(最低))；颜色：收 > 上线 → 3（阳/平）或 2（阴），收 < 下线 → 0（阴/平）或 1（阳），否则 4。颜色型（{2,3} 多 / {0,1} 空）。TimeTrade：持仓满 nTime = 960 分钟在第 960 分钟开盘价平仓。止损 100、止盈 200 点（4/8 ATR）。
- **X14425 Exp_Loco（mt5 14425，H8）**：Loco(Length 1, 收盘)：价 > 前值且 1 根前价也 > 前值 → 值 = max(前值, 价·0.999)、颜色 0；都 < → min(前值, 价·1.001)、颜色 1；否则按价在前值之上/下翻成 价·0.999（0）/价·1.001（1）。价恰好等于前值时源码不写颜色，这里沿用上一根。颜色型（0 多 / 1 空）。止损 100、止盈 200 点（4/8 个 H4 ATR）。H8 按服务器零点对齐。
- **X15780 Exp_Chaikin_Volatility_Stochastic（mt5 15780，H4）**：xr = EMA10(最高−最低)；最近 5 根（含本根）xr 的随机值 (xr−min)/(max−min)（分母 0 → 0）；Ind = 100·LWMA5(随机值)；触发线 = 前一根 Ind。主线/信号线型（严格）——等价于 Ind 由降转升开多、由升转降开空。止损 100、止盈 200 点（4/8 ATR）。

## 不测

- 16359 Exp_AFL_WinnerV2：指标是成交量加权价格（tick volume），按规定要成交量的不测。
- 21969 Exp_Iin_MA_Signal_MMRec：和已测 21886 指标、开平规则、周期、止损止盈都相同，只多 MMRec 手数管理和 magic（多空不会同时持仓，结果相同），算重复。
- 22372 Exp_Skyscraper_Fix_ColorAML_MMRec：和已测 22346 的两个指标逐字相同、EA 只多 MMRec 手数管理，算重复。
- 21979 Exp_XRSI_Histogram_Vol_Direct、21980 Exp_XCCI_Histogram_Vol_Direct、22260 Exp_XDeMarker_Histogram_Vol_Direct：指标 = 振荡器 × tick volume 再平滑，要成交量，不测。
- 21793 Exp_UltraMFI_MMRec：基于 MFI（要成交量），不测。
