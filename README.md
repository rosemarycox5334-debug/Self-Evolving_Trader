# Self-Evolving_Trader

AI 在行情里反复练习价格行为交易（Al Brooks 体系），自己积累经验、越练越好。
**不改模型权重，只改经验库（经验卡）。** 一套引擎两条线：

1. **回测**：在 2026 年历史 M15 行情里抽一段，AI 逐根决策，局后把关键决策存成经验卡。
2. **实战看盘**：使用币安现货（默认）、币安合约、MT5 或 TradingView 行情，同样的流程，**不真下单**，成交和出场按收盘 K 线模拟。

**币安现货**：默认使用 `XAUTUSDT`，直连官方公开市场数据 `https://data-api.binance.vision`，不读取系统代理、无需 API Key。网络环境不同，若默认域名不可用会尝试其他官方现货域名，也可通过环境变量 `BINANCE_API_BASE` 指定可用的现货端点。币安合约仍单独使用 U 本位永续接口，不会用现货数据替代。已保存的数据源选择会保留。

**TradingView**：服务所用的 Python 环境执行 `pip install git+https://github.com/rongardF/tvdatafeed.git`，然后在设置里选择 TradingView。默认匿名读取，输入 `OANDA:XAUUSD`、`NYSE:IBM` 或 `SSE:600519` 等 `交易所:品种`；可用性和延迟取决于 TradingView 的匿名行情权限。

**切换 MT5**：在「设置 → 数据源」选择 MT5，按经纪商终端里的完整名称填写品种（如 `XAUUSDm`）。需要在服务使用的 Python 环境安装 `MetaTrader5`（`pip install MetaTrader5`），并打开、登录本机 MT5 终端。未连接或行情不足时会提示错误，可随时切回币安，不会混用两边的行情。挂单热力图和成交量分布（含图上叠加）只使用当前币安市场自己的数据。币安现货和合约模式都可通过同品种的币安合约及期权接口获取持仓量、多空比及期权等 AI 辅助数据；无数据时跳过，不改变主行情来源。MT5 和 TradingView 均不读取币安辅助数据。

模型：DeepSeek（`deepseek/deepseek-v4.1-flash`），走 commandcode 网关。DeepSeek 是文本模型，看不了图。

> 本 README 与 `sim/config.py` 为准。改规则先看 config。

## 一局的流程（回测、实盘一致）

1. **开局 plan**：AI 看最近 200 根（`WARMUP_BARS`）+ 已收盘的大周期，给出：市场周期（五类之一）、上方阻力、下方支撑、可选 `skip`（铁丝网，跳过 5-50 根再重判，一局最多 5 次，超了作废）。
2. 程序用上下价 ± `ATR_MULT`（默认 0.75）× ATR 画出两条区间带。
3. 价格碰到区间带后，**每根新 K 线收盘** AI 选一个动作：hold / place_stop / place_limit / cancel / modify / close。每根收盘只调用一次（加重试）。
4. 一局最多走 `MAX_BARS`=80 根。价格离区间超过 2 ATR 且无单无仓 → 让 AI 换区间（最多 3 次）。
5. 结局：止盈 / 止损 / 超时平仓 / 未成交 / 多次换区间未成交 / 多次跳过无机会。记录 R 值。

周期由 M15 判，大周期（H1）只定方向。

## 市场周期（五类）

极速上涨、极速下跌、上涨通道、下跌通道、震荡区间。

## 规则（已定）

- **下单死规则**：买单 tp1>entry 且 sl<entry，卖单反之；必须给 entry/sl/tp1/tp2。
- **TP1 盈亏比锁 1.0-1.5**：只在越界时由程序移**止损**，不改 tp1。
- **半仓出场**：到 tp1 平一半；剩半仓**保持原止损扛到 tp2，不移保本**（回测 96 局最优出场法）。
- **止损止盈按 K 线结构放，AI 判断**，程序只兜底。提示词明确不要剥头皮。
- **TP1 最小点距** `MIN_TP1_ATR` 默认 3：程序先算好点数（3×当前 ATR）写进提示词，不够打回重挑，最多 2 次，仍不够保持 AI 决策。
- **区间宽度** ≥ `MIN_TP1_ATR`×ATR：不够打回重画最多 2 次，仍太窄 → 当铁丝网跳过（skip=5）。
- 同根 K 线同时碰止损止盈，用 tick 判谁先到（`USE_TICK_FOR_SAME_BAR`）。
- 不考虑点差、滑点、手续费。

## 训练 / 测试

**训练和测试都用 2026 全年，不分期**（`SAMPLE_START/END` 固定 2026，`TRAIN_END`=2027-01-01），所以都能写卡。
不告诉 AI 品种和日期（提示词无"黄金"字样），但会告诉周期标签（如 15m/1h）。

## 经验卡

- 按周期分文件 `knowledge/cards/{五周期}.jsonl`；每张卡存 100 根 M15 + 80 根 H1（带 EMA20）。
- 发给 AI 时截尾：M15 60 根 + H1 50 根（`CARD_SHOW_M15/H1`）；决策时实时行情仍是 100/80。
- 每次决策发盈利卡最多 30 + 亏损卡最多 30（`CARDS_PER_SIDE`），排除与当前局前后各 3 天重叠的卡。
- 某周期某侧攒到 45 张（`COMPRESS_TRIGGER`）→ 压缩一次，AI 选 30 张留下，被压掉的归档到 `knowledge/cards/compressed_out/`（不删），日志 `_compress_log.jsonl`。
- 现状：约 320 张（上涨通道 50 / 下跌通道 74 / 极速上涨 70 / 极速下跌 62 / 震荡区间 64）。"极速下跌缺盈利卡、上涨通道缺亏损卡"是结构性难补。
- 实盘结果写 `episodes_live/` 和 `knowledge/cards_live/`，**不与回测混**；实盘读的是回测卡库。实盘新卡带 `symbol` 字段。
- 三重障碍标签（`sim/labels.py`）：每局自动打 `tb_label / mfe_R / mae_R / mfe_bar / hold_to_time_R`，留作训练模型的客观标签。

## 提示词结构（顺序重要）

**最新行情放在最底部（AI 注意力最高处），不要动。**

- decide 的 user：硬性要求（TP1 最小点距）→ 经验卡 → 大周期 H1（只给已收盘，防未来函数）→ 持仓/挂单状态 → 辅助数据（开关开才有）→ **当前周期 K 线（最后）**。
- plan 的 user：硬性要求（区间最小点距）→ H1 → 辅助数据 → 当前周期 K 线。
- system = 人设/规则 + 全部 seed 资料（`knowledge/seed/` 8 份，只读手写）。
- 重试纠正文字追加在 user 末尾；同根 K 线的多次重试在面板里并成一段，用"── 第 N 次 ──"分隔。

## 目录

```
sim/            回测引擎（实盘共用）
  engine.py       EpisodeRunner（begin/feed）；skip / 换区间 / 出场
  rules.py        TP1 盈亏比锁定
  ai_decider.py   plan/decide 两阶段 + 重试打回 + 流式钩子 + extra_context
  prompt.py       提示词拼装（build_plan_prompt / build_decide_prompt）
  llm.py          DeepSeek 调用、chat_stream、extract_json、base/model/key 覆盖
  cards.py        经验卡抽取 / 发卡 / AI 压缩 / 归档
  labels.py       三重障碍标签；runner.py 批量并行；targeted.py 按周期定向跑
  data.py         读 parquet、ATR/EMA20（无未来函数）、H1_PROVIDER 钩子
  config.py       全部默认参数（改规则先看这里）
  dummy_decider.py 假 AI 回测基准；backtest_exit.py 出场法回测；report.py / labels_report.py / cards_stat.py 汇总
web/            实战看盘
  server.py       FastAPI，只绑 127.0.0.1:8777
  live.py         LiveEngine：行情轮询线程 + AI 决策线程 + SSE 流式 + 配置读写 + 落盘（_finalize / _check_labels）
  binance_feed.py K 线 / 价格；orderflow.py 订单流 + 期权；heat.py 挂单热力图 + 成交量分布
  static/         index.html、app.js、style.css、bg.js、vendor/lightweight-charts 4.2.3
viz/            回测回放器（serve.py + replay.html）
knowledge/      seed/ cards/ cards_live/
episodes/       回测局 97 个；episodes_live/ 实盘局（目前 0 个，端到端路径尚未验证）
```

## 数据（本机）

- K 线：`D:\MT5_K线数据\XAUUSD_M15.parquet`、`..._H1.parquet`（到 2026-09；`time` 秒级 Unix）
- tick：`D:\MT5_tick数据\tickmonths\XAUUSD_YYYYMM.parquet`（`ms` 毫秒级；`bid_p`/`ask_p` 为价格×100）

密钥读取顺序：设置页 > 环境变量 `CC_KEY` > `D:\cl\commandcode_key.txt`。**不要读密钥文件内容，不要提交。**

## 实战看盘

- 币安 USDⓈ-M 公开接口，无需 key。预设 XAUUSDT/XAGUSDT/BTCUSDT/ETHUSDT/SOLUSDT，也可手填（程序核对合约存在）。周期 5m/15m/30m/1h/4h，大周期自动配。
- 页面：顶栏品种+周期+价格+AI 状态+收盘倒计时；M15 主图 + H1 小图 + 右栏（决策/持仓/时间线/设置）。切换品种/周期只在设置页做。不显示战绩、今日 R、MT5 灯。
- 两个 AI 辅助开关（独立）：**订单流/期权辅助**（持仓量变化、主动买卖量、多空占比、期权墙、Max Pain、Put/Call、IV；期权接口用 `underlyingAsset=XAU`）；**热力图/成交量辅助**（挂单墙、现价±1ATR 挂单量比、成交量分布 POC/价值区）。原则：只给数字和中性描述、不下结论，取不到的部分自动跳过。
- 图上两层（可单独关）：挂单热力图（每 10 秒快照，青=买、红=卖）；成交量分布（近 72 小时 1 分钟 K 线估算，POC 金线）。
- 存盘（重启不丢，均在 .gitignore）：设置值 `web/.live_settings.json`；热力图分钟桶 `web/.heat_cache.jsonl`（保留 48 小时）；模型自定义 `web/.model_cfg.json`。

接口：`/api/state`（1s 轮询）、`/api/bars`、`/api/heat?since=`、`/api/trace`（最近一次发给 AI 的全文）、`/api/stream`（SSE）、`/api/config`（GET/POST）、`/api/toggle`、`/api/switch`、`/replay/`。

## 运行

```powershell
cd D:\cl\Self-Evolving_Trader

# 实战看盘（长期运行建议自己在终端起）
python -m web.server          # http://127.0.0.1:8777/

# 改了 .py 必须重启；只改 static 前端不用重启，但把 index.html 里 ?v= 加 1

# 回测
python -m sim.runner 6 1000 --parallel      # 并行跑 6 局，种子从 1000 起
python -m sim.runner 3 2000                 # 串行跑 3 局
python -m sim.targeted smart 6 2            # 按缺口最大的周期定向跑（每批 6 局，共 2 批）
python -m sim.dummy_decider                 # 假 AI 回测基准
python viz\serve.py                         # 回放器（先停掉实战服务，端口相同）
```

**回测基准**：改引擎/规则后 `python -m sim.dummy_decider` 应仍输出 `有结果局数: 181  平均R: 0.499  赢: 104  亏: 77`（假 AI 不走提示词；变了说明引擎行为变了）。

## 战绩与已知问题（小样本，非定论）

- 97 局回测（纯 2026、旧出场法）：成交 96 局，45 赢 / 51 亏，平均 R +0.16，总 R +15.28。
- 三重障碍体检：平均实得 R +0.16，但"拿到局末"平均 R +0.98，51/96 局平早了 → 改成"剩半仓扛原止损到 tp2"。**该新出场法只用回测数据验证过，未用真 AI 重跑验证。**
- **实盘一局从头到尾还没真正跑完过**（`episodes_live/` 为空）。实盘结束→落盘→写 `cards_live`→补标签这条路径（`_finalize` / `_check_labels`）尚未端到端验证，第一次有局结束时请盯一下。
- 辅助数据是否有帮助**未评估**（勾上就用，不对比）。
- 币安限制：挂单深度每次最多 1000 档（黄金约覆盖现价上下 16 点，BTC 约 ±100 点）；不给历史挂单（热力图只能从服务启动起攒）；不提供清算热力图；成交量分布是 K 线估算，非逐笔。

## 先不做

- 点差、滑点、手续费先不考虑。
- GRPO 先不做（等有显卡）。学习只靠经验库。
