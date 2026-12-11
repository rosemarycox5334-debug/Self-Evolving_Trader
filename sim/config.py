"""全局配置。改默认规则就改这里。"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# 数据路径
M15_PATH = Path(r"D:\MT5_K线数据\XAUUSD_M15.parquet")
H1_PATH = Path(r"D:\MT5_K线数据\XAUUSD_H1.parquet")
TICK_DIR = Path(r"D:\MT5_tick数据\tickmonths")
TICK_PRICE_SCALE = 100.0        # tick 里的 bid_p/ask_p 要除以这个数

# 产物路径
SEED_DIR = ROOT / "knowledge" / "seed"
CARDS_DIR = ROOT / "knowledge" / "cards"
EPISODES_DIR = ROOT / "episodes"
EPISODES_CSV = ROOT / "episodes.csv"

# 市场周期（五类）
CYCLES = ["极速上涨", "极速下跌", "上涨通道", "下跌通道", "震荡区间"]

# ---- 周期配置 ----
# 当前周期(主图,逐根决策) 与 大周期(定方向) 的秒数。
# 回测默认 M15 + H1，保持历史行为不变；实盘按所选周期覆盖。
BASE_TF_SEC = 900       # 当前周期每根秒数（M15=900）
HIGH_TF_SEC = 3600      # 大周期每根秒数（H1=3600）
BASE_TF_LABEL = "M15"   # 显示用；品种不告诉 AI，但周期可以
HIGH_TF_LABEL = "H1"

# 当前周期 -> 自动配的大周期（币安 interval 名）
TF_PAIR = {
    "1m": "15m", "5m": "30m", "15m": "1h", "30m": "2h", "1h": "4h", "4h": "1d",
}
TF_SECONDS = {"1m": 60, "5m": 300, "15m": 900, "30m": 1800, "1h": 3600,
              "2h": 7200, "4h": 14400, "1d": 86400}

def set_timeframe(base_interval: str):
    """实盘切周期时调用：设置 BASE/HIGH 的秒数与标签。"""
    global BASE_TF_SEC, HIGH_TF_SEC, BASE_TF_LABEL, HIGH_TF_LABEL
    high_interval = TF_PAIR.get(base_interval, "1h")
    BASE_TF_SEC = TF_SECONDS[base_interval]
    HIGH_TF_SEC = TF_SECONDS[high_interval]
    BASE_TF_LABEL = base_interval
    HIGH_TF_LABEL = high_interval
    return high_interval

# 预设品种（也可手动输入，程序会去币安核对）
PRESET_SYMBOLS = ["XAUUSDT", "XAGUSDT", "BTCUSDT", "ETHUSDT", "SOLUSDT"]

# 训练期 / 测试期切分（按 K 线收盘时间，秒级 Unix）
# 用户设定：训练和测试都用 2026，不分期，全部算训练期（能写卡）
import datetime as _dt
def _ts(y, m=1, d=1):
    return int(_dt.datetime(y, m, d, tzinfo=_dt.timezone.utc).timestamp())
TRAIN_END = _ts(2027, 1, 1)     # < 这个时间 = 训练期（2026 全在内）
TEST_START = TRAIN_END          # >= 这个时间 = 测试期

# 抽行情只在这个时间窗内随机挑开局点（固定 2026）
SAMPLE_START = _ts(2026, 1, 1)
SAMPLE_END = _ts(2027, 1, 1)

# 一局参数
WARMUP_BARS = 200               # AI 开局先看多少根（给出上下价和周期）
MAX_BARS = 80                   # 碰到区间后，一局最多走多少根
ATR_PERIOD = 14
ATR_MULT = 1.0                  # 区间宽度 = 上/下价 ± ATR_MULT * ATR（带宽 = 2*ATR_MULT*ATR；用户定：各 1 个 ATR）
MIN_TP1_ATR = 3.0               # TP1 距入场至少这么多个 ATR；不够则打回让 AI 重选（用户定：3 个 ATR）
MAX_TP1_RETRY = 2               # TP1 不够时最多重试几次；仍不够则保持 AI 的决策
ZONE_LEAVE_ATR = 1.0            # 价格离区间超过这么多 ATR 且无单无仓 -> 结束
CONTEXT_BARS = 100              # 每次决策给 AI 看的 M15 K 线根数（也是经验卡里存的根数）
H1_CONTEXT_BARS = 80            # 每次决策给 AI 看多少根"已收盘"的 H1（大周期，防未来函数）

# 换区间：价格走远时让 AI 重新给上下价
REZONE_LEAVE_ATR = 2.0          # 收盘离开当前区间这么多 ATR（且无单无仓）-> 换区间
MAX_REZONE = 3                  # 一局最多换几次区间，超过则结束（未成交）

# 跳过（AI 判铁丝网/没机会，主动快进 N 根再重判）
SKIP_MIN = 5                    # AI 给的跳过根数下限（夹住）
SKIP_MAX = 50                   # 上限
MAX_SKIP = 5                    # 一局最多跳几次，超过则作废

# 经验卡
CARDS_PER_SIDE = 30            # 发卡：盈利最多30 + 亏损最多30（不随机抽，发现有的）
CARD_WIN_R = 0.0                # R > 这个值 = 赢卡
CARD_LOSS_R = 0.0              # R < 这个值 = 亏卡（R==0 不发）
COMPRESS_TRIGGER = 45          # 某周期盈利卡或亏损卡攒到这个数 -> 压缩一次
COMPRESS_KEEP = 30            # 压缩后每侧留几张（让 AI 选）
OVERLAP_EXCLUDE_DAYS = 3        # 发卡时排除与当前局时间窗前后各 N 天重叠的卡
COMPRESSED_OUT_DIR = CARDS_DIR / "compressed_out"   # 被压缩掉的卡归档到这里（不删）
COMPRESS_LOG = CARDS_DIR / "_compress_log.jsonl"     # 每次压缩记录：留谁删谁+AI理由
# 经验卡里的 K 线（大小周期都一样）：共看 CARD_HIST_BARS 根，
# 最近 CARD_RAW_BARS 根存原始数据(开高低收ema20量)，更早的那几十根只存程序算出的"关键结构"。
# 决策看的实时行情不受影响,仍是 CONTEXT_BARS/H1_CONTEXT_BARS。
CARD_HIST_BARS = 100
CARD_RAW_BARS = 20
CARD_PIVOT_ATR = 1.5            # 摆动高低点：和上一个摆动点至少差这么多个 ATR 才算
CARD_PIVOT_MAX = 6              # 最多列几个摆动点（取最近的）
CARD_VOL_SPIKE = 2.0            # 放量：成交量 >= 均量的这么多倍
CARD_VOL_MAX = 3                # 最多列几根放量的
CARD_AFTER_MAX = 10             # "之后发生了什么"最多列几步

# 成交：点差/滑点/手续费先不考虑
# 同一根 K 线里同时碰到止损和止盈时，用 tick 判断谁先到
USE_TICK_FOR_SAME_BAR = True
