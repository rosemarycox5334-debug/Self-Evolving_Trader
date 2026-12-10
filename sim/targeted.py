"""下跌段定向：只在 2026 的下跌行情段挑开局点，跑局填满 极速下跌/下跌通道 的卡。

下跌段判定（M15，warmup 窗口末端那根）：
- 收盘在 EMA20 下方
- EMA20 本身向下（近 20 根斜率为负）
- 近 N 根里多数收盘在 EMA20 下方
这样 AI 大概率判成 极速下跌 或 下跌通道。
"""
from __future__ import annotations
import random
import numpy as np
from . import config as C, data as D


def is_downtrend_at(df, i: int, lookback: int = 20) -> bool:
    """判断第 i 根(开局点)之前是不是下跌段。只用 i 之前的数据,无未来函数。"""
    if i < C.WARMUP_BARS or np.isnan(df["ema20"].iloc[i]):
        return False
    seg = df.iloc[i - lookback:i]
    ema = seg["ema20"].values
    close = seg["close"].values
    if np.isnan(ema).any():
        return False
    ema_down = ema[-1] < ema[0]                       # 均线向下
    below = (close < ema).mean() >= 0.6               # 多数收盘在均线下
    last_below = close[-1] < ema[-1]                  # 当前在均线下
    return bool(ema_down and below and last_below)


def pick_downtrend_start(df, rng: random.Random) -> int:
    """在 2026 下跌段里随机挑一个开局点。"""
    lo = C.WARMUP_BARS + C.ATR_PERIOD + 1
    hi = len(df) - C.MAX_BARS - 2
    s_lo, s_hi = C.SAMPLE_START, C.SAMPLE_END
    cand = []
    for _ in range(4000):
        i = rng.randint(lo, hi)
        ts = int(df["time"].iloc[i])
        if not (s_lo <= ts < s_hi):
            continue
        if is_downtrend_at(df, i):
            return i
        cand.append(i)
    raise RuntimeError("2026 下跌段里找不到开局点")


def count_downtrend_points(df) -> int:
    """统计 2026 里有多少根满足下跌段(供预估)。"""
    s_lo, s_hi = C.SAMPLE_START, C.SAMPLE_END
    lo = C.WARMUP_BARS + C.ATR_PERIOD + 1
    hi = len(df) - C.MAX_BARS - 2
    n = 0
    for i in range(lo, hi):
        ts = int(df["time"].iloc[i])
        if s_lo <= ts < s_hi and is_downtrend_at(df, i):
            n += 1
    return n


def cards_need(cycles=("极速下跌", "下跌通道")) -> dict:
    """返回每个周期还缺多少盈利/亏损卡(到 CARDS_PER_SIDE)。"""
    from . import cards
    need = {}
    for cyc in cycles:
        cs = cards.load_cards(cyc)
        w = sum(1 for c in cs if c["result"]["R"] > 0)
        l = sum(1 for c in cs if c["result"]["R"] < 0)
        need[cyc] = {"win_need": max(0, C.CARDS_PER_SIDE - w),
                     "loss_need": max(0, C.CARDS_PER_SIDE - l),
                     "win": w, "loss": l}
    return need


def all_full(cycles=("极速下跌", "下跌通道")) -> bool:
    n = cards_need(cycles)
    return all(v["win_need"] == 0 and v["loss_need"] == 0 for v in n.values())


if __name__ == "__main__":
    import sys
    df = D.load_m15()
    if len(sys.argv) > 1 and sys.argv[1] == "fill":
        # 定向填满循环：每批并行跑下跌段,直到两周期满 或 到批次上限
        from . import runner
        batch = int(sys.argv[2]) if len(sys.argv) > 2 else 6
        max_batches = int(sys.argv[3]) if len(sys.argv) > 3 else 1
        seed0 = 5000
        for b in range(max_batches):
            print(f"\n=== 定向批 {b+1} (下跌段, {batch}局) ===", flush=True)
            before = cards_need()
            print("跑前缺口:", {k: (v["win"], v["loss"]) for k, v in before.items()}, flush=True)
            runner.run_batch_parallel(batch, base_seed=seed0 + b * 100,
                                      start_picker=pick_downtrend_start)
            after = cards_need()
            print("跑后:", {k: (v["win"], v["loss"]) for k, v in after.items()}, flush=True)
            if all_full():
                print("两周期已填满!", flush=True)
                break
    else:
        n = count_downtrend_points(df)
        print(f"2026 下跌段可用开局点: {n} 个")
        print("当前缺口:", cards_need())
