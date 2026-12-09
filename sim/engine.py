"""一局引擎：抽行情、画区间、逐根推进、挂单/撤单/成交、算 R。

AI 决策通过 Decider 接口注入，引擎不关心 AI 怎么来的。
点差/滑点/手续费先不考虑：买卖都用同一价。
"""
from __future__ import annotations
import random
from dataclasses import dataclass, field, asdict
from typing import Protocol
import numpy as np
import pandas as pd

from . import config as C
from . import data as D


# ---------- 决策协议 ----------

@dataclass
class ZonePlan:
    """开局 AI 给出的上下价和周期。"""
    cycle: str
    upper: float          # 上方价（阻力）
    lower: float          # 下方价（支撑）
    reason: str = ""


@dataclass
class BarDecision:
    """逐根决策。action 之一：
    hold（不动）/ place_stop（挂突破单）/ place_limit（挂限价单）/
    cancel（撤单）/ modify（改止损止盈）/ close（平仓）。
    """
    action: str
    side: str = ""        # buy / sell（下单时必填）
    entry: float = 0.0
    sl: float = 0.0
    tp: float = 0.0
    reason: str = ""
    cycle: str = ""       # 这一根 AI 判断的周期


class Decider(Protocol):
    def plan(self, warmup: pd.DataFrame) -> ZonePlan: ...
    def decide(self, ctx: pd.DataFrame, state: "EpisodeState") -> BarDecision: ...


# ---------- 订单与持仓 ----------

@dataclass
class Order:
    kind: str             # stop / limit
    side: str             # buy / sell
    entry: float
    sl: float
    tp: float

@dataclass
class Position:
    side: str
    entry: float
    sl: float
    tp: float


@dataclass
class EpisodeState:
    pending: Order | None = None
    position: Position | None = None
    risk: float = 0.0     # 入场时 |entry-sl|，用于算 R


# ---------- 一局 ----------

@dataclass
class Episode:
    episode_id: str
    start_index: int
    real_time_start: int
    cycle: str
    upper: float
    lower: float
    atr: float
    zone_plan_reason: str = ""
    steps: list = field(default_factory=list)
    result_R: float | None = None
    outcome: str = ""     # 止盈 / 止损 / 超时平仓 / 未触发作废
    review: str = ""


def _touches_zone(bar, upper_band, lower_band) -> bool:
    """K 线是否进入上带或下带区间。"""
    lo, hi = bar["low"], bar["high"]
    up_lo, up_hi = upper_band
    dn_lo, dn_hi = lower_band
    hit_up = lo <= up_hi and hi >= up_lo
    hit_dn = lo <= dn_hi and hi >= dn_lo
    return hit_up or hit_dn


def _fill_pending(order: Order, bar) -> bool:
    """挂单在这根 K 线是否成交（用 OHLC 判断）。"""
    lo, hi = bar["low"], bar["high"]
    if order.kind == "stop":
        if order.side == "buy":
            return hi >= order.entry
        return lo <= order.entry
    else:  # limit
        if order.side == "buy":
            return lo <= order.entry
        return hi >= order.entry


def _exit_hit(pos: Position, bar, bar_time: int):
    """持仓在这根 K 线是否触及止损或止盈。
    返回 (exit_price, outcome) 或 None。
    同一根同时触及时，用 tick 判断谁先到。"""
    lo, hi = bar["low"], bar["high"]
    if pos.side == "buy":
        hit_sl = lo <= pos.sl
        hit_tp = hi >= pos.tp
    else:
        hit_sl = hi >= pos.sl
        hit_tp = lo <= pos.tp

    if hit_sl and hit_tp:
        first = _which_first_by_tick(pos, bar_time)
        if first == "sl":
            return pos.sl, "止损"
        return pos.tp, "止盈"
    if hit_sl:
        return pos.sl, "止损"
    if hit_tp:
        return pos.tp, "止盈"
    return None


def _which_first_by_tick(pos: Position, bar_time: int) -> str:
    """同根 K 线同时触及止损止盈，用 tick 找先碰到的那个。缺 tick 时保守按止损先。"""
    if not C.USE_TICK_FOR_SAME_BAR:
        return "sl"
    seg = D.ticks_in_bar(bar_time)
    if seg is None:
        return "sl"
    px = seg["bid"].values  # 不含点差，bid/ask 近似，取 bid
    for p in px:
        if pos.side == "buy":
            if p <= pos.sl:
                return "sl"
            if p >= pos.tp:
                return "tp"
        else:
            if p >= pos.sl:
                return "sl"
            if p <= pos.tp:
                return "tp"
    return "sl"


def pick_start(df: pd.DataFrame, rng: random.Random, train_only=True) -> int:
    """随机挑一个开局点（warmup 之后还要留够推进空间）。"""
    lo = C.WARMUP_BARS + C.ATR_PERIOD + 1
    hi = len(df) - C.MAX_BARS - 2
    for _ in range(200):
        i = rng.randint(lo, hi)
        ts = int(df["time"].iloc[i])
        if train_only and not D.is_train(ts):
            continue
        if np.isnan(df["atr"].iloc[i]):
            continue
        return i
    raise RuntimeError("找不到合适的开局点")


def run_episode(df: pd.DataFrame, decider: Decider, episode_id: str,
                rng: random.Random, train_only=True) -> Episode:
    i0 = pick_start(df, rng, train_only)
    warmup = df.iloc[i0 - C.WARMUP_BARS:i0].reset_index(drop=True)
    plan = decider.plan(warmup)
    atr = float(df["atr"].iloc[i0])
    half = C.ATR_MULT * atr
    upper_band = (plan.upper - half, plan.upper + half)
    lower_band = (plan.lower - half, plan.lower + half)

    ep = Episode(
        episode_id=episode_id, start_index=i0,
        real_time_start=int(df["time"].iloc[i0]),
        cycle=plan.cycle, upper=plan.upper, lower=plan.lower,
        atr=atr, zone_plan_reason=plan.reason,
    )
    state = EpisodeState()

    engaged = False  # 是否已碰到区间、开始逐根分析
    for step in range(C.MAX_BARS):
        j = i0 + step
        bar = df.iloc[j]
        bar_time = int(bar["time"])

        if not engaged:
            if _touches_zone(bar, upper_band, lower_band):
                engaged = True
            else:
                # 离区间太远且无单无仓 -> 这局作废
                mid = (plan.upper + plan.lower) / 2
                if abs(bar["close"] - mid) > (abs(plan.upper - plan.lower) / 2 + C.ZONE_LEAVE_ATR * atr) \
                        and state.pending is None and state.position is None:
                    ep.outcome = "未触发作废"
                    return ep
                continue

        # 先判已有持仓是否止损止盈（持仓在本根之前就已存在，本根极值可判）
        if state.position is not None:
            hit = _exit_hit(state.position, bar, bar_time)
            if hit is not None:
                exit_px, outcome = hit
                ep.result_R = _r_value(state.position, exit_px, state.risk)
                ep.outcome = outcome
                ep.steps.append(_snap(j, bar, state, BarDecision("auto_exit"),
                                      extra={"exit": exit_px, "outcome": outcome}))
                return ep

        # 再判挂单是否成交。成交发生在本根内，本根极值不能再用来判出场
        # （避免偷看成交后同根走势）；从下一根起才检查出场。
        if state.position is None and state.pending is not None and _fill_pending(state.pending, bar):
            o = state.pending
            state.position = Position(o.side, o.entry, o.sl, o.tp)
            state.risk = abs(o.entry - o.sl)
            state.pending = None
            ep.steps.append(_snap(j, bar, state, BarDecision("filled"),
                                  extra={"filled_at": o.entry}))
            continue

        # 逐根决策（基于到当前根为止的上下文）
        ctx = df.iloc[max(0, j - C.CONTEXT_BARS + 1):j + 1].reset_index(drop=True)
        dec = decider.decide(ctx, state)
        _apply_decision(dec, state)
        ep.steps.append(_snap(j, bar, state, dec))

    # 走满 MAX_BARS 还没出场
    if state.position is not None:
        last = df.iloc[i0 + C.MAX_BARS - 1]
        exit_px = float(last["close"])
        ep.result_R = _r_value(state.position, exit_px, state.risk)
        ep.outcome = "超时平仓"
    else:
        ep.outcome = "未成交超时"
    return ep


def _apply_decision(dec: BarDecision, state: EpisodeState):
    a = dec.action
    if a == "place_stop" and state.position is None:
        state.pending = Order("stop", dec.side, dec.entry, dec.sl, dec.tp)
    elif a == "place_limit" and state.position is None:
        state.pending = Order("limit", dec.side, dec.entry, dec.sl, dec.tp)
    elif a == "cancel":
        state.pending = None
    elif a == "modify" and state.position is not None:
        if dec.sl:
            state.position.sl = dec.sl
        if dec.tp:
            state.position.tp = dec.tp
    elif a == "close" and state.position is not None:
        # 平仓在引擎外无价，用下一根开盘近似；这里标记，实际出场在 run 循环更合适
        pass
    # hold: 什么都不做


def _r_value(pos: Position, exit_px: float, risk: float) -> float:
    if risk <= 0:
        return 0.0
    if pos.side == "buy":
        return (exit_px - pos.entry) / risk
    return (pos.entry - exit_px) / risk


def _snap(j, bar, state, dec: BarDecision, extra=None):
    return {
        "bar_index": int(j),
        "bar": [float(bar["open"]), float(bar["high"]), float(bar["low"]), float(bar["close"])],
        "pending": asdict(state.pending) if state.pending else None,
        "position": asdict(state.position) if state.position else None,
        "decision": asdict(dec),
        "extra": extra or {},
    }
