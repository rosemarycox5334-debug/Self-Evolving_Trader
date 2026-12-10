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
    """开局 AI 给出的上下价和周期。skip>0 表示这段没机会、快进 skip 根再重判。"""
    cycle: str
    upper: float          # 上方价（阻力）
    lower: float          # 下方价（支撑）
    reason: str = ""
    skip: int = 0         # 0=正常做；>0=跳过这么多根 K 线再重新判


@dataclass
class BarDecision:
    """逐根决策。action 之一：
    hold（不动）/ place_stop（挂突破单）/ place_limit（挂限价单）/
    cancel（撤单）/ modify（改止损止盈）/ close（平仓）。
    下单必须给 tp1 和 tp2（tp1 可等于 tp2）；盈亏比由 rules 锁在 [1.0,1.5]。
    """
    action: str
    side: str = ""        # buy / sell（下单时必填）
    entry: float = 0.0
    sl: float = 0.0
    tp1: float = 0.0
    tp2: float = 0.0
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
    tp1: float
    tp2: float

@dataclass
class Position:
    side: str
    entry: float
    sl: float
    tp1: float
    tp2: float
    half_closed: bool = False   # tp1 是否已平掉一半
    realized_R: float = 0.0     # 已平部分贡献的 R（半仓口径）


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
    """处理持仓在这根 K 线的出场推进，支持半仓 tp1 + tp2。
    返回 (done, exit_price_for_log, outcome)：
      done=True 表示整单已出场；done=False 表示还有半仓在场（已平 tp1）。
    """
    lo, hi = bar["low"], bar["high"]

    def touched(price):
        return lo <= price <= hi

    # 未平半仓前：可能本根同时碰 sl 和 tp1
    if not pos.half_closed:
        hit_sl = (lo <= pos.sl) if pos.side == "buy" else (hi >= pos.sl)
        hit_tp1 = (hi >= pos.tp1) if pos.side == "buy" else (lo <= pos.tp1)
        if hit_sl and hit_tp1:
            first = _which_first(pos, bar_time, pos.sl, pos.tp1)
            if first == "sl":
                return True, pos.sl, "止损"
            # tp1 先到：平半仓，继续看剩半仓
            _do_half_tp1(pos)
        elif hit_sl:
            return True, pos.sl, "止损"
        elif hit_tp1:
            _do_half_tp1(pos)
        else:
            return False, None, ""

    # 已平半仓（或本根刚平）：剩半仓不移保本,用原始止损扛到 tp2
    # (回测: "扛原止损到tp2" 平均R最高 0.193 vs 现状保本 0.156)
    sl = pos.sl
    hit_sl = (lo <= sl) if pos.side == "buy" else (hi >= sl)
    hit_tp2 = (hi >= pos.tp2) if pos.side == "buy" else (lo <= pos.tp2)
    if pos.tp2 == pos.tp1:
        # tp2 等于 tp1：剩半仓也在 tp1 出，本根若已到 tp1 直接全平
        return True, pos.tp2, "止盈"
    if hit_sl and hit_tp2:
        first = _which_first(pos, bar_time, sl, pos.tp2)
        if first == "sl":
            return True, sl, "止损"
        return True, pos.tp2, "止盈"
    if hit_tp2:
        return True, pos.tp2, "止盈"
    if hit_sl:
        return True, sl, "止损"
    return False, None, ""


def _do_half_tp1(pos: Position):
    """tp1 平半仓：记 0.5 * rr1 的 R。剩半仓不移保本,仍用原始止损扛到 tp2。"""
    risk = abs(pos.entry - pos.sl)
    rr1 = abs(pos.tp1 - pos.entry) / risk if risk > 0 else 0.0
    pos.realized_R += 0.5 * rr1
    pos.half_closed = True
    # 止损保持不动（原始结构位止损）


def _which_first(pos: Position, bar_time: int, sl_price: float, tp_price: float) -> str:
    """同根 K 线同时触及两价，用 tick 找先到的。缺 tick 保守按 sl 先。"""
    if not C.USE_TICK_FOR_SAME_BAR:
        return "sl"
    seg = D.ticks_in_bar(bar_time)
    if seg is None:
        return "sl"
    for p in seg["bid"].values:
        if pos.side == "buy":
            if p <= sl_price:
                return "sl"
            if p >= tp_price:
                return "tp"
        else:
            if p >= sl_price:
                return "sl"
            if p <= tp_price:
                return "tp"
    return "sl"


def pick_start(df: pd.DataFrame, rng: random.Random, train_only=True) -> int:
    """随机挑一个开局点（warmup 之后还要留够推进空间）。
    开局时间固定在 [SAMPLE_START, SAMPLE_END) 窗内（用户设定：2026）。"""
    lo = C.WARMUP_BARS + C.ATR_PERIOD + 1
    hi = len(df) - C.MAX_BARS - 2
    s_lo = getattr(C, "SAMPLE_START", None)
    s_hi = getattr(C, "SAMPLE_END", None)
    for _ in range(500):
        i = rng.randint(lo, hi)
        ts = int(df["time"].iloc[i])
        if s_lo is not None and not (s_lo <= ts < s_hi):
            continue
        if train_only and not D.is_train(ts):
            continue
        if np.isnan(df["atr"].iloc[i]):
            continue
        return i
    raise RuntimeError("找不到合适的开局点（检查 SAMPLE_START/END 是否在数据范围内）")


def run_episode(df: pd.DataFrame, decider: Decider, episode_id: str,
                rng: random.Random, train_only=True, start_index: int | None = None) -> Episode:
    i0 = start_index if start_index is not None else pick_start(df, rng, train_only)
    warmup = df.iloc[i0 - C.WARMUP_BARS:i0].reset_index(drop=True)
    plan = decider.plan(warmup)

    # 跳过循环：AI 判这段没机会(铁丝网)就快进 skip 根再重判，最多 MAX_SKIP 次
    skip_events = []
    skip_count = 0
    max_i0 = len(df) - C.MAX_BARS - 2
    while plan.skip > 0 and skip_count < C.MAX_SKIP:
        new_i0 = i0 + plan.skip
        if new_i0 > max_i0:            # 数据不够跳了
            break
        skip_events.append({"event": "skip", "from_bar": int(i0), "n": int(plan.skip),
                            "to_bar": int(new_i0), "reason": plan.reason})
        i0 = new_i0
        skip_count += 1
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
    rezone_count = 0
    engaged = False  # 是否已碰到区间、开始逐根分析
    for ev in skip_events:
        ep.steps.append(ev)
    # 跳满还在说跳 -> 这局作废（一直没机会）
    if plan.skip > 0 and skip_count >= C.MAX_SKIP:
        ep.outcome = "多次跳过无机会"
        ep.steps.append({"event": "init_zone", "upper": plan.upper, "lower": plan.lower,
                         "cycle": plan.cycle, "reason": plan.reason})
        return ep
    ep.steps.append({"event": "init_zone", "upper": plan.upper, "lower": plan.lower,
                     "cycle": plan.cycle, "reason": plan.reason})

    for step in range(C.MAX_BARS):
        j = i0 + step
        bar = df.iloc[j]
        bar_time = int(bar["time"])

        if not engaged:
            if _touches_zone(bar, upper_band, lower_band):
                engaged = True
            else:
                # 还没碰到区间、价格已走远且无单无仓 -> 换区间（而不是作废）
                mid = (plan.upper + plan.lower) / 2
                half_span = abs(plan.upper - plan.lower) / 2
                if abs(bar["close"] - mid) > (half_span + C.REZONE_LEAVE_ATR * atr) \
                        and state.pending is None and state.position is None:
                    if rezone_count >= C.MAX_REZONE:
                        ep.outcome = "多次换区间未触发"
                        return ep
                    plan, upper_band, lower_band, atr = _rezone(df, decider, j, atr)
                    rezone_count += 1
                    ep.steps.append({"event": "rezone", "bar_index": int(j),
                                     "upper": plan.upper, "lower": plan.lower,
                                     "cycle": plan.cycle, "reason": plan.reason,
                                     "count": rezone_count})
                continue

        # 已碰过区间：若无单无仓且价格又走远，也让 AI 换区间
        if engaged and state.pending is None and state.position is None:
            mid = (plan.upper + plan.lower) / 2
            half_span = abs(plan.upper - plan.lower) / 2
            if abs(bar["close"] - mid) > (half_span + C.REZONE_LEAVE_ATR * atr):
                if rezone_count >= C.MAX_REZONE:
                    ep.outcome = "多次换区间未成交"
                    return ep
                plan, upper_band, lower_band, atr = _rezone(df, decider, j, atr)
                rezone_count += 1
                engaged = False  # 换了新区间，重新等它被碰到
                ep.steps.append({"event": "rezone", "bar_index": int(j),
                                 "upper": plan.upper, "lower": plan.lower,
                                 "cycle": plan.cycle, "reason": plan.reason,
                                 "count": rezone_count})
                continue

        # 先判已有持仓是否出场（持仓本根之前已存在，本根极值可判）
        if state.position is not None:
            done, exit_px, outcome = _exit_hit(state.position, bar, bar_time)
            if done:
                ep.result_R = _final_R(state.position, exit_px, state.risk, outcome)
                ep.outcome = outcome
                ep.steps.append(_snap(j, bar, state, BarDecision("auto_exit"),
                                      extra={"exit": exit_px, "outcome": outcome,
                                             "half_closed": state.position.half_closed}))
                return ep

        # 再判挂单是否成交。成交发生在本根内，不用本根极值判出场，
        # 从下一根起才检查出场（避免偷看成交后同根走势）。
        if state.position is None and state.pending is not None and _fill_pending(state.pending, bar):
            o = state.pending
            state.position = Position(o.side, o.entry, o.sl, o.tp1, o.tp2)
            state.risk = abs(o.entry - o.sl)
            state.pending = None
            ep.steps.append(_snap(j, bar, state, BarDecision("filled"),
                                  extra={"filled_at": o.entry}))
            continue

        # 逐根决策（基于到当前根为止的上下文）
        ctx = df.iloc[max(0, j - C.CONTEXT_BARS + 1):j + 1].reset_index(drop=True)
        dec = decider.decide(ctx, state)
        _apply_decision(dec, state)
        trace = getattr(decider, "last_trace", None)
        ep.steps.append(_snap(j, bar, state, dec,
                              extra={"zone": {"upper": plan.upper, "lower": plan.lower,
                                              "upper_band": list(upper_band),
                                              "lower_band": list(lower_band)},
                                     "trace": trace}))
        continue

    # 走满 MAX_BARS 还没出场
    if state.position is not None:
        last = df.iloc[i0 + C.MAX_BARS - 1]
        exit_px = float(last["close"])
        ep.result_R = _final_R(state.position, exit_px, state.risk, "超时平仓")
        ep.outcome = "超时平仓"
    else:
        ep.outcome = "未成交超时"
    return ep


def _rezone(df, decider, j, prev_atr):
    """价格走远时让 AI 重新给上下价。用到当前根为止的最近 K 线当 warmup。"""
    recent = df.iloc[max(0, j - C.WARMUP_BARS):j].reset_index(drop=True)
    new_plan = decider.plan(recent)
    new_atr = float(df["atr"].iloc[j]) if not np.isnan(df["atr"].iloc[j]) else prev_atr
    half = C.ATR_MULT * new_atr
    upper_band = (new_plan.upper - half, new_plan.upper + half)
    lower_band = (new_plan.lower - half, new_plan.lower + half)
    return new_plan, upper_band, lower_band, new_atr


def _apply_decision(dec: BarDecision, state: EpisodeState):
    from . import rules
    a = dec.action
    if a in ("place_stop", "place_limit") and state.position is None:
        try:
            sl, tp1, tp2 = rules.enforce(dec.side, dec.entry, dec.sl, dec.tp1, dec.tp2)
        except rules.RuleError:
            return  # 非法下单 -> 当作不动
        dec.sl, dec.tp1, dec.tp2 = sl, tp1, tp2  # 回写，便于落盘记录修正后的值
        kind = "stop" if a == "place_stop" else "limit"
        state.pending = Order(kind, dec.side, dec.entry, sl, tp1, tp2)
    elif a == "cancel":
        state.pending = None
    elif a == "modify" and state.position is not None:
        # 改止损止盈也要过规则（未平半仓时）
        p = state.position
        if not p.half_closed:
            new_sl = dec.sl or p.sl
            new_tp1 = dec.tp1 or p.tp1
            new_tp2 = dec.tp2 or p.tp2
            try:
                from . import rules as _r
                sl, tp1, tp2 = _r.enforce(p.side, p.entry, new_sl, new_tp1, new_tp2)
                p.sl, p.tp1, p.tp2 = sl, tp1, tp2
            except rules.RuleError:
                pass
    # close / hold: close 的即时平仓先不支持（用 auto_exit 出场），hold 不动


def _final_R(pos: Position, exit_px: float, risk: float, outcome: str) -> float:
    """总 R。半仓口径：
    - 未平半仓就止损/保本出场：全仓按 exit_px 算。
    - 已平半仓（tp1 命中）：realized_R(0.5*rr1) + 剩半仓 0.5 * 剩仓 R。
    """
    if risk <= 0:
        return 0.0

    def leg_R(px):
        if pos.side == "buy":
            return (px - pos.entry) / risk
        return (pos.entry - px) / risk

    if not pos.half_closed:
        return leg_R(exit_px)
    # 已平半仓：前半仓已记 realized_R；剩半仓按 exit_px
    return pos.realized_R + 0.5 * leg_R(exit_px)


def _snap(j, bar, state, dec: BarDecision, extra=None):
    e = extra or {}
    e.setdefault("cards_used", [])
    return {
        "bar_index": int(j),
        "bar": [float(bar["open"]), float(bar["high"]), float(bar["low"]), float(bar["close"])],
        "pending": asdict(state.pending) if state.pending else None,
        "position": asdict(state.position) if state.position else None,
        "decision": asdict(dec),
        "extra": e,
    }
