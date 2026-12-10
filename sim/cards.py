"""经验卡：从完整记录抽卡、按周期存 jsonl、压缩、发卡。

设计（用户定）：
- 不复盘、无 lesson 字段：卡只记当时 AI 的想法(完整理由)、决策、程序算的结果。
- 不随机抽卡：发卡时直接发该周期现有的盈利卡(最多6)+亏损卡(最多6)。
- 压缩：某周期盈利卡或亏损卡攒到 10 个，让 AI 选 6 个最有代表性、最不雷同的留下。
  被压掉的卡不删，移到 compressed_out/<周期>.jsonl 归档，供日后大复盘。
"""
from __future__ import annotations
import json
import random
import threading
from pathlib import Path
import pandas as pd
from . import config as C, data as D, llm

_cards_lock = threading.RLock()


def _safe_cycle(cycle: str) -> str:
    """保险：周期名只允许五类之一，否则归到震荡区间。
    防止意外的路径分隔符建出嵌套目录。"""
    return cycle if cycle in C.CYCLES else "震荡区间"


def _card_file(cycle: str) -> Path:
    return C.CARDS_DIR / f"{_safe_cycle(cycle)}.jsonl"


def _archive_file(cycle: str) -> Path:
    return C.COMPRESSED_OUT_DIR / f"{_safe_cycle(cycle)}.jsonl"


def _bars_text(df: pd.DataFrame) -> str:
    """每根格式：开,高,低,收,ema20（含 EMA20，无未来函数）。"""
    out = []
    has_ema = "ema20" in df.columns
    for _, r in df.iterrows():
        if has_ema and pd.notna(r["ema20"]):
            out.append(f"{r['open']:.2f},{r['high']:.2f},{r['low']:.2f},{r['close']:.2f},{r['ema20']:.2f}")
        else:
            out.append(f"{r['open']:.2f},{r['high']:.2f},{r['low']:.2f},{r['close']:.2f}")
    return ";".join(out)


# ---------- 抽卡 ----------

def extract_cards_from_episode(ep_dict: dict, df: pd.DataFrame) -> list[dict]:
    """从一局记录抽卡：下单/撤单/改单那一步做成卡，挂上这局最终 R。
    结果由程序给(来自 ep 的最终 R)，不由 AI 说。hold 不做卡。
    理由保留完整(AI 当时写的)，不精简。"""
    cards = []
    cycle = ep_dict.get("cycle", "震荡区间")
    result_R = ep_dict.get("result_R")
    outcome = ep_dict.get("outcome", "")
    if result_R is None:
        return cards  # 没成交的局不产卡

    for s in ep_dict["steps"]:
        if "decision" not in s:   # 跳过 init_zone / rezone 事件行
            continue
        dec = s["decision"]
        act = dec["action"]
        if act not in ("place_stop", "place_limit", "modify", "cancel"):
            continue
        j = s["bar_index"]
        ctx = df.iloc[max(0, j - C.CONTEXT_BARS + 1):j + 1]
        # 周期强制归到五类之一；AI 自由发挥的名字退回这局的周期
        raw_cycle = dec.get("cycle") or ""
        step_cycle = raw_cycle if raw_cycle in C.CYCLES else cycle
        # 存当时 AI 看到的 H1 大周期（只含已收盘的，无未来函数）
        m15_close = int(df.iloc[j]["time"]) + C.BASE_TF_SEC
        h1 = D.h1_closed_before(m15_close, C.H1_CONTEXT_BARS)
        h1_bars = _bars_text(h1) if len(h1) else ""
        cards.append({
            "card_id": f"{ep_dict['episode_id']}_b{j}",
            "cycle": step_cycle,
            "bars": _bars_text(ctx),
            "h1_bars": h1_bars,            # 当时的 H1 大周期
            "reason": dec.get("reason", ""),   # 完整理由，不精简
            "decision": {"action": act, "side": dec.get("side", ""),
                         "entry": dec.get("entry", 0), "sl": dec.get("sl", 0),
                         "tp1": dec.get("tp1", 0), "tp2": dec.get("tp2", 0)},
            "result": {"outcome": outcome, "R": round(result_R, 4)},
            "meta": {"episode": ep_dict["episode_id"], "bar_index": j,
                     "real_time_start": ep_dict.get("real_time_start", 0)},
        })
    return cards


def _load(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def _write(path: Path, cards: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for c in cards:
            fh.write(json.dumps(c, ensure_ascii=False) + "\n")


def _append(path: Path, cards: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        for c in cards:
            fh.write(json.dumps(c, ensure_ascii=False) + "\n")


def load_cards(cycle: str) -> list[dict]:
    return _load(_card_file(cycle))


def save_cards(cards: list[dict]):
    """按周期追加写入，然后检查是否需要压缩。并发安全(加锁)。"""
    C.CARDS_DIR.mkdir(parents=True, exist_ok=True)
    by_cycle: dict[str, list] = {}
    for c in cards:
        by_cycle.setdefault(c["cycle"], []).append(c)
    with _cards_lock:
        for cycle, cs in by_cycle.items():
            _append(_card_file(cycle), cs)
            maybe_compress(cycle)


# ---------- 压缩（思路 B：让 AI 选）----------

def _split_win_loss(cards: list[dict]):
    wins = [c for c in cards if c["result"]["R"] > C.CARD_WIN_R]
    losses = [c for c in cards if c["result"]["R"] < C.CARD_LOSS_R]
    neutral = [c for c in cards if c not in wins and c not in losses]
    return wins, losses, neutral


def maybe_compress(cycle: str):
    """某侧(盈利/亏损)攒到 COMPRESS_TRIGGER 就压到 COMPRESS_KEEP。"""
    cards = load_cards(cycle)
    wins, losses, neutral = _split_win_loss(cards)
    changed = False
    if len(wins) >= C.COMPRESS_TRIGGER:
        wins = _compress_side(cycle, wins, "盈利"); changed = True
    if len(losses) >= C.COMPRESS_TRIGGER:
        losses = _compress_side(cycle, losses, "亏损"); changed = True
    if changed:
        _write(_card_file(cycle), wins + losses + neutral)


def _compress_side(cycle: str, side_cards: list[dict], side_name: str) -> list[dict]:
    """把一侧的卡压到 COMPRESS_KEEP 张。AI 选，失败则按 R 机械留。
    被压掉的卡归档到 compressed_out，并写压缩日志。"""
    keep_n = C.COMPRESS_KEEP
    keep_ids = _ask_ai_keep(side_cards, keep_n, side_name)
    if keep_ids is None:
        kept, dropped, how = _fallback_keep(side_cards, keep_n)
    else:
        kept = [c for c in side_cards if c["card_id"] in keep_ids]
        # 数量容错：不足则按 |R| 补齐，多了则截断，不再整单丢弃
        if len(kept) < keep_n:
            rest = sorted([c for c in side_cards if c["card_id"] not in keep_ids],
                          key=lambda c: abs(c["result"]["R"]), reverse=True)
            kept += rest[:keep_n - len(kept)]
            how = "ai+补齐"
        elif len(kept) > keep_n:
            kept = kept[:keep_n]
            how = "ai+截断"
        else:
            how = "ai"
        kept_ids = {c["card_id"] for c in kept}
        dropped = [c for c in side_cards if c["card_id"] not in kept_ids]
    # 归档被压掉的卡(不删)
    if dropped:
        _append(_archive_file(cycle), dropped)
    _log_compress(cycle, side_name, how, kept, dropped)
    return kept


def _ask_ai_keep(side_cards: list[dict], keep_n: int, side_name: str) -> list[str] | None:
    """让 AI 选 keep_n 张最有代表性、最不雷同的。返回 card_id 列表，失败返回 None。
    用序号(1..N)让 AI 选,输出短、不易被截断,再映射回 card_id。"""
    lines = []
    for n, c in enumerate(side_cards, 1):
        d = c["decision"]
        lines.append(
            f"#{n} R={c['result']['R']} 周期={c['cycle']}\n"
            f"  理由: {c['reason'][:120]}\n"
            f"  决策: {d['action']} {d['side']} 入场{d['entry']} 止损{d['sl']} tp1={d['tp1']} tp2={d['tp2']}"
        )
    system = (f"下面是同一市场周期的 {len(side_cards)} 个{side_name}交易例子(编号 1 到 {len(side_cards)})。"
              f"请选出 {keep_n} 个最有代表性、互相最不雷同的保留："
              f"优先保留入场方式不同、理由不同、结果大小不同的；扔掉几乎重复的。\n"
              f'只输出 JSON: {{"keep": [选{keep_n}个编号数字], "reason": "为什么"}}')
    user = "\n\n".join(lines)
    try:
        txt, _ = llm.chat(system, user, max_tokens=4096, temperature=0.3)
        d = llm.extract_json(txt)
        nums = d.get("keep", [])
        ids = []
        for x in nums:
            try:
                idx = int(x) - 1
                if 0 <= idx < len(side_cards):
                    ids.append(side_cards[idx]["card_id"])
            except (TypeError, ValueError):
                pass
        ids = list(dict.fromkeys(ids))   # 去重保序
        return ids if ids else None
    except Exception:
        return None


def _fallback_keep(side_cards: list[dict], keep_n: int):
    """AI 失败时的兜底：按 |R| 排序，留最极端的若干 + 中间均匀取。"""
    s = sorted(side_cards, key=lambda c: abs(c["result"]["R"]), reverse=True)
    if len(s) <= keep_n:
        return s, [], "fallback(全留)"
    # 留 |R| 最大的若干，再从剩下里均匀取补足
    kept = s[:keep_n]
    dropped = s[keep_n:]
    return kept, dropped, "fallback(按|R|)"


def _log_compress(cycle, side_name, how, kept, dropped):
    rec = {
        "cycle": cycle, "side": side_name, "how": how,
        "kept": [c["card_id"] for c in kept],
        "dropped": [c["card_id"] for c in dropped],
    }
    _append(C.COMPRESS_LOG, [rec])


# ---------- 发卡（不随机，发现有的）----------

_DAY = 86400


def _overlaps(card: dict, around_time: int | None) -> bool:
    if around_time is None:
        return False
    ct = card["meta"].get("real_time_start", 0)
    return abs(ct - around_time) <= C.OVERLAP_EXCLUDE_DAYS * _DAY


def pick_cards(cycle: str, around_time: int | None = None) -> list[dict]:
    """发卡：该周期现有盈利卡(最多CARDS_PER_SIDE) + 亏损卡(最多CARDS_PER_SIDE)。
    不随机抽，发现有的。只发训练期、且不与当前局时间重叠的卡。"""
    cards = load_cards(cycle)
    pool = [c for c in cards
            if D.is_train(c["meta"].get("real_time_start", 0))
            and not _overlaps(c, around_time)]
    wins = [c for c in pool if c["result"]["R"] > C.CARD_WIN_R]
    losses = [c for c in pool if c["result"]["R"] < C.CARD_LOSS_R]
    return wins[:C.CARDS_PER_SIDE] + losses[:C.CARDS_PER_SIDE]


def _tail_bars(s: str, n: int) -> str:
    """卡里存的 K 线串(o,h,l,c,ema;...)取最后 n 根。"""
    if not s:
        return s
    parts = s.split(";")
    return ";".join(parts[-n:]) if len(parts) > n else s


def pick_cards_text(cycle: str, around_time: int | None = None) -> str:
    chosen = pick_cards(cycle, around_time)
    if not chosen:
        return ""
    lines = []
    for i, c in enumerate(chosen, 1):
        d = c["decision"]
        res = c["result"]
        tag = "赢" if res["R"] > 0 else "亏"
        h1 = _tail_bars(c.get("h1_bars", ""), C.CARD_SHOW_H1)
        m15 = _tail_bars(c["bars"], C.CARD_SHOW_M15)
        lines.append(
            f"[例{i} {tag} R={res['R']} 周期={c['cycle']}]\n"
            + (f"当时H1大周期(开高低收ema20,最近{C.CARD_SHOW_H1}根): {h1}\n" if h1 else "")
            + f"当时M15(开高低收ema20,最近{C.CARD_SHOW_M15}根): {m15}\n"
            f"当时的想法: {c['reason']}\n"
            f"当时决策: {d['action']} {d['side']} 入场{d['entry']} 止损{d['sl']} tp1={d['tp1']} tp2={d['tp2']}\n"
            f"最终结果: {res['outcome']} R={res['R']}"
        )
    return "\n\n".join(lines)


def make_provider():
    """给 AIDecider 用的卡提供函数：provider(cycle, around_time) -> str。"""
    def provider(cycle: str, around_time: int | None) -> str:
        return pick_cards_text(cycle, around_time)
    return provider
