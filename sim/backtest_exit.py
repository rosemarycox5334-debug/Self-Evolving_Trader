"""用已有 96 局记录回测不同出场法。入场/方向/止损/tp 已知,只换剩半仓管理,
用 K 线重算总 R。不调 AI、不花钱。python -m sim.backtest_exit"""
import json, glob
import numpy as np
from . import config as C, data as D

df = D.load_m15()


def _fill(ep):
    side = entry = sl = tp1 = tp2 = fill_bar = None
    for s in ep["steps"]:
        if "decision" not in s:
            continue
        d = s["decision"]
        if d["action"] in ("place_stop", "place_limit") and d.get("entry"):
            side, entry, sl, tp1, tp2 = d["side"], d["entry"], d["sl"], d["tp1"], d["tp2"]
        if d["action"] == "filled":
            fill_bar = s["bar_index"]
            fa = s.get("extra", {}).get("filled_at")
            if fa:
                entry = fa
            break
    if fill_bar is None or entry is None:
        return None
    return side, float(entry), float(sl), float(tp1), float(tp2), int(fill_bar)


def _bars_after(ep, fill_bar):
    end = ep["start_index"] + C.MAX_BARS
    return df.iloc[fill_bar + 1:end + 1]


def sim_exit(ep, method, atr_mult=1.5):
    """按出场法重算这局总 R。返回 R 或 None。"""
    f = _fill(ep)
    if f is None:
        return None
    side, entry, sl, tp1, tp2, fill_bar = f
    risk = abs(entry - sl)
    if risk <= 0:
        return None
    atr = ep.get("atr", risk)
    seg = _bars_after(ep, fill_bar)
    if len(seg) == 0:
        return None
    buy = side == "buy"

    def R(px):
        return (px - entry) / risk if buy else (entry - px) / risk

    rr1 = abs(tp1 - entry) / risk
    # 半仓类方法：先看 tp1/sl 哪个先到
    half_done = False
    realized = 0.0
    trail = sl                      # 跟踪止损初值
    peak = entry
    for _, b in seg.iterrows():
        hi, lo = float(b["high"]), float(b["low"])
        # 更新极值
        peak = max(peak, hi) if buy else min(peak, lo)

        if method == "现状":
            if not half_done:
                hit_sl = lo <= sl if buy else hi >= sl
                hit_tp1 = hi >= tp1 if buy else lo <= tp1
                if hit_sl and hit_tp1: return -1.0        # 同根保守止损先
                if hit_sl: return R(sl)
                if hit_tp1:
                    realized = 0.5 * rr1; half_done = True; be = entry
            else:
                hit_be = lo <= entry if buy else hi >= entry
                hit_tp2 = hi >= tp2 if buy else lo <= tp2
                if tp2 == tp1: return realized + 0.5 * rr1
                if hit_be and hit_tp2: return realized   # 保本先
                if hit_tp2: return realized + 0.5 * R(tp2)
                if hit_be: return realized

        elif method.startswith("跟踪"):
            # 到 tp1 平半,剩半仓跟踪止损 atr_mult*ATR
            if not half_done:
                hit_sl = lo <= sl if buy else hi >= sl
                hit_tp1 = hi >= tp1 if buy else lo <= tp1
                if hit_sl and hit_tp1: return -1.0
                if hit_sl: return R(sl)
                if hit_tp1:
                    realized = 0.5 * rr1; half_done = True
                    peak = tp1
            else:
                trail = (peak - atr_mult * atr) if buy else (peak + atr_mult * atr)
                hit_trail = lo <= trail if buy else hi >= trail
                hit_tp2 = hi >= tp2 if buy else lo <= tp2
                if hit_tp2 and tp2 != tp1: return realized + 0.5 * R(tp2)
                if hit_trail: return realized + 0.5 * R(trail)

        elif method == "扛原止损到tp2":
            if not half_done:
                hit_sl = lo <= sl if buy else hi >= sl
                hit_tp1 = hi >= tp1 if buy else lo <= tp1
                if hit_sl and hit_tp1: return -1.0
                if hit_sl: return R(sl)
                if hit_tp1:
                    realized = 0.5 * rr1; half_done = True
            else:
                hit_sl = lo <= sl if buy else hi >= sl   # 剩半仓仍用原止损
                hit_tp2 = hi >= tp2 if buy else lo <= tp2
                if hit_sl and hit_tp2: return realized + 0.5 * R(sl)
                if hit_tp2 and tp2 != tp1: return realized + 0.5 * R(tp2)
                if hit_sl: return realized + 0.5 * R(sl)

        elif method == "全程跟踪":
            # 不平半,整仓跟踪止损
            trail = (peak - atr_mult * atr) if buy else (peak + atr_mult * atr)
            hit_trail = lo <= trail if buy else hi >= trail
            if hit_trail: return R(trail)

    # 走到局末没出场：用末收盘
    last = float(seg.iloc[-1]["close"])
    if method == "全程跟踪":
        return R(last)
    if half_done:
        return realized + 0.5 * R(last)
    return R(last)


if __name__ == "__main__":
    eps = [json.loads(open(p, encoding="utf-8").read())
           for p in sorted(glob.glob(str(C.EPISODES_DIR / "ep_*.json")))]
    methods = [("现状", 0), ("跟踪1.0", 1.0), ("跟踪1.5", 1.5),
               ("跟踪2.0", 2.0), ("跟踪3.0", 3.0),
               ("扛原止损到tp2", 0), ("全程跟踪", 1.5), ("全程跟踪", 2.5)]
    print(f"{'出场法':<16}{'局数':>5}{'平均R':>8}{'总R':>9}{'赢':>5}{'亏':>5}{'胜率':>7}")
    for name, mult in methods:
        Rs = []
        for ep in eps:
            r = sim_exit(ep, name if not name.startswith("跟踪") and name != "全程跟踪" else name, mult)
            # 跟踪/全程跟踪用 mult
            if name.startswith("跟踪") or name == "全程跟踪":
                r = sim_exit(ep, "跟踪" if name.startswith("跟踪") else "全程跟踪", mult)
            if r is not None:
                Rs.append(r)
        if Rs:
            import statistics as st
            win = sum(1 for x in Rs if x > 0.05)
            loss = sum(1 for x in Rs if x < -0.05)
            label = f"{name}({mult})" if mult else name
            print(f"{label:<16}{len(Rs):>5}{st.mean(Rs):>8.3f}{sum(Rs):>9.2f}{win:>5}{loss:>5}{win/len(Rs)*100:>6.0f}%")
