"""三重障碍标签体检：汇总 60 局，看 AI 的止盈止损放得好不好。"""
import json, glob, statistics as st
from . import config as C

rows = []
for p in sorted(glob.glob(str(C.EPISODES_DIR / "ep_*.json"))):
    ep = json.loads(open(p, encoding="utf-8").read())
    L = ep.get("labels")
    if not L:
        continue
    rows.append((ep["episode_id"], ep["cycle"], ep.get("result_R"),
                 L["tb_label"], L["mfe_R"], L["mae_R"], L["mfe_bar"], L["hold_to_time_R"]))

print(f"{'ep':<9}{'实得R':>7}{'障碍':>5}{'最大浮盈':>9}{'最大浮亏':>9}{'拿到末R':>8}")
for eid, cyc, R, tb, mfe, mae, mb, htt in rows:
    rs = "—" if R is None else f"{R:+.2f}"
    print(f"{eid:<9}{rs:>7}{tb:>5}{mfe:>9.2f}{mae:>9.2f}{htt:>8.2f}")

mfe = [r[4] for r in rows]
mae = [r[5] for r in rows]
real = [r[2] for r in rows if r[2] is not None]
htt = [r[7] for r in rows]
print(f"\n成交局 {len(rows)}")
print(f"平均实得R {st.mean(real):+.3f}  平均拿到末R {st.mean(htt):+.3f}")
print(f"平均最大浮盈 {st.mean(mfe):+.2f}R  平均最大浮亏 {st.mean(mae):+.2f}R")
# 体检：AI 平早了吗？= 拿到末R 明显高于 实得R 的局
left_early = sum(1 for r in rows if r[7] - (r[2] or 0) > 0.5)
left_good = sum(1 for r in rows if (r[2] or 0) - r[7] > 0.5)
print(f"\n平早了(末R比实得高>0.5R): {left_early} 局")
print(f"平对了(实得比末R高>0.5R): {left_good} 局")
# 止损险些被扫：mae 接近 -1 但最后赢的
near_sl = sum(1 for r in rows if r[5] < -0.8 and (r[2] or 0) > 0)
print(f"赢单里险些被扫(浮亏<-0.8R): {near_sl} 局")
