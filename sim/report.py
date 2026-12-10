"""汇总 episodes：每局结果 + 整体统计。python -m sim.report"""
import json, glob, statistics as st
from . import config as C

rows = []
for p in sorted(glob.glob(str(C.EPISODES_DIR / "ep_*.json"))):
    d = json.loads(open(p, encoding="utf-8").read())
    skips = sum(1 for s in d["steps"] if s.get("event") == "skip")
    had_cards = any((s.get("extra", {}).get("trace") or {}).get("cards_text")
                    for s in d["steps"] if "decision" in s)
    rows.append((d["episode_id"], d["cycle"], d["outcome"], d.get("result_R"),
                 d["meta"].get("calls"), skips, had_cards))

print(f"{'ep':<9}{'周期':<7}{'结局':<10}{'R':>7}  调用 skip 用卡")
for eid, cyc, out, R, calls, sk, hc in rows:
    rs = "—" if R is None else f"{R:+.2f}"
    print(f"{eid:<9}{cyc:<7}{out:<10}{rs:>7}  {calls:>3}  {sk:>3}  {'Y' if hc else '-'}")

vals = [r[3] for r in rows if r[3] is not None]
if vals:
    print(f"\n局数 {len(rows)}  有结果 {len(vals)}  平均R {st.mean(vals):+.3f}  "
          f"赢 {sum(1 for x in vals if x>0)}  亏 {sum(1 for x in vals if x<0)}  "
          f"总R {sum(vals):+.2f}")
    print(f"止盈 {sum(1 for r in rows if r[2]=='止盈')}  "
          f"止损 {sum(1 for r in rows if r[2]=='止损')}  "
          f"保本 {sum(1 for r in rows if r[2]=='保本')}  "
          f"其它 {sum(1 for r in rows if r[2] not in ('止盈','止损','保本'))}")
