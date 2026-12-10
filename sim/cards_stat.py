"""经验卡现状：每周期盈利/亏损卡数、是否满、归档数。python -m sim.cards_stat"""
import glob
from . import config as C, cards

print(f"{'周期':<8}{'盈利':>5}{'亏损':>5}{'总':>5}  满? (上限{C.CARDS_PER_SIDE}/侧)")
for cyc in C.CYCLES:
    cs = cards.load_cards(cyc)
    wins = sum(1 for c in cs if c["result"]["R"] > 0)
    loss = sum(1 for c in cs if c["result"]["R"] < 0)
    full = []
    if wins >= C.CARDS_PER_SIDE: full.append("盈利满")
    if loss >= C.CARDS_PER_SIDE: full.append("亏损满")
    print(f"{cyc:<8}{wins:>5}{loss:>5}{len(cs):>5}  {'/'.join(full) if full else '-'}")

print(f"\n压缩触发线: 每侧攒到 {C.COMPRESS_TRIGGER} 压到 {C.COMPRESS_KEEP}")
# 归档
arch = glob.glob(str(C.COMPRESSED_OUT_DIR / "*.jsonl"))
print("被压缩归档文件:")
for p in sorted(arch):
    n = len(cards._load(__import__('pathlib').Path(p)))
    print(f"  {p.split(chr(92))[-1]}: {n} 张")
if not arch:
    print("  (无,还没触发过压缩)")
# 压缩日志
if C.COMPRESS_LOG.exists():
    log = cards._load(C.COMPRESS_LOG)
    print(f"\n压缩发生 {len(log)} 次:")
    for r in log:
        print(f"  {r['cycle']} {r['side']} [{r['how']}] 留{len(r['kept'])}删{len(r['dropped'])}")
else:
    print("\n压缩日志: 无")
