"""跑一局并落盘。供批量脚本和单局调试调用。"""
from __future__ import annotations
import random
from . import data as D, store, llm
from .engine import run_episode
from .ai_decider import AIDecider


def run_one(episode_id: str | None = None, seed: int | None = None,
            train_only: bool = True, card_provider=None) -> dict:
    df = D.load_m15()
    rng = random.Random(seed)
    if episode_id is None:
        episode_id = store.next_episode_id()
    ai = AIDecider(card_provider=card_provider)
    ep = run_episode(df, ai, episode_id, rng, train_only=train_only)
    ai.around_time = ep.real_time_start  # 记录供发卡排重用
    meta = {
        "model": llm.MODEL,
        "prompt_tokens": ai.usage["prompt"],
        "completion_tokens": ai.usage["completion"],
        "calls": ai.usage["calls"],
        "train_only": train_only,
        "seed": seed,
    }
    path = store.save_episode(ep, meta)
    return {"episode_id": episode_id, "outcome": ep.outcome,
            "R": ep.result_R, "cycle": ep.cycle, "path": str(path),
            "calls": ai.usage["calls"]}


if __name__ == "__main__":
    import sys
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    base_seed = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
    for k in range(n):
        r = run_one(seed=base_seed + k, train_only=True)
        print(f"{r['episode_id']}  {r['cycle']}  {r['outcome']}  R={r['R']}  "
              f"calls={r['calls']}  -> {r['path']}")
