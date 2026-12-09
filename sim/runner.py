"""跑一局并落盘。供批量脚本和单局调试调用。"""
from __future__ import annotations
import random
from . import data as D, store, llm, cards as CARDS
from .engine import run_episode
from .ai_decider import AIDecider


def run_one(episode_id: str | None = None, seed: int | None = None,
            train_only: bool = True, use_cards: bool = True,
            write_cards: bool = True, lesson: str = "") -> dict:
    df = D.load_m15()
    rng = random.Random(seed)
    if episode_id is None:
        episode_id = store.next_episode_id()

    # 发卡器：按当根周期发赢3亏3，排除与当前局时间重叠的卡（防偷看答案）。
    # 先定开局点，这样发卡排重能用上当前局的真实时间。
    from .engine import pick_start
    i0 = pick_start(df, rng, train_only)
    around_time = int(df["time"].iloc[i0])
    card_provider = CARDS.make_provider(rng) if use_cards else None
    ai = AIDecider(card_provider=card_provider, around_time=around_time)
    ep = run_episode(df, ai, episode_id, rng, train_only=train_only, start_index=i0)

    meta = {
        "model": llm.MODEL,
        "prompt_tokens": ai.usage["prompt"],
        "completion_tokens": ai.usage["completion"],
        "calls": ai.usage["calls"],
        "train_only": train_only,
        "seed": seed,
    }
    path = store.save_episode(ep, meta)

    # 抽卡入库：只有训练期且有结果的局才写卡
    n_cards = 0
    if write_cards and train_only and ep.result_R is not None:
        ep_dict = store.load_episode(episode_id)
        new_cards = CARDS.extract_cards_from_episode(ep_dict, df, lesson=lesson)
        CARDS.save_cards(new_cards)
        n_cards = len(new_cards)

    return {"episode_id": episode_id, "outcome": ep.outcome,
            "R": ep.result_R, "cycle": ep.cycle, "path": str(path),
            "calls": ai.usage["calls"], "new_cards": n_cards}


if __name__ == "__main__":
    import sys
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    base_seed = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
    for k in range(n):
        r = run_one(seed=base_seed + k, train_only=True)
        print(f"{r['episode_id']}  {r['cycle']}  {r['outcome']}  R={r['R']}  "
              f"calls={r['calls']}  -> {r['path']}")
