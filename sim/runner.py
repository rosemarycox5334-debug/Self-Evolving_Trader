"""跑一局并落盘。供批量脚本和单局调试调用。"""
from __future__ import annotations
import random
from . import data as D, store, llm, cards as CARDS
from .engine import run_episode
from .ai_decider import AIDecider


def run_one(episode_id: str | None = None, seed: int | None = None,
            train_only: bool = True, use_cards: bool = True,
            write_cards: bool = True) -> dict:
    df = D.load_m15()
    rng = random.Random(seed)
    if episode_id is None:
        episode_id = store.next_episode_id()

    # 发卡器：按当根周期发盈利卡+亏损卡(各最多6,不随机)，排除与当前局时间重叠的卡。
    # 先定开局点，这样发卡排重能用上当前局的真实时间。
    from .engine import pick_start
    i0 = pick_start(df, rng, train_only)
    around_time = int(df["time"].iloc[i0])
    card_provider = CARDS.make_provider() if use_cards else None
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

    # 抽卡入库：只有训练期且有结果的局才写卡（save_cards 内会按需触发压缩）
    n_cards = 0
    if write_cards and train_only and ep.result_R is not None:
        ep_dict = store.load_episode(episode_id)
        new_cards = CARDS.extract_cards_from_episode(ep_dict, df)
        CARDS.save_cards(new_cards)
        n_cards = len(new_cards)

    return {"episode_id": episode_id, "outcome": ep.outcome,
            "R": ep.result_R, "cycle": ep.cycle, "path": str(path),
            "calls": ai.usage["calls"], "new_cards": n_cards}


def run_batch_parallel(n: int, base_seed: int = 1000, max_workers: int = 6,
                       train_only: bool = True) -> list[dict]:
    """并行跑 n 局。每局独立随机种子与 ep 号；写 CSV/卡已在底层加锁。
    注意：并行时前面局的卡来不及给后面局用（都几乎同时开始，开始时卡库为准）。
    用于快速积累数据。要观察进化效果请用串行。"""
    import concurrent.futures as cf
    store.ensure_dirs()
    D.load_m15(); D.load_h1()   # 主线程预热缓存，避免并发初始化竞争
    # 预先一次性分配 ep 号，避免并发取号重复
    start = int(store.next_episode_id().split("_")[1])
    ids = [f"ep_{start + k:04d}" for k in range(n)]

    results = []
    def _task(k):
        return run_one(episode_id=ids[k], seed=base_seed + k, train_only=train_only)

    with cf.ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = {ex.submit(_task, k): k for k in range(n)}
        for fut in cf.as_completed(futs):
            k = futs[fut]
            try:
                r = fut.result()
                results.append(r)
                print(f"[完成] {r['episode_id']} {r['cycle']} {r['outcome']} "
                      f"R={r['R']} calls={r['calls']} newcards={r['new_cards']}", flush=True)
            except Exception as e:
                print(f"[出错] {ids[k]}: {e}", flush=True)
    return results


if __name__ == "__main__":
    import sys
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    parallel = "--parallel" in sys.argv
    n = int(args[0]) if len(args) > 0 else 1
    base_seed = int(args[1]) if len(args) > 1 else 1000
    if parallel:
        rs = run_batch_parallel(n, base_seed)
        rs_valid = [r for r in rs if r["R"] is not None]
        print(f"\n=== 并行 {n} 局完成 ===")
        import statistics as st
        if rs_valid:
            print(f"有结果 {len(rs_valid)} 局  平均R {st.mean([r['R'] for r in rs_valid]):.3f}  "
                  f"赢 {sum(1 for r in rs_valid if r['R']>0)}  亏 {sum(1 for r in rs_valid if r['R']<0)}")
    else:
        for k in range(n):
            r = run_one(seed=base_seed + k, train_only=True)
            print(f"{r['episode_id']}  {r['cycle']}  {r['outcome']}  R={r['R']}  "
                  f"calls={r['calls']}  -> {r['path']}")
