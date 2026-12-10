"""币安 U 本位永续订单流 + 期权辅助数据（公开接口，无需 key）。

给 AI 的是【关键数字 + 中性标注】，不替它下结论（不写"占优/反指/偏空"）。
解读交给 AI，和"程序给客观事实、判断交给 AI"的原则一致。

订单流（U本位永续 /futures/data/，对 XAUUSDT 稳定）：
  1. 持仓量 OI 近几根变化
  2. 主动买卖量（买量/卖量）
  3. 多空持仓人数比（多/空账户占比）
期权（/eapi/，有的标的才有：BTC/ETH/SOL/XAU 等；取不到自动不发）：
  4. 期权墙：按行权价聚合的 Call/Put 未平仓量最大的几档
  5. Max Pain（最大痛点行权价）
  6. Put/Call 持仓比、整体 IV 水平

取不到的那部分自动跳过、只发有的。取数失败不致命：返回空串，决策照常。
有短 TTL 缓存，避免每根重复打接口。
"""
from __future__ import annotations
import collections
import statistics as _st
import time
import httpx

BASE = "https://fapi.binance.com"
EOPT = "https://eapi.binance.com"
_client = httpx.Client(timeout=10)

# 期权标的 -> 期权符号前缀 / underlyingAsset（XAUUSDT 的期权是 XAU-...）
_OPT_PREFIX = {"BTCUSDT": "BTC", "ETHUSDT": "ETH", "SOLUSDT": "SOL",
               "BNBUSDT": "BNB", "XRPUSDT": "XRP", "DOGEUSDT": "DOGE",
               "XAUUSDT": "XAU", "XAGUSDT": "XAG"}

_SUPPORTED = ["5m", "15m", "30m", "1h", "2h", "4h", "6h", "12h", "1d"]
_CACHE: dict[tuple, tuple[float, str]] = {}
_TTL = 60.0


def _period(interval: str) -> str:
    return interval if interval in _SUPPORTED else "15m"


def _get(path: str, _base: str = BASE, **params):
    try:
        r = _client.get(_base + path, params=params)
        if r.status_code == 200:
            return r.json()
    except httpx.HTTPError:
        pass
    return None


# ---------- 订单流（给数字，不下结论） ----------

def _fmt_oi(hist) -> str | None:
    if not hist or len(hist) < 2:
        return None
    try:
        first = float(hist[0]["sumOpenInterest"])
        last = float(hist[-1]["sumOpenInterest"])
        if first <= 0:
            return None
        pct = (last - first) / first * 100
        sign = "+" if pct >= 0 else ""
        return f"持仓量近{len(hist)}根 {sign}{pct:.1f}%（{first:.0f}→{last:.0f}）"
    except (KeyError, ValueError, TypeError):
        return None


def _fmt_taker(rows) -> str | None:
    if not rows:
        return None
    try:
        r = float(rows[-1]["buySellRatio"])
        bv = float(rows[-1].get("buyVol", 0))
        sv = float(rows[-1].get("sellVol", 0))
        return f"主动买卖比 {r:.2f}（买{bv:.0f}/卖{sv:.0f}）"
    except (KeyError, ValueError, TypeError):
        return None


def _fmt_ls(rows) -> str | None:
    if not rows:
        return None
    try:
        r = float(rows[-1]["longShortRatio"])
        la = float(rows[-1].get("longAccount", 0)) * 100
        sa = float(rows[-1].get("shortAccount", 0)) * 100
        return f"散户多空比 {r:.2f}（多{la:.0f}%/空{sa:.0f}%）"
    except (KeyError, ValueError, TypeError):
        return None


# ---------- 期权（墙 + max pain + IV，给数字，不下结论） ----------

def _opt_oi_by_strike(prefix: str) -> tuple[dict, dict] | None:
    """汇总各到期日、按行权价聚合 Call/Put 未平仓量。取不到返回 None。"""
    info = _get("/eapi/v1/exchangeInfo", _base=EOPT)
    if not info:
        return None
    und = {"BTC": "BTC", "ETH": "ETH", "SOL": "SOL", "BNB": "BNB", "XRP": "XRP",
           "DOGE": "DOGE", "XAU": "XAU", "XAG": "XAG"}.get(prefix)
    exps = sorted({s["symbol"].split("-")[1] for s in info.get("optionSymbols", [])
                   if s.get("symbol", "").split("-")[0] == prefix})
    if not exps:
        return None
    call_oi: dict[float, float] = collections.defaultdict(float)
    put_oi: dict[float, float] = collections.defaultdict(float)
    got = False
    for e in exps[:3]:          # 只看最近几个到期，省请求
        rows = _get("/eapi/v1/openInterest", _base=EOPT,
                    underlyingAsset=und, expiration=e)
        if not rows:
            continue
        for r in rows:
            sym = r.get("symbol", "")
            parts = sym.split("-")
            if len(parts) < 4:
                continue
            try:
                strike = float(parts[2])
                oi = float(r.get("sumOpenInterest", 0))
            except (ValueError, TypeError):
                continue
            if oi <= 0:
                continue
            got = True
            if sym.endswith("-C"):
                call_oi[strike] += oi
            elif sym.endswith("-P"):
                put_oi[strike] += oi
    if not got:
        return None
    return call_oi, put_oi


def _max_pain(call_oi: dict, put_oi: dict) -> float | None:
    strikes = sorted(set(call_oi) | set(put_oi))
    if not strikes:
        return None

    def pain(S):
        v = 0.0
        for k in strikes:
            if S > k:
                v += call_oi.get(k, 0) * (S - k)
            elif S < k:
                v += put_oi.get(k, 0) * (k - S)
        return v
    return min(strikes, key=pain)


def _fmt_options(symbol: str) -> list[str]:
    """期权墙 + max pain + Put/Call + IV；取不到的子项各自跳过。返回若干行。"""
    prefix = _OPT_PREFIX.get(symbol)
    if not prefix:
        return []
    out: list[str] = []

    oi = _opt_oi_by_strike(prefix)
    if oi:
        call_oi, put_oi = oi
        cw = sorted(call_oi.items(), key=lambda x: -x[1])[:3]
        pw = sorted(put_oi.items(), key=lambda x: -x[1])[:3]
        if cw:
            s = "、".join(f"{k:.0f}({v:.0f})" for k, v in cw)
            out.append(f"看涨墙(行权价:持仓) {s}")
        if pw:
            s = "、".join(f"{k:.0f}({v:.0f})" for k, v in pw)
            out.append(f"看跌墙(行权价:持仓) {s}")
        tc, tp = sum(call_oi.values()), sum(put_oi.values())
        if tc > 0:
            out.append(f"Put/Call持仓比 {tp / tc:.2f}")
        mp = _max_pain(call_oi, put_oi)
        if mp is not None:
            out.append(f"MaxPain {mp:.0f}")

    mark = _get("/eapi/v1/mark", _base=EOPT)
    if mark:
        calls = [float(m["markIV"]) for m in mark
                 if m.get("symbol", "").split("-")[0] == prefix
                 and m.get("symbol", "").endswith("-C")
                 and float(m.get("markIV", 0)) > 0]
        puts = [float(m["markIV"]) for m in mark
                if m.get("symbol", "").split("-")[0] == prefix
                and m.get("symbol", "").endswith("-P")
                and float(m.get("markIV", 0)) > 0]
        if calls and puts:
            out.append(f"期权IV 看涨{_st.mean(calls) * 100:.0f}%/看跌{_st.mean(puts) * 100:.0f}%")
    return out


def snapshot(symbol: str, interval: str) -> str:
    """返回一行订单流+期权辅助文本；取不到返回空串。带 60 秒缓存。
    取不到的那部分自动跳过，只拼有的。"""
    period = _period(interval)
    key = (symbol, period)
    now = time.time()
    hit = _CACHE.get(key)
    if hit and now - hit[0] < _TTL:
        return hit[1]

    parts: list[str] = []
    oi = _fmt_oi(_get("/futures/data/openInterestHist",
                      symbol=symbol, period=period, limit=4))
    tk = _fmt_taker(_get("/futures/data/takerlongshortRatio",
                         symbol=symbol, period=period, limit=1))
    ls = _fmt_ls(_get("/futures/data/globalLongShortAccountRatio",
                      symbol=symbol, period=period, limit=1))
    for p in (oi, tk, ls):
        if p:
            parts.append(p)
    parts.extend(_fmt_options(symbol))
    text = "；".join(parts) if parts else ""
    _CACHE[key] = (now, text)
    return text
