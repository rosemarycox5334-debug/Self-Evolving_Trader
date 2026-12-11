"""只读 MT5 终端行情；不连接交易接口，不要求币安模式安装 MT5。"""
from __future__ import annotations

import pandas as pd

PRESETS = ["XAUUSD", "EURUSD", "GBPUSD", "USDJPY", "XAGUSD"]
_TIMEFRAMES = {"1m": "M1", "5m": "M5", "15m": "M15", "30m": "M30",
               "1h": "H1", "2h": "H2", "4h": "H4", "1d": "D1"}
_COLUMNS = ["time", "open", "high", "low", "close", "tick_volume"]
_mt5 = None


def _terminal():
    global _mt5
    if _mt5 is not None:
        info = _mt5.terminal_info()
        if info is not None and info.connected:
            return _mt5
        _mt5.shutdown()
        _mt5 = None
    try:
        import MetaTrader5 as mt5
    except ImportError as exc:
        raise RuntimeError("未安装 MetaTrader5 Python 包（pip install MetaTrader5）") from exc
    if not mt5.initialize(timeout=3000):
        raise RuntimeError(f"MT5 终端连接失败，请打开终端并登录：{mt5.last_error()}")
    info = mt5.terminal_info()
    if info is None or not info.connected:
        mt5.shutdown()
        raise RuntimeError("MT5 终端未连接经纪商，请检查登录和网络")
    _mt5 = mt5
    return mt5


def klines(symbol: str, interval: str, limit: int) -> tuple[pd.DataFrame, dict]:
    mt5 = _terminal()
    if not mt5.symbol_select(symbol, True):
        raise RuntimeError(f"MT5 找不到品种 {symbol}，请使用终端中的完整名称（含后缀）")
    timeframe = getattr(mt5, "TIMEFRAME_" + _TIMEFRAMES[interval])
    rates = mt5.copy_rates_from_pos(symbol, timeframe, 0, limit + 1)
    if rates is None or len(rates) < 2:
        raise RuntimeError(f"MT5 暂无足够行情：{symbol} {interval}（{mt5.last_error()}）")
    rows = [{"time": int(r["time"]), **{k: float(r[k]) for k in _COLUMNS[1:]}} for r in rates]
    # MT5 按旧到新返回，位置 0 的最新一根只用于显示，不交给 AI。
    return pd.DataFrame(rows[:-1], columns=_COLUMNS), rows[-1]
