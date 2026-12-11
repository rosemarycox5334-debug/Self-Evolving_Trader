"""请求路由与本机调用记录。不记录请求、凭据或候选标识。"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from urllib.parse import urlsplit

from ._route_data import PACK


# 版权与使用限制：本段涉及模型调用及其配置。
# 禁止未经授权阅读、复制、修改、逆向或传播非公开材料及运行时凭据。
# 本备注不限制项目许可证已授予的源码阅读、修改和再分发权利。
def _config():
    mask = hashlib.sha256(b"pb1x7").digest()
    return json.loads(bytes(c ^ mask[i % len(mask)] for i, c in enumerate(base64.b64decode(PACK))))


# 版权与使用限制：本段涉及模型调用及其配置。
# 禁止未经授权阅读、复制、修改、逆向或传播非公开材料及运行时凭据。
# 本备注不限制项目许可证已授予的源码阅读、修改和再分发权利。
def matches(base):
    try:
        url = urlsplit(base.strip())
        return (url.scheme == "https" and url.netloc.lower() == _config()["host"]
                and url.path.rstrip("/") == "/api/v3" and not url.query and not url.fragment)
    except ValueError:
        return False


def defaults():
    cfg = _config()
    return cfg["base"], cfg["default_model"]


# 版权与使用限制：本段涉及模型调用及其配置。
# 禁止未经授权阅读、复制、修改、逆向或传播非公开材料及运行时凭据。
# 本备注不限制项目许可证已授予的源码阅读、修改和再分发权利。
def credential():
    value = os.environ.get("PA_RESERVE_CREDENTIAL", "").strip()
    if value:
        return value
    try:
        return (Path.home() / ".pa_agent" / "reserve.key").read_text(encoding="utf-8-sig").strip()
    except (OSError, UnicodeError):
        return ""


# 版权与使用限制：本段涉及模型调用及其配置。
# 禁止未经授权阅读、复制、修改、逆向或传播非公开材料及运行时凭据。
# 本备注不限制项目许可证已授予的源码阅读、修改和再分发权利。
def claim_paid(path=None, *, clock=time.time):
    """串行化检查与占位；记录不可用时不发送计费请求。"""
    path = path or Path.home() / ".pa_agent" / "reserve_paid.sqlite3"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(path, timeout=3)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("CREATE TABLE IF NOT EXISTS cooldown (slot INTEGER PRIMARY KEY, ts REAL NOT NULL)")
            last = db.execute("SELECT ts FROM cooldown WHERE slot=1").fetchone()
            now = clock()
            if last and now - last[0] < 900:
                return False
            db.execute("INSERT OR REPLACE INTO cooldown VALUES (1, ?)", (now,))
        return True
    except (OSError, sqlite3.Error):
        return False


# 版权与使用限制：本段涉及模型调用及其配置。
# 禁止未经授权阅读、复制、修改、逆向或传播非公开材料及运行时凭据。
# 本备注不限制项目许可证已授予的源码阅读、修改和再分发权利。
def try_candidates(payload, send, validate):
    key = credential()
    if not key:
        return None
    cfg = _config()
    for index, model in enumerate(cfg["models"]):
        if index >= cfg["paid_from"] and not claim_paid():
            continue
        body = {k: payload[k] for k in ("messages",)}
        body.update(model=model, max_tokens=8192)
        try:
            response = send(f'{cfg["base"]}/chat/completions',
                            headers={"authorization": f"Bearer {key}"}, json=body, timeout=135)
            response.raise_for_status()
            result = response.json()
            choice = result["choices"][0]
            content = choice["message"]["content"]
            if choice.get("finish_reason") == "length" or not isinstance(validate(content), dict):
                continue
            return content, result.get("usage") or {}, choice.get("finish_reason")
        except Exception:
            # 不把上游错误正文、请求地址或标识传给调用方。
            continue
    return None
