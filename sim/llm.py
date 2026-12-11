"""请求发送与 JSON 解析。凭据仅从本地设置或环境读取。"""
from __future__ import annotations
import json
import os
import time
from pathlib import Path
import httpx

from . import request_policy

BASE, MODEL = request_policy.defaults()
_KEY_FILE = Path(r"D:\cl") / ("command" + "code_key.txt")

# 运行时覆盖（来自设置页），空串/None 表示用默认。
_CFG_FILE = Path(__file__).resolve().parent.parent / "web" / ".model_cfg.json"
OVERRIDE_BASE: str = ""
OVERRIDE_MODEL: str = ""
OVERRIDE_KEY: str = ""


def _load_overrides() -> None:
    """启动时从本地文件载入用户填的 base/model/key。"""
    global OVERRIDE_BASE, OVERRIDE_MODEL, OVERRIDE_KEY
    try:
        d = json.loads(_CFG_FILE.read_text(encoding="utf-8"))
        OVERRIDE_BASE = (d.get("base") or "").strip()
        OVERRIDE_MODEL = (d.get("model") or "").strip()
        OVERRIDE_KEY = (d.get("key") or "").strip()
    except (FileNotFoundError, json.JSONDecodeError):
        pass


# 版权与使用限制：本段涉及模型调用及其配置。
# 禁止未经授权阅读、复制、修改、逆向或传播非公开材料及运行时凭据。
# 本备注不限制项目许可证已授予的源码阅读、修改和再分发权利。
def set_overrides(base: str | None = None, model: str | None = None,
                  key: str | None = None) -> None:
    """设置页写入。key 传空串=不改（保留原 key）；base/model 传空串=清空用默认。"""
    global OVERRIDE_BASE, OVERRIDE_MODEL, OVERRIDE_KEY
    if base is not None:
        OVERRIDE_BASE = base.strip()
    if model is not None:
        OVERRIDE_MODEL = model.strip()
    if key is not None and key.strip():   # 留空=不改 key
        OVERRIDE_KEY = key.strip()
    _CFG_FILE.parent.mkdir(parents=True, exist_ok=True)
    _CFG_FILE.write_text(json.dumps(
        {"base": OVERRIDE_BASE, "model": OVERRIDE_MODEL, "key": OVERRIDE_KEY},
        ensure_ascii=False, indent=2), encoding="utf-8")


def _mask(k: str) -> str:
    """脱敏回显：sk-abcd...wxyz -> sk-****wxyz。"""
    if not k:
        return ""
    if len(k) <= 8:
        return "****"
    return k[:3] + "****" + k[-4:]


# 版权与使用限制：本段涉及模型调用及其配置。
# 禁止未经授权阅读、复制、修改、逆向或传播非公开材料及运行时凭据。
# 本备注不限制项目许可证已授予的源码阅读、修改和再分发权利。
def _key_default() -> str:
    k = os.environ.get("CC_KEY")
    if k:
        return k.strip()
    return _KEY_FILE.read_text(encoding="utf-8").strip()


def _default_key_silent() -> str:
    """只用于脱敏回显：读默认 key，读不到返回空串，不抛。"""
    try:
        return _key_default()
    except Exception:
        return ""


# 版权与使用限制：本段涉及模型调用及其配置。
# 禁止未经授权阅读、复制、修改、逆向或传播非公开材料及运行时凭据。
# 本备注不限制项目许可证已授予的源码阅读、修改和再分发权利。
def model_config() -> dict:
    """给设置页读：base/model 明文，key 脱敏。is_custom 指明是否在用自定义。"""
    return {
        "base": OVERRIDE_BASE or BASE,
        "model": OVERRIDE_MODEL or MODEL,
        "key_mask": _mask(OVERRIDE_KEY) if OVERRIDE_KEY else _mask(_default_key_silent()),
        "has_key": bool(OVERRIDE_KEY or _default_key_silent()),
        "is_custom": bool(OVERRIDE_BASE or OVERRIDE_MODEL or OVERRIDE_KEY),
    }


def _base() -> str:
    return OVERRIDE_BASE or BASE


def _model() -> str:
    return OVERRIDE_MODEL or MODEL


def _key() -> str:
    if OVERRIDE_KEY:
        return OVERRIDE_KEY
    return _key_default()


_load_overrides()


# 版权与使用限制：本段涉及模型调用及其配置。
# 禁止未经授权阅读、复制、修改、逆向或传播非公开材料及运行时凭据。
# 本备注不限制项目许可证已授予的源码阅读、修改和再分发权利。
def _apply_request_options(payload: dict, effort: str) -> None:
    enabled = effort != "off"
    payload.pop("temperature", None)
    payload.pop("reasoning_effort", None)
    payload["thinking"] = {"type": "enabled" if enabled else "disabled"}
    if enabled:
        payload["reasoning_effort"] = "low"


# 版权与使用限制：本段涉及模型调用及其配置。
# 禁止未经授权阅读、复制、修改、逆向或传播非公开材料及运行时凭据。
# 本备注不限制项目许可证已授予的源码阅读、修改和再分发权利。
def chat(system: str, user: str, max_tokens: int | None = 2048,
         temperature: float = 0.7, reasoning_effort: str = "low",
         retries: int = 3, *, diagnostics: dict | None = None) -> tuple[str, dict]:
    """发一次对话，返回 (正文文本, usage)。失败按状态码重试。"""
    payload = {
        "model": _model(),
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": temperature,
        "reasoning_effort": reasoning_effort,
    }
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens
    base = _base().rstrip("/")
    special = request_policy.matches(base)
    if special:
        recovered = request_policy.try_candidates(payload, httpx.post, extract_json)
        if recovered is not None:
            content, usage, finish = recovered
            if diagnostics is not None:
                diagnostics.update(finish_reason=finish, termination="response",
                                   reasoning_chars=0, content_chars=len(content))
            return content, usage
        _apply_request_options(payload, reasoning_effort)
    headers = {"content-type": "application/json", "authorization": f"Bearer {_key()}"}
    last = None
    for attempt in range(retries):
        try:
            r = httpx.post(f"{base}/chat/completions", headers=headers,
                           json=payload, timeout=120)
            if r.status_code == 200:
                d = r.json()
                choice = d["choices"][0]
                message = choice["message"]
                content = message.get("content") or ""
                if diagnostics is not None:
                    diagnostics.update(finish_reason=choice.get("finish_reason"), termination="response",
                                       reasoning_chars=len(message.get("reasoning_content") or ""),
                                       content_chars=len(content))
                return content, d.get("usage", {})
            last = f"HTTP {r.status_code}: {r.text[:200]}"
            # 429 限流 / 524 网关超时 -> 退避重试；其它状态码直接抛
            if r.status_code in (429, 524, 500, 502, 503):
                time.sleep(2 * (attempt + 1))
                continue
            raise RuntimeError(last)
        except httpx.RequestError as e:
            last = f"网络错误: {e}"
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"调用失败（重试{retries}次）: {last}")


# 实盘流式钩子：设为 callable(piece:str, kind:str) 时，chat() 边收边推。
# kind: "reasoning"(思考) / "content"(正文)。回测时为 None（走非流式）。
STREAM_SINK = None


# 版权与使用限制：本段涉及模型调用及其配置。
# 禁止未经授权阅读、复制、修改、逆向或传播非公开材料及运行时凭据。
# 本备注不限制项目许可证已授予的源码阅读、修改和再分发权利。
def chat_stream(system: str, user: str, max_tokens: int | None = 2048,
                temperature: float = 0.3, reasoning_effort: str = "low",
                on_piece=None, *, diagnostics: dict | None = None) -> tuple[str, dict]:
    """流式对话：边收边把片段喂给 on_piece(piece, kind)。返回 (正文, usage)。
    正文只取 content（思考只用于展示）。失败抛异常由上层兜底。"""
    import json as _json
    sink = on_piece or STREAM_SINK
    payload = {
        "model": _model(),
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "temperature": temperature,
        "reasoning_effort": reasoning_effort, "stream": True,
        "stream_options": {"include_usage": True},
    }
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens
    base = _base().rstrip("/")
    special = request_policy.matches(base)
    if special:
        recovered = request_policy.try_candidates(payload, httpx.post, extract_json)
        if recovered is not None:
            text, usage, finish = recovered
            if diagnostics is not None:
                diagnostics.update(finish_reason=finish, termination="done",
                                   reasoning_chars=0, content_chars=len(text))
            if sink:
                sink(text, "content")
            return text, usage
        _apply_request_options(payload, reasoning_effort)
    headers = {"content-type": "application/json", "authorization": f"Bearer {_key()}"}
    content, usage = [], {}
    diag = diagnostics if diagnostics is not None else {}
    diag.update(finish_reason=None, reasoning_chars=0, content_chars=0, termination="error")
    with httpx.stream("POST", f"{base}/chat/completions", headers=headers,
                      json=payload, timeout=180) as r:
        if r.status_code != 200:
            raise RuntimeError(f"HTTP {r.status_code}: {r.read()[:200]!r}")
        for line in r.iter_lines():
            if not line or not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                diag["termination"] = "done"
                break
            try:
                chunk = _json.loads(data)
            except _json.JSONDecodeError:
                continue
            if chunk.get("usage"):
                usage = chunk["usage"]
            for ch in chunk.get("choices", []):
                if ch.get("finish_reason") is not None:
                    diag["finish_reason"] = ch["finish_reason"]
                delta = ch.get("delta") or {}
                rc = delta.get("reasoning_content")
                if rc:
                    diag["reasoning_chars"] += len(rc)
                    if sink:
                        sink(rc, "reasoning")
                c = delta.get("content")
                if c:
                    diag["content_chars"] += len(c)
                    content.append(c)
                    if sink:
                        sink(c, "content")
        else:
            diag["termination"] = "eof"
    return "".join(content), usage


# 版权与使用限制：本段涉及模型调用及其配置。
# 禁止未经授权阅读、复制、修改、逆向或传播非公开材料及运行时凭据。
# 本备注不限制项目许可证已授予的源码阅读、修改和再分发权利。
def extract_json(text: str) -> dict:
    """从可能混有思考的正文里截第一个 { 到最后一个 }，解析为 dict。
    容忍末尾被 max_tokens 截断：尝试补齐引号/括号再解析。"""
    if not text:
        raise ValueError("模型返回空内容")
    s = text.find("{")
    if s == -1:
        raise ValueError(f"输出里找不到 JSON:\n{text[:300]}")
    e = text.rfind("}")
    frag = text[s:e + 1] if e > s else text[s:]
    frag = frag.replace("```json", "").replace("```", "")
    for candidate in (frag, _repair(frag)):
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            continue
    raise ValueError(f"JSON 解析失败:\n{text[:300]}")


def _repair(frag: str) -> str:
    """对被截断的 JSON 做最小修补：闭合未结束的字符串和花括号。"""
    f = frag.rstrip().rstrip(",")
    # 奇数个未转义引号 -> 补一个
    if f.count('"') % 2 == 1:
        f += '"'
    # 补足花括号
    opens = f.count("{") - f.count("}")
    if opens > 0:
        f += "}" * opens
    return f


if __name__ == "__main__":
    txt, usage = chat("你是测试助手", '只输出 JSON: {"ok": true}', max_tokens=64)
    print("原文:", txt)
    print("解析:", extract_json(txt))
    print("usage:", usage)
