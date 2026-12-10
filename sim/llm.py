"""调用 command_code 网关的 DeepSeek。只负责发请求、取 JSON。

key 读取顺序：环境变量 CC_KEY > D:\\cl\\commandcode_key.txt。
不硬编码 key，不提交 key。
"""
from __future__ import annotations
import json
import os
import time
from pathlib import Path
import httpx

BASE = "https://api.commandcode.ai/provider/v1"
MODEL = "deepseek/deepseek-v4.1-flash"
_KEY_FILE = Path(r"D:\cl\commandcode_key.txt")


def _key() -> str:
    k = os.environ.get("CC_KEY")
    if k:
        return k.strip()
    return _KEY_FILE.read_text(encoding="utf-8").strip()


def chat(system: str, user: str, max_tokens: int = 2048,
         temperature: float = 0.7, reasoning_effort: str = "low",
         retries: int = 3) -> tuple[str, dict]:
    """发一次对话，返回 (正文文本, usage)。失败按状态码重试。
    reasoning_effort=low 让 DeepSeek 少想、快出 JSON（实测 reasoning 3000->~120）。"""
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "reasoning_effort": reasoning_effort,
    }
    headers = {"content-type": "application/json", "authorization": f"Bearer {_key()}"}
    last = None
    for attempt in range(retries):
        try:
            r = httpx.post(f"{BASE}/chat/completions", headers=headers,
                           json=payload, timeout=120)
            if r.status_code == 200:
                d = r.json()
                return d["choices"][0]["message"]["content"], d.get("usage", {})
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
