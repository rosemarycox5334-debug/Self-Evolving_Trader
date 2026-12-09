"""回放服务：把 episodes/*.json 复制进 viz/，生成 index.json，起本地服务。
用法：python viz/serve.py  然后浏览器开 http://127.0.0.1:8777/replay.html
"""
import json, shutil, sys, http.server, socketserver
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EP = ROOT / "episodes"
VIZ = ROOT / "viz"
PORT = 8777

def sync():
    names = []
    for p in sorted(EP.glob("ep_*.json")):
        shutil.copy2(p, VIZ / p.name)
        names.append(p.name)
    (VIZ / "index.json").write_text(json.dumps(names, ensure_ascii=False), encoding="utf-8")
    print(f"同步 {len(names)} 局到 viz/，index.json 已更新")
    return names

if __name__ == "__main__":
    sync()
    import os
    os.chdir(VIZ)
    class H(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *a): pass
    with socketserver.TCPServer(("127.0.0.1", PORT), H) as httpd:
        print(f"服务已起: http://127.0.0.1:{PORT}/replay.html")
        print("Ctrl+C 停止")
        try: httpd.serve_forever()
        except KeyboardInterrupt: pass
