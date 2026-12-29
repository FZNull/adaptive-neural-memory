"""End-to-end integration & security tests for the Rust ANM Universal Harness (`anm-harness`).

Runs strictly in Standby mode (0% GPU, never launches llama-server).
Verifies:
- Compiled Studio UI delivery + per-launch X-ANM-Token injection
- Hardened localhost Host (DNS rebinding) and Origin (CSRF/CORS) guards
- Authenticated /api/bootstrap with binary GGUF header scan, hardware profile, and Phase 18/19 benchmarks
- Live /api/models/plan across MoE/MLA/Dense models
- OpenAI /v1/models Bearer authentication
- Live Hugging Face GGUF search + file fit inspection (skipped gracefully if offline)
"""

from __future__ import annotations

import http.client
import json
import re
import socket
import subprocess
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HARNESS_CANDIDATES = [
    ROOT / "harness" / "target" / "release" / "anm-cli.exe",
    ROOT / "harness" / "target" / "debug" / "anm-cli.exe",
    ROOT / "harness" / "target" / "release" / "anm-harness.exe",
    ROOT / "harness" / "target" / "debug" / "anm-harness.exe",
]


def _resolve_harness_bin() -> Path | None:
    for p in HARNESS_CANDIDATES:
        if p.exists():
            return p
    return None


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class TestAnmRustHarnessIntegration(unittest.TestCase):
    def test_standby_http_security_bootstrap_planner_and_hf(self) -> None:
        bin_path = _resolve_harness_bin()
        if bin_path is None:
            self.skipTest("anm-harness.exe not built yet")

        port = _free_port()
        proc = subprocess.Popen(
            [str(bin_path), "serve", "--port", str(port), "--root", str(ROOT)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            html = ""
            for _ in range(40):
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=2) as r:
                        html = r.read().decode("utf-8")
                        break
                except Exception:
                    time.sleep(0.2)

            self.assertIn("anm-session-token", html)
            m = re.search(r'name="anm-session-token"\s+content="([0-9a-f]+)"', html)
            self.assertIsNotNone(m, "Session token meta tag missing in served index.html")
            tok = m.group(1)

            # 1. Missing X-ANM-Token -> 401
            with self.assertRaises(urllib.error.HTTPError) as ctx401:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/api/bootstrap", timeout=3)
            self.assertEqual(ctx401.exception.code, 401)

            # 2. Evil Host header (DNS rebinding guard) -> 403
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
            conn.request("GET", "/api/bootstrap", headers={"Host": "evil.example", "X-ANM-Token": tok})
            self.assertEqual(conn.getresponse().status, 403)
            conn.close()

            # 3. Cross-site Origin header -> 403
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
            conn.request(
                "GET",
                "/api/bootstrap",
                headers={"Origin": "https://evil.example", "X-ANM-Token": tok},
            )
            self.assertEqual(conn.getresponse().status, 403)
            conn.close()

            # 4. Authenticated /api/bootstrap
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/bootstrap",
                headers={"X-ANM-Token": tok},
            )
            with urllib.request.urlopen(req, timeout=10) as r:
                boot = json.loads(r.read().decode("utf-8"))

            self.assertEqual(boot["runtime"]["phase"], "idle")
            self.assertTrue(boot["hardware"]["ram_total_mib"] > 0)
            self.assertGreaterEqual(len(boot["benchmarks"]["humaneval"]), 4)
            self.assertGreaterEqual(len(boot["benchmarks"]["multi_arch"]), 4)
            self.assertGreaterEqual(len(boot["plugins"]), 4)

            # 4b. Sessions, direct plugin tool execution, trajectory recording & checkpoint fork
            s_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/sessions",
                data=json.dumps({"title": "Integration Test", "workspace_dir": str(ROOT)}).encode(),
                headers={"X-ANM-Token": tok, "Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(s_req, timeout=5) as r:
                sess = json.loads(r.read().decode("utf-8"))
            sid = sess["meta"]["id"]
            try:
                tool_req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/tools/run",
                    data=json.dumps(
                        {
                            "tool_name": "fs_list",
                            "args": {"subpath": ""},
                            "session_id": sid,
                            "workspace_dir": str(ROOT),
                        }
                    ).encode(),
                    headers={"X-ANM-Token": tok, "Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(tool_req, timeout=5) as r:
                    tres = json.loads(r.read().decode("utf-8"))
                self.assertTrue(tres["ok"])
                self.assertIn("harness", tres["output"])

                # Fork from step #1
                fk_req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/sessions/{sid}/fork",
                    data=json.dumps({"up_to_seq": 1}).encode(),
                    headers={"X-ANM-Token": tok, "Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(fk_req, timeout=5) as r:
                    forked = json.loads(r.read().decode("utf-8"))
                self.assertEqual(len(forked["steps"]), 1)

                # Verify SSE /stream endpoint parity (accepts full ThinkingMode: auto/off/low/medium/high/xhigh & tools_mode)
                for tm in ("off", "medium", "xhigh"):
                    sse_req = urllib.request.Request(
                        f"http://127.0.0.1:{port}/api/sessions/{sid}/stream",
                        data=json.dumps(
                            {
                                "prompt": "hola",
                                "temperature": 0.2,
                                "max_tokens": 128,
                                "thinking_mode": tm,
                                "tools_mode": "off",
                            }
                        ).encode(),
                        headers={"X-ANM-Token": tok, "Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(sse_req, timeout=5) as r:
                        self.assertIn("text/event-stream", r.headers.get("Content-Type", ""))
                        sse_body = r.read().decode("utf-8")
                    self.assertIn('"type":"user"', sse_body)
                    self.assertIn('"type":"error"', sse_body)

                # Clean up forked session
                del_fk = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/sessions/{forked['meta']['id']}",
                    headers={"X-ANM-Token": tok},
                    method="DELETE",
                )
                urllib.request.urlopen(del_fk, timeout=5).close()
            finally:
                del_s = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/sessions/{sid}",
                    headers={"X-ANM-Token": tok},
                    method="DELETE",
                )
                try:
                    urllib.request.urlopen(del_s, timeout=5).close()
                except Exception:
                    pass

            if boot["models"]:
                first_id = boot["models"][0]["id"]
                plan_req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/models/plan",
                    data=json.dumps({"model_id": first_id, "mode": "balanced", "ctx_size": 16384}).encode(),
                    headers={"X-ANM-Token": tok, "Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(plan_req, timeout=5) as r:
                    plan = json.loads(r.read().decode("utf-8"))
                self.assertEqual(plan["model_id"], first_id)
                self.assertTrue(len(plan["cli_args_preview"]) > 0)

            # 5. OpenAI /v1/models requires persistent Bearer key
            with self.assertRaises(urllib.error.HTTPError) as ctx_v1:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=3)
            self.assertEqual(ctx_v1.exception.code, 401)

            req_v1 = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/models",
                headers={"Authorization": f"Bearer {boot['v1_api_key']}"},
            )
            with urllib.request.urlopen(req_v1, timeout=3) as r:
                v1_list = json.loads(r.read().decode("utf-8"))
            self.assertEqual(v1_list["object"], "list")

            # 6. Live Hugging Face search + tree fit inspection (best-effort if online)
            try:
                req_hf = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/hf/search?q=Qwen3-30B-A3B&limit=4",
                    headers={"X-ANM-Token": tok},
                )
                with urllib.request.urlopen(req_hf, timeout=15) as r:
                    hf_s = json.loads(r.read().decode("utf-8"))
                self.assertGreater(len(hf_s["repos"]), 0)
                repo_id = hf_s["repos"][0]["id"]

                req_f = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/hf/files?repo={repo_id}",
                    headers={"X-ANM-Token": tok},
                )
                with urllib.request.urlopen(req_f, timeout=25) as r:
                    hf_f = json.loads(r.read().decode("utf-8"))
                self.assertIn("files", hf_f)
                non_aux = [f for f in hf_f["files"] if not f.get("is_auxiliary")]
                if non_aux:
                    f0 = non_aux[0]
                    self.assertIn("probe", f0)
                    p = f0["probe"]
                    self.assertTrue(p["supported_by_engine"])
                    self.assertEqual(p["model_kind"], "moe")

                    # Direct /api/hf/probe endpoint check (hits cache or HTTP Range)
                    probe_url = (
                        f"http://127.0.0.1:{port}/api/hf/probe"
                        f"?repo={urllib.request.quote(repo_id, safe='')}"
                        f"&file={urllib.request.quote(f0['path'], safe='')}"
                        f"&size={f0['size_bytes']}"
                    )
                    req_p = urllib.request.Request(probe_url, headers={"X-ANM-Token": tok})
                    with urllib.request.urlopen(req_p, timeout=15) as r:
                        pr = json.loads(r.read().decode("utf-8"))
                    self.assertEqual(pr["probe"]["architecture"], p["architecture"])
            except urllib.error.URLError:
                pass
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except Exception:
                proc.kill()
            if proc.stdout:
                proc.stdout.close()
            if proc.stderr:
                proc.stderr.close()


if __name__ == "__main__":
    unittest.main()
