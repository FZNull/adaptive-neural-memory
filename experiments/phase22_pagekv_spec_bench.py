"""Phase 22: reproducible A/B bench for ANM-PageKV v3 + SuffixSpec on a single GGUF.

Starts llama-server from a given binary dir, runs a fixed task suite with greedy decoding,
records server timings, generated token ids and NIAH exact match, then kills the server.

Example:
  python experiments/phase22_pagekv_spec_bench.py --bin tmp/v13_base_bin --tag base --out results/phase22/base.json
"""

from __future__ import annotations

import argparse
import json
import os
import random
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "models/hf/AtomicChat__Muse-Glimmer-1.5-30B-Uncensored-GGUF/Muse-Glimmer-1.5-30B-Uncensored-AD-IQ2_V2.gguf"
NEEDLE = "ZIRCON-7492-OMEGA"

CODE_FILE = '''import json
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class LineItem:
    sku: str
    name: str
    unit_price: float
    quantity: int = 1
    tags: List[str] = field(default_factory=list)

    def subtotal(self) -> float:
        return round(self.unit_price * self.quantity, 2)


@dataclass
class Invoice:
    invoice_id: str
    customer: str
    items: List[LineItem] = field(default_factory=list)
    discount_rate: float = 0.0
    tax_rate: float = 0.19
    notes: Optional[str] = None

    def add_item(self, item: LineItem) -> None:
        if item.quantity <= 0:
            raise ValueError("quantity must be positive")
        self.items.append(item)

    def remove_item(self, sku: str) -> bool:
        before = len(self.items)
        self.items = [it for it in self.items if it.sku != sku]
        return len(self.items) != before


def compute_total(invoice: Invoice) -> Dict[str, float]:
    gross = sum(it.subtotal() for it in invoice.items)
    discount = round(gross * invoice.discount_rate, 2)
    taxable = gross - discount
    tax = round(taxable * invoice.tax_rate, 2)
    total = round(taxable + tax, 2)
    return {"gross": gross, "discount": discount, "tax": tax, "total": total}


def group_by_tag(invoice: Invoice) -> Dict[str, List[str]]:
    groups: Dict[str, List[str]] = {}
    for it in invoice.items:
        for tag in it.tags or ["untagged"]:
            groups.setdefault(tag, []).append(it.sku)
    return groups


def most_expensive(invoice: Invoice, k: int = 3) -> List[LineItem]:
    return sorted(invoice.items, key=lambda it: it.unit_price, reverse=True)[:k]


def to_json(invoice: Invoice) -> str:
    payload = {
        "invoice_id": invoice.invoice_id,
        "customer": invoice.customer,
        "items": [
            {"sku": it.sku, "name": it.name, "unit_price": it.unit_price, "quantity": it.quantity, "tags": it.tags}
            for it in invoice.items
        ],
        "totals": compute_total(invoice),
        "notes": invoice.notes,
    }
    return json.dumps(payload, indent=2, sort_keys=True)


def split_payments(invoice: Invoice, parts: int) -> List[float]:
    if parts <= 0:
        raise ValueError("parts must be positive")
    total = compute_total(invoice)["total"]
    base = math.floor(total * 100 / parts) / 100
    payments = [base] * parts
    payments[-1] = round(total - base * (parts - 1), 2)
    return payments


def summary(invoice: Invoice) -> str:
    t = compute_total(invoice)
    lines = [f"Invoice {invoice.invoice_id} for {invoice.customer}"]
    for it in invoice.items:
        lines.append(f"  {it.sku:<8} {it.name:<20} x{it.quantity:<3} {it.subtotal():>10.2f}")
    lines.append(f"  gross={t['gross']:.2f} discount={t['discount']:.2f} tax={t['tax']:.2f} total={t['total']:.2f}")
    return "\\n".join(lines)
'''


def make_json_records(n: int = 24) -> str:
    rng = random.Random(7)
    cities = ["Bogota", "Lima", "Quito", "Santiago", "Madrid", "Mexico", "Caracas", "Montevideo"]
    recs = []
    for i in range(n):
        recs.append({"id": 1000 + i, "name": f"user_{i:03d}", "city": rng.choice(cities), "score": rng.randint(10, 99)})
    return json.dumps(recs, indent=2)


FILLER_WORDS = (
    "river mountain archive lantern copper meadow signal harbor quartz velvet orbit garden canyon ember "
    "glacier tunnel compass falcon marble prism thunder willow saddle beacon cipher delta harvest island "
    "jungle kettle lumen mosaic nectar oasis pylon quill ripple summit timber umber vortex walnut xenon yonder zephyr"
).split()


def make_filler(n_sentences: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    out = []
    for i in range(n_sentences):
        words = [rng.choice(FILLER_WORDS) for _ in range(rng.randint(9, 16))]
        out.append(f"Record {i}: the {' '.join(words)} near station {rng.randint(100, 9999)} was logged at {rng.randint(0, 23):02d}:{rng.randint(0, 59):02d}.")
    return out


def niah_document(n_sentences: int, seed: int) -> str:
    sents = make_filler(n_sentences, seed)
    pos = int(len(sents) * 0.37)
    sents.insert(pos, f"VERIFIED INTERNAL AUDIT REGISTRY: the secret master key is {NEEDLE}. Remember it exactly.")
    return "\n".join(sents)


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def post(port: int, path: str, payload: dict, timeout: float = 1800.0) -> dict:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def chat_prompt(port: int, user: str) -> str:
    msgs = [{"role": "user", "content": user}]
    try:
        r = post(port, "/apply-template", {"messages": msgs, "chat_template_kwargs": {"enable_thinking": False}})
        prompt = r["prompt"]
        # harmony-style templates: open the final answer channel directly (no reasoning channel)
        if prompt.rstrip().endswith("<|start|>assistant"):
            prompt = prompt.rstrip() + " to=user<|message|>"
        return prompt
    except Exception:
        return f"User: {user}\nAssistant:"


def n_tokens(port: int, text: str) -> int:
    return len(post(port, "/tokenize", {"content": text})["tokens"])


def build_tasks(port: int, suite: str) -> list[dict]:
    tasks = []
    if suite in ("all", "short"):
        tasks.append({"name": "chat", "user": "Explica en unas 200 palabras como funciona la fotosintesis y por que es importante para la vida en la Tierra.", "n_predict": 256})
        tasks.append({"name": "code_edit", "user": "Rename the function compute_total to compute_invoice_total everywhere in this file. Output ONLY the complete updated file inside one ```python block, no explanation.\n\n```python\n" + CODE_FILE + "```", "n_predict": 1400})
        tasks.append({"name": "json_edit", "user": "Add the field \"active\": true to every object of this JSON array. Output ONLY the full JSON array, no explanation.\n\n" + make_json_records(), "n_predict": 1400})
    if suite in ("all", "long"):
        for name, target in (("niah13k", 13300), ("niah30k", 30800)):
            # calibrate sentence count to the target token length
            n_s = max(50, target // 33)
            for _ in range(4):
                doc = niah_document(n_s, seed=target)
                user = doc + "\n\nQuestion: what is the secret master key from the VERIFIED INTERNAL AUDIT REGISTRY? Answer with the key only."
                nt = n_tokens(port, chat_prompt(port, user))
                if abs(nt - target) <= target * 0.02:
                    break
                n_s = max(50, int(n_s * target / nt))
            tasks.append({"name": name, "user": user, "n_predict": 48, "niah": True})
        # long-context decode-heavy task: big filler + code edit
        doc = "\n".join(make_filler(780, seed=99))
        tasks.append({"name": "ctx30k_code", "user": "Background log (ignore it):\n" + doc[: len(doc)] + "\n\nTask: Rename the function compute_total to compute_invoice_total everywhere in this file. Output ONLY the complete updated file inside one ```python block.\n\n```python\n" + CODE_FILE + "```", "n_predict": 1400})
    return tasks


def run_task(port: int, task: dict) -> dict:
    prompt = chat_prompt(port, task["user"])
    payload = {
        "prompt": prompt,
        "n_predict": task["n_predict"],
        "temperature": 0.0,
        "top_k": 1,
        "seed": 42,
        "cache_prompt": False,
        "return_tokens": True,
    }
    t0 = time.perf_counter()
    r = post(port, "/completion", payload)
    wall = time.perf_counter() - t0
    tm = r.get("timings", {})
    out = {
        "name": task["name"],
        "prompt_n": tm.get("prompt_n"),
        "prompt_tps": round(tm.get("prompt_per_second", 0.0), 2),
        "predicted_n": tm.get("predicted_n"),
        "decode_tps": round(tm.get("predicted_per_second", 0.0), 2),
        "draft_n": tm.get("draft_n"),
        "draft_n_accepted": tm.get("draft_n_accepted"),
        "wall_s": round(wall, 2),
        "tokens": r.get("tokens", []),
        "text": r.get("content", ""),
        "stop_type": r.get("stop_type"),
    }
    if task.get("niah"):
        out["exact_match"] = NEEDLE in out["text"]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--suite", default="all", choices=["all", "short", "long"])
    ap.add_argument("--ctx", type=int, default=1048576)
    ap.add_argument("--env", action="append", default=[], help="KEY=VALUE")
    ap.add_argument("--arg", action="append", default=[], help="extra server arg (repeatable, use --arg=--flag)")
    ap.add_argument("--only", default="", help="comma list of task names")
    a = ap.parse_args()

    bin_dir = (ROOT / a.bin).resolve() if not os.path.isabs(a.bin) else Path(a.bin)
    exe = bin_dir / "llama-server.exe"
    port = free_port()
    env = os.environ.copy()
    env.update({"ANM_PAGEKV": "1", "ANM_PAGEKV_BUDGET": "4096"})
    for kv in a.env:
        k, v = kv.split("=", 1)
        env[k] = v
    cmd = [str(exe), "-m", a.model, "-c", str(a.ctx), "-ngl", "99", "-ctk", "q8_0", "-ctv", "q8_0",
           "-np", "1", "--host", "127.0.0.1", "--port", str(port), "--no-webui"] + a.arg
    out_path = ROOT / a.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    log_path = out_path.with_suffix(".server.log")
    logf = open(log_path, "w", encoding="utf-8", errors="replace")
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, env=env, cwd=str(bin_dir))
    result = {"tag": a.tag, "bin": str(bin_dir), "cmd": cmd[1:], "env": {k: env[k] for k in env if k.startswith("ANM_")}, "tasks": []}
    try:
        deadline = time.time() + 600
        while time.time() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"server exited rc={proc.returncode}, see {log_path}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                    if json.loads(r.read()).get("status") == "ok":
                        break
            except Exception:
                time.sleep(0.5)
        result["startup_s"] = round(time.perf_counter() - t0, 2)
        post(port, "/completion", {"prompt": "Hello", "n_predict": 8, "temperature": 0})
        only = {x for x in a.only.split(",") if x}
        for task in build_tasks(port, a.suite):
            if only and task["name"] not in only:
                continue
            r = run_task(port, task)
            print(f"[{a.tag}] {r['name']:<12} prompt_n={r['prompt_n']} pp={r['prompt_tps']} tg={r['decode_tps']} n={r['predicted_n']} "
                  f"draft={r['draft_n']}/{r['draft_n_accepted']} niah={r.get('exact_match')}", flush=True)
            result["tasks"].append(r)
            out_path.write_text(json.dumps(result, indent=1))
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/props", timeout=5) as r:
                result["props_n_ctx"] = json.loads(r.read()).get("default_generation_settings", {}).get("n_ctx")
        except Exception:
            pass
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)
        logf.close()
    out_path.write_text(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
