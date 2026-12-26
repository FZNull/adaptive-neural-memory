"""Phase 5 Multi-LoRA Ecosystem:
1. Harvests oracle-verified STaR datasets for two additional specialists (`code` and `data`)
   with strict train / unseen-holdout splits.
2. Trains both rank-8 QLoRA adapters cleanly INSIDE 8 GB dedicated VRAM (fixing Phase 4's
   WDDM spill by keeping lm_head in bf16, rank=8, max_len=384) and exports directly to GGUF v3.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from anm.engine import ExecutionEngine, PersistentMemory
from experiments.phase2_benchmark import answer_matches


@dataclass(frozen=True)
class MultiLoraExample:
    eid: str
    domain: str  # "code" | "data"
    split: str   # "train" | "holdout"
    prompt: str
    verified_code: str
    expected: str
    tol: float = 1e-2


def _make_balanced_subarray(eid: str, split: str, nums: list[int]) -> MultiLoraExample:
    bal, seen, best = 0, {0: -1}, 0
    for i, v in enumerate(nums):
        bal += 1 if v % 2 == 0 else -1
        if bal in seen:
            best = max(best, i - seen[bal])
        else:
            seen[bal] = i
    prompt = (
        "Write a Python algorithm to find the length of the longest contiguous subarray with an "
        f"equal number of even and odd integers on:\nnums = {nums}\nReturn only the integer length."
    )
    code = (
        f"nums = {nums!r}\n"
        "bal, seen, best = 0, {0: -1}, 0\n"
        "for i, v in enumerate(nums):\n"
        "    bal += 1 if v % 2 == 0 else -1\n"
        "    if bal in seen:\n"
        "        best = max(best, i - seen[bal])\n"
        "    else:\n"
        "        seen[bal] = i\n"
        "print(best)"
    )
    return MultiLoraExample(eid, "code", split, prompt, code, str(best), tol=1e-4)


def _make_coin_dp(eid: str, split: str, cases: list[tuple[list[int], int]]) -> MultiLoraExample:
    def mc(cs: list[int], t: int) -> int:
        dp = [10**9] * (t + 1)
        dp[0] = 0
        for x in range(1, t + 1):
            for c in cs:
                if c <= x and dp[x - c] + 1 < dp[x]:
                    dp[x] = dp[x - c] + 1
        return dp[t]

    ans = sum(mc(c, t) for c, t in cases)
    parts = [f"minimum coins from {c} for sum {t}" for c, t in cases]
    prompt = "Using dynamic programming, compute the exact sum of: " + ", PLUS ".join(parts) + ". Return only the integer."
    code = (
        "def mc(coins, target):\n"
        "    dp = [10**9] * (target + 1)\n"
        "    dp[0] = 0\n"
        "    for x in range(1, target + 1):\n"
        "        for c in coins:\n"
        "            if c <= x and dp[x - c] + 1 < dp[x]:\n"
        "                dp[x] = dp[x - c] + 1\n"
        "    return dp[target]\n"
        f"cases = {cases!r}\n"
        "print(sum(mc(c, t) for c, t in cases))"
    )
    return MultiLoraExample(eid, "code", split, prompt, code, str(ans), tol=1e-4)


def _make_intervals(eid: str, split: str, ivs: list[list[int]]) -> MultiLoraExample:
    s = sorted(ivs)
    m: list[list[int]] = []
    for a, b in s:
        if not m or a > m[-1][1]:
            m.append([a, b])
        else:
            m[-1][1] = max(m[-1][1], b)
    ans = sum(b - a for a, b in m)
    prompt = (
        f"Given half-open intervals {ivs}, merge all overlapping or touching intervals "
        "and compute the exact total integer length covered."
    )
    code = (
        f"ivs = sorted({ivs!r})\n"
        "merged = []\n"
        "for a, b in ivs:\n"
        "    if not merged or a > merged[-1][1]:\n"
        "        merged.append([a, b])\n"
        "    else:\n"
        "        merged[-1][1] = max(merged[-1][1], b)\n"
        "print(sum(b - a for a, b in merged))"
    )
    return MultiLoraExample(eid, "code", split, prompt, code, str(ans), tol=1e-4)


def _make_dijkstra(eid: str, split: str, edges: list[tuple[str, str, int]], src: str, dst: str) -> MultiLoraExample:
    import heapq
    g: dict[str, list[tuple[str, int]]] = {}
    for u, v, w in edges:
        g.setdefault(u, []).append((v, w))
        g.setdefault(v, [])
    dist = {src: 0}
    pq = [(0, src)]
    while pq:
        du, u = heapq.heappop(pq)
        if du > dist.get(u, 10**9):
            continue
        for v, w in g[u]:
            if du + w < dist.get(v, 10**9):
                dist[v] = du + w
                heapq.heappush(pq, (du + w, v))
    ans = dist[dst]
    edge_str = ", ".join(f"{u}->{v}:{w}" for u, v, w in edges)
    prompt = f"Find the exact shortest path distance from {src} to {dst} in directed weighted graph: {edge_str}. Return only the integer."
    code = (
        "import heapq\n"
        f"edges = {edges!r}\n"
        "g = {}\n"
        "for u, v, w in edges:\n"
        "    g.setdefault(u, []).append((v, w))\n"
        "    g.setdefault(v, [])\n"
        f"dist = {{{src!r}: 0}}\n"
        f"pq = [(0, {src!r})]\n"
        "while pq:\n"
        "    du, u = heapq.heappop(pq)\n"
        "    if du > dist.get(u, 10**9):\n"
        "        continue\n"
        "    for v, w in g[u]:\n"
        "        if du + w < dist.get(v, 10**9):\n"
        "            dist[v] = du + w\n"
        "            heapq.heappush(pq, (du + w, v))\n"
        f"print(dist[{dst!r}])"
    )
    return MultiLoraExample(eid, "code", split, prompt, code, str(ans), tol=1e-4)


def _make_csv_mean(eid: str, split: str, rows: list[tuple[str, str, int, int]], region: str, max_lat: int) -> MultiLoraExample:
    vals = [lat for _s, r, lat, st in rows if r == region and st == 200 and lat <= max_lat]
    ans = round(sum(vals) / len(vals), 2)
    csv_txt = "service,region,latency_ms,status\n" + "\n".join(f"{s},{r},{l},{st}" for s, r, l, st in rows)
    prompt = (
        f"Analyze this CSV and compute the exact mean latency_ms (rounded to 2 decimals) "
        f"where region == '{region}' AND status == 200 AND latency_ms <= {max_lat}:\n{csv_txt}"
    )
    code = (
        "import csv, io, statistics\n"
        f"raw = {csv_txt!r}\n"
        f"vals = [float(r['latency_ms']) for r in csv.DictReader(io.StringIO(raw)) if r['region'] == {region!r} and int(r['status']) == 200 and float(r['latency_ms']) <= {max_lat}]\n"
        "print(f'{statistics.mean(vals):.2f}')"
    )
    return MultiLoraExample(eid, "data", split, prompt, code, f"{ans:.2f}", tol=1e-2)


def _make_json_rev(eid: str, split: str, orders: list[dict], category: str) -> MultiLoraExample:
    total = sum(
        o["qty"] * o["price"] * (1.0 - o["discount"]) * (1.0 + o["tax"])
        for o in orders
        if o["category"] == category and not o["refunded"]
    )
    jstr = json.dumps(orders, separators=(",", ":"))
    prompt = (
        f"Given this JSON list of orders, compute the exact total net revenue rounded to 2 decimal places "
        f"for orders with category=='{category}' and refunded==false, where net = qty * price * (1 - discount) * (1 + tax):\n{jstr}"
    )
    code = (
        "import json\n"
        f"orders = json.loads({jstr!r})\n"
        f"tot = sum(o['qty']*o['price']*(1-o['discount'])*(1+o['tax']) for o in orders if o['category']=={category!r} and not o['refunded'])\n"
        "print(f'{tot:.2f}')"
    )
    return MultiLoraExample(eid, "data", split, prompt, code, f"{total:.2f}", tol=1e-2)


def _make_pearson(eid: str, split: str, x: list[float], y: list[float]) -> MultiLoraExample:
    mx, my = sum(x) / len(x), sum(y) / len(y)
    r = sum((a - mx) * (b - my) for a, b in zip(x, y)) / math.sqrt(
        sum((a - mx) ** 2 for a in x) * sum((b - my) ** 2 for b in y)
    )
    prompt = f"Compute the exact Pearson correlation coefficient r (rounded to 4 decimal places) between:\nx = {x}\ny = {y}"
    code = (
        "import math\n"
        f"x = {x!r}\n"
        f"y = {y!r}\n"
        "mx, my = sum(x)/len(x), sum(y)/len(y)\n"
        "r = sum((a-mx)*(b-my) for a,b in zip(x,y)) / math.sqrt(sum((a-mx)**2 for a in x) * sum((b-my)**2 for b in y))\n"
        "print(f'{r:.4f}')"
    )
    return MultiLoraExample(eid, "data", split, prompt, code, f"{r:.4f}", tol=1e-3)


def build_phase5_datasets() -> dict[str, dict[str, list[MultiLoraExample]]]:
    """Build strict train (32 each) and unseen holdout (8 each) splits for `code` and `data` specialists."""
    code_train: list[MultiLoraExample] = [
        _make_balanced_subarray("CT_B0", "train", [1, 2, 3, 4, 6, 8, 5, 7, 9, 10]),
        _make_balanced_subarray("CT_B1", "train", [0, 2, 4, 1, 3, 5, 6, 8, 7, 10, 12, 11]),
        _make_balanced_subarray("CT_B2", "train", [-2, -3, 4, 5, 6, 8, -1, 0, 2, 3, 7, 9, 11, 12]),
        _make_balanced_subarray("CT_B3", "train", [3, 5, 7, 2, 4, 9, 11, 8, 6, 10, 1, 3, 2, 4, 6]),
        _make_balanced_subarray("CT_B4", "train", [2, 2, 2, 1, 1, 2, 1, 1, 2, 2, 1, 2, 1, 1]),
        _make_balanced_subarray("CT_B5", "train", [5, 2, 4, 6, 1, 3, 8, 10, 7, 9, 11, 2, 4]),
        _make_balanced_subarray("CT_B6", "train", [1, 1, 2, 3, 4, 4, 5, 6, 7, 8, 8, 9]),
        _make_balanced_subarray("CT_B7", "train", [4, -1, 0, -5, 8, 3, 2, 7, 6, 9, 10, 12, 11, 14]),
        _make_coin_dp("CT_C0", "train", [([1, 3, 4], 6), ([1, 5, 7], 14)]),
        _make_coin_dp("CT_C1", "train", [([1, 4, 5], 13), ([2, 3, 7], 16)]),
        _make_coin_dp("CT_C2", "train", [([1, 3, 4, 7], 15), ([1, 5, 6, 9], 18)]),
        _make_coin_dp("CT_C3", "train", [([2, 5, 10], 24), ([1, 3, 5, 8], 19)]),
        _make_coin_dp("CT_C4", "train", [([1, 2, 5, 11], 15), ([1, 4, 6], 9), ([3, 4, 5], 11)]),
        _make_coin_dp("CT_C5", "train", [([1, 6, 10], 12), ([2, 3, 8], 17)]),
        _make_coin_dp("CT_C6", "train", [([1, 3, 7, 9], 14), ([1, 4, 7], 15)]),
        _make_coin_dp("CT_C7", "train", [([2, 5, 7], 19), ([1, 3, 4], 10), ([1, 5, 8], 14)]),
        _make_intervals("CT_I0", "train", [[1, 3], [2, 6], [8, 10], [15, 18]]),
        _make_intervals("CT_I1", "train", [[5, 9], [1, 4], [4, 7], [12, 16], [14, 20]]),
        _make_intervals("CT_I2", "train", [[20, 30], [1, 10], [5, 15], [15, 22], [35, 40]]),
        _make_intervals("CT_I3", "train", [[2, 5], [1, 8], [10, 12], [11, 14], [14, 15]]),
        _make_intervals("CT_I4", "train", [[0, 4], [6, 9], [3, 7], [10, 13], [12, 18], [20, 22]]),
        _make_intervals("CT_I5", "train", [[7, 12], [1, 3], [2, 8], [15, 25], [18, 20]]),
        _make_intervals("CT_I6", "train", [[10, 20], [1, 5], [4, 11], [25, 30], [28, 34]]),
        _make_intervals("CT_I7", "train", [[3, 6], [6, 9], [9, 12], [15, 18], [1, 4]]),
        _make_dijkstra("CT_D0", "train", [("A","B",2),("A","C",5),("B","C",1),("B","D",7),("C","D",2),("D","E",3)], "A", "E"),
        _make_dijkstra("CT_D1", "train", [("A","B",4),("A","C",1),("C","B",2),("B","D",5),("C","D",10),("D","F",3)], "A", "F"),
        _make_dijkstra("CT_D2", "train", [("S","A",3),("S","B",8),("A","B",2),("A","C",9),("B","C",4),("C","T",1),("B","T",7)], "S", "T"),
        _make_dijkstra("CT_D3", "train", [("A","B",1),("A","C",6),("B","D",4),("C","D",1),("B","C",2),("D","E",5),("C","E",8)], "A", "E"),
        _make_dijkstra("CT_D4", "train", [("N1","N2",5),("N1","N3",2),("N3","N2",1),("N2","N4",3),("N3","N4",9),("N4","N5",4)], "N1", "N5"),
        _make_dijkstra("CT_D5", "train", [("A","B",7),("A","C",3),("C","D",2),("D","B",1),("B","E",4),("D","E",9),("E","F",2)], "A", "F"),
        _make_dijkstra("CT_D6", "train", [("A","B",2),("A","D",9),("B","C",3),("C","D",1),("C","E",8),("D","E",2),("E","G",4)], "A", "G"),
        _make_dijkstra("CT_D7", "train", [("X","Y",3),("X","Z",10),("Y","W",4),("W","Z",2),("Y","Z",9),("Z","T",3),("W","T",8)], "X", "T"),
    ]

    code_holdout: list[MultiLoraExample] = [
        _make_balanced_subarray("CH_C1_exact", "holdout", [2, 4, -3, 0, 7, 9, 8, 2, -1, 5, 6, 4, 1, 3, 8, 10, 12, 11, 13, 14]),
        _make_balanced_subarray("CH_B1", "holdout", [1, 3, 5, 2, 4, 6, 8, 7, 9, 10, 12, 14, 11, 13, 15, 2]),
        _make_coin_dp("CH_C2_exact", "holdout", [([1, 5, 6, 9], 11), ([1, 3, 4, 7], 19), ([2, 5, 10], 27)]),
        _make_coin_dp("CH_C3", "holdout", [([1, 4, 6, 9], 12), ([2, 3, 5], 17), ([1, 3, 4], 14)]),
        _make_intervals("CH_C3_exact", "holdout", [[10, 15], [1, 4], [3, 8], [20, 25], [14, 21], [30, 35], [2, 3], [25, 28]]),
        _make_intervals("CH_I1", "holdout", [[12, 18], [2, 5], [4, 10], [9, 13], [25, 30], [29, 36], [40, 42]]),
        _make_dijkstra("CH_S3_exact", "holdout", [("A","B",4),("A","C",2),("B","C",5),("B","D",10),("C","E",3),("E","D",4),("D","F",11),("E","F",8),("F","G",2),("D","G",9),("C","B",1),("B","E",6),("E","G",15)], "A", "G"),
        _make_dijkstra("CH_D1", "holdout", [("A","B",6),("A","C",2),("C","B",2),("B","D",3),("C","E",7),("D","E",1),("E","G",4),("D","G",9)], "A", "G"),
    ]

    data_train: list[MultiLoraExample] = [
        _make_csv_mean("DT_C0", "train", [("a","eu",100,200),("b","us",200,200),("c","eu",300,200),("d","eu",600,200),("e","eu",150,500)], "eu", 500),
        _make_csv_mean("DT_C1", "train", [("a","us",80,200),("b","us",120,200),("c","eu",90,200),("d","us",450,200),("e","us",320,200)], "us", 400),
        _make_csv_mean("DT_C2", "train", [("a","ap",210,200),("b","ap",340,200),("c","ap",510,200),("d","ap",190,200),("e","ap",280,503)], "ap", 500),
        _make_csv_mean("DT_C3", "train", [("a","eu",140,200),("b","eu",260,200),("c","eu",380,200),("d","eu",410,200),("e","us",110,200)], "eu", 400),
        _make_csv_mean("DT_C4", "train", [("a","us",95,200),("b","us",155,200),("c","us",205,200),("d","us",295,200),("e","us",500,500)], "us", 300),
        _make_csv_mean("DT_C5", "train", [("a","eu",55,200),("b","eu",115,200),("c","eu",225,200),("d","eu",305,200),("e","eu",450,200)], "eu", 350),
        _make_csv_mean("DT_C6", "train", [("a","ap",180,200),("b","ap",240,200),("c","ap",360,200),("d","eu",120,200),("e","ap",490,200)], "ap", 450),
        _make_csv_mean("DT_C7", "train", [("a","eu",130,200),("b","eu",170,200),("c","eu",290,200),("d","eu",505,200),("e","eu",410,200)], "eu", 500),
        _make_csv_mean("DT_C8", "train", [("a","us",60,200),("b","us",140,200),("c","us",240,500),("d","us",360,200),("e","us",440,200)], "us", 450),
        _make_csv_mean("DT_C9", "train", [("a","eu",110,200),("b","eu",220,200),("c","eu",330,200),("d","eu",440,200),("e","eu",550,200)], "eu", 450),
        _make_json_rev("DT_J0", "train", [{"category":"hardware","qty":2,"price":100.0,"discount":0.1,"tax":0.15,"refunded":False},{"category":"software","qty":3,"price":50.0,"discount":0.0,"tax":0.15,"refunded":False},{"category":"hardware","qty":1,"price":400.0,"discount":0.2,"tax":0.15,"refunded":True}], "hardware"),
        _make_json_rev("DT_J1", "train", [{"category":"software","qty":4,"price":75.0,"discount":0.05,"tax":0.10,"refunded":False},{"category":"software","qty":2,"price":120.0,"discount":0.10,"tax":0.10,"refunded":False},{"category":"hardware","qty":1,"price":500.0,"discount":0.0,"tax":0.10,"refunded":False}], "software"),
        _make_json_rev("DT_J2", "train", [{"category":"hardware","qty":5,"price":60.0,"discount":0.15,"tax":0.20,"refunded":False},{"category":"hardware","qty":2,"price":250.0,"discount":0.10,"tax":0.20,"refunded":False}], "hardware"),
        _make_json_rev("DT_J3", "train", [{"category":"cloud","qty":10,"price":25.0,"discount":0.20,"tax":0.16,"refunded":False},{"category":"cloud","qty":3,"price":80.0,"discount":0.0,"tax":0.16,"refunded":True},{"category":"cloud","qty":2,"price":150.0,"discount":0.05,"tax":0.16,"refunded":False}], "cloud"),
        _make_json_rev("DT_J4", "train", [{"category":"hardware","qty":1,"price":850.0,"discount":0.12,"tax":0.18,"refunded":False},{"category":"hardware","qty":3,"price":95.0,"discount":0.05,"tax":0.18,"refunded":False}], "hardware"),
        _make_json_rev("DT_J5", "train", [{"category":"software","qty":6,"price":40.0,"discount":0.10,"tax":0.12,"refunded":False},{"category":"software","qty":1,"price":300.0,"discount":0.25,"tax":0.12,"refunded":False}], "software"),
        _make_json_rev("DT_J6", "train", [{"category":"hardware","qty":2,"price":310.5,"discount":0.08,"tax":0.16,"refunded":False},{"category":"hardware","qty":4,"price":45.0,"discount":0.0,"tax":0.16,"refunded":False},{"category":"hardware","qty":1,"price":700.0,"discount":0.1,"tax":0.16,"refunded":True}], "hardware"),
        _make_json_rev("DT_J7", "train", [{"category":"cloud","qty":5,"price":90.0,"discount":0.15,"tax":0.10,"refunded":False},{"category":"cloud","qty":4,"price":65.0,"discount":0.05,"tax":0.10,"refunded":False}], "cloud"),
        _make_json_rev("DT_J8", "train", [{"category":"hardware","qty":3,"price":199.0,"discount":0.10,"tax":0.16,"refunded":False},{"category":"software","qty":2,"price":99.0,"discount":0.0,"tax":0.16,"refunded":False},{"category":"hardware","qty":1,"price":540.0,"discount":0.20,"tax":0.16,"refunded":False}], "hardware"),
        _make_json_rev("DT_J9", "train", [{"category":"software","qty":8,"price":35.0,"discount":0.05,"tax":0.15,"refunded":False},{"category":"software","qty":2,"price":180.0,"discount":0.15,"tax":0.15,"refunded":False}], "software"),
        _make_pearson("DT_P0", "train", [1, 2, 3, 4, 5, 6], [2, 4, 5, 4, 5, 7]),
        _make_pearson("DT_P1", "train", [10, 20, 30, 40, 50, 60], [12, 25, 28, 41, 52, 59]),
        _make_pearson("DT_P2", "train", [2, 5, 8, 11, 14, 17, 20], [20, 18, 15, 11, 9, 6, 3]),
        _make_pearson("DT_P3", "train", [5, 9, 13, 17, 21, 25, 29, 33], [7, 11, 18, 22, 25, 31, 34, 40]),
        _make_pearson("DT_P4", "train", [1, 3, 5, 7, 9, 11, 13], [2, 5, 11, 14, 17, 23, 25]),
        _make_pearson("DT_P5", "train", [12, 16, 20, 24, 28, 32, 36], [10, 15, 19, 26, 27, 35, 38]),
        _make_pearson("DT_P6", "train", [4, 8, 12, 16, 20, 24, 28, 32], [30, 27, 24, 19, 17, 12, 10, 5]),
        _make_pearson("DT_P7", "train", [3, 6, 9, 12, 15, 18, 21, 24], [4, 9, 11, 16, 21, 22, 28, 30]),
        _make_pearson("DT_P8", "train", [15, 18, 21, 24, 27, 30, 33], [14, 20, 22, 23, 29, 31, 36]),
        _make_pearson("DT_P9", "train", [2, 4, 6, 8, 10, 12, 14, 16], [5, 7, 12, 14, 19, 22, 25, 31]),
        _make_pearson("DT_P10", "train", [7, 14, 21, 28, 35, 42], [9, 15, 24, 30, 39, 44]),
        _make_pearson("DT_P11", "train", [10, 12, 15, 19, 23, 28, 34], [11, 16, 17, 22, 25, 33, 39]),
    ]

    data_holdout: list[MultiLoraExample] = [
        _make_csv_mean("DH_D1_exact", "holdout", [("auth","eu",120,200),("api","us",95,200),("search","eu",640,200),("api","eu",215,200),("auth","eu",180,500),("billing","eu",310,200),("search","eu",495,200),("api","eu",145,200),("billing","us",220,200),("auth","eu",500,200),("search","eu",280,503),("api","eu",175,200)], "eu", 500),
        _make_csv_mean("DH_C1", "holdout", [("a","us",110,200),("b","us",290,200),("c","us",520,200),("d","eu",150,200),("e","us",350,200),("f","us",200,500),("g","us",250,200)], "us", 500),
        _make_csv_mean("DH_C2", "holdout", [("a","ap",90,200),("b","ap",180,200),("c","ap",270,200),("d","ap",410,200),("e","ap",310,503),("f","ap",360,200)], "ap", 400),
        _make_json_rev("DH_D2_exact", "holdout", [{"id":1,"category":"hardware","qty":3,"price":120.0,"discount":0.10,"tax":0.16,"refunded":False},{"id":2,"category":"software","qty":5,"price":50.0,"discount":0.0,"tax":0.16,"refunded":False},{"id":3,"category":"hardware","qty":2,"price":450.0,"discount":0.15,"tax":0.16,"refunded":True},{"id":4,"category":"hardware","qty":4,"price":85.5,"discount":0.05,"tax":0.16,"refunded":False},{"id":5,"category":"hardware","qty":1,"price":999.0,"discount":0.20,"tax":0.16,"refunded":False}], "hardware"),
        _make_json_rev("DH_J1", "holdout", [{"category":"software","qty":3,"price":140.0,"discount":0.10,"tax":0.16,"refunded":False},{"category":"software","qty":2,"price":220.0,"discount":0.15,"tax":0.16,"refunded":True},{"category":"software","qty":5,"price":65.0,"discount":0.05,"tax":0.16,"refunded":False}], "software"),
        _make_json_rev("DH_J2", "holdout", [{"category":"cloud","qty":4,"price":125.0,"discount":0.12,"tax":0.10,"refunded":False},{"category":"cloud","qty":6,"price":45.0,"discount":0.0,"tax":0.10,"refunded":False},{"category":"hardware","qty":1,"price":800.0,"discount":0.1,"tax":0.10,"refunded":False}], "cloud"),
        _make_pearson("DH_D3_exact", "holdout", [10, 14, 18, 22, 27, 31, 35, 40, 44, 50], [15, 21, 19, 29, 34, 33, 42, 49, 48, 61]),
        _make_pearson("DH_P1", "holdout", [5, 10, 15, 20, 25, 30, 35, 40], [42, 38, 35, 29, 26, 20, 17, 11]),
    ]

    return {
        "code": {"train": code_train, "holdout": code_holdout},
        "data": {"train": data_train, "holdout": data_holdout},
    }


def harvest_phase5_datasets(out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    ds = build_phase5_datasets()
    ex = ExecutionEngine(timeout_s=5.0)
    summary = {}
    for dom, splits in ds.items():
        for sp_name, items in splits.items():
            for it in items:
                res = ex.run_python(it.verified_code)
                if not (res.ok and answer_matches(res.stdout, it.expected, it.tol)):
                    raise RuntimeError(f"Oracle mismatch on {it.eid}: got {res.stdout!r}, expected {it.expected!r}")
        p = out_dir / f"star_{dom}_train.jsonl"
        with open(p, "w", encoding="utf-8") as f:
            for it in splits["train"]:
                f.write(json.dumps(asdict(it)) + "\n")
        summary[dom] = {"train": len(splits["train"]), "holdout": len(splits["holdout"]), "jsonl": str(p)}
    return summary


def train_vram_safe_qlora(
    domain: str,
    dataset_jsonl: Path,
    peft_out_dir: Path,
    gguf_out_path: Path,
    epochs: int = 3,
    grad_accum: int = 4,
    lr: float = 2.5e-4,
    rank: int = 8,
    alpha: int = 16,
    max_len: int = 384,
) -> dict:
    """Memory-optimized 4-bit QLoRA trainer keeping lm_head in bf16 so peak VRAM stays <= 7 GB on RTX 4060."""
    import bitsandbytes as bnb
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    from experiments.phase4_eval_gate import export_peft_qwen2_to_gguf
    from experiments.phase4_qlora_train import MODEL_ID, _extract_ids

    assert torch.cuda.is_available()
    torch.manual_seed(42 + (0 if domain == "code" else 7))
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    sys_prompts = {
        "systems": (
            "You are ANM-v2, a precise local technical intelligence engine. "
            "Active Specialist: SYSTEMS & ROOFLINE ENGINEERING. "
            "Write concise, exact Python 3 stdlib code verifying all units (bits/8->bytes, GB, 1/s, KV cache in VRAM) "
            "inside a single ```python``` block printing ONLY the final answer on the last line."
        ),
        "code": (
            "You are ANM-v2, a precise local technical intelligence engine. "
            "Active Specialist: CODING & ALGORITHMS. Write clean, exact Python 3 stdlib code "
            "inside a single ```python``` block printing ONLY the final answer on the last line."
        ),
        "data": (
            "You are ANM-v2, a precise local technical intelligence engine. "
            "Active Specialist: DATA & STATISTICS. Parse CSV/JSON or compute exact statistics with Python 3 stdlib "
            "inside a single ```python``` block printing ONLY the final answer on the last line."
        ),
    }
    sys_prompt = sys_prompts[domain]

    rows = [json.loads(ln) for ln in dataset_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    t_load0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_cfg,
        device_map={"": 0},
        low_cpu_mem_usage=True,
        dtype=torch.bfloat16,
        use_kernels=False,
    )
    model.config.use_cache = False
    # Fix Phase 4 WDDM spill: enable gradient checkpointing WITHOUT casting the 152k-vocab lm_head to fp32!
    for p in model.parameters():
        p.requires_grad = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    lora_cfg = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    load_s = time.perf_counter() - t_load0

    samples = []
    for r in rows:
        pref = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": r["prompt"]}]
        full = pref + [{"role": "assistant", "content": f"```python\n{r['verified_code']}\n```"}]
        p_ids = _extract_ids(tokenizer.apply_chat_template(pref, tokenize=True, add_generation_prompt=True))
        f_ids = _extract_ids(tokenizer.apply_chat_template(full, tokenize=True, add_generation_prompt=False))[:max_len]
        inp = torch.tensor([f_ids], dtype=torch.long)
        lbl = inp.clone()
        lbl[:, : min(len(p_ids), len(f_ids))] = -100
        samples.append((inp, lbl))

    optimizer = bnb.optim.PagedAdamW8bit(
        [p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01
    )
    total_steps = math.ceil(len(samples) / grad_accum) * epochs
    step_losses: list[float] = []
    opt_step = 0

    model.train()
    t0 = time.perf_counter()
    for ep in range(epochs):
        perm = torch.randperm(len(samples)).tolist()
        optimizer.zero_grad(set_to_none=True)
        aloss, acnt = 0.0, 0
        for i, si in enumerate(perm):
            inp, lbl = samples[si]
            inp, lbl = inp.to("cuda", non_blocking=True), lbl.to("cuda", non_blocking=True)
            # Project lm_head ONLY on unmasked response tokens (labels != -100) to avoid 152k-vocab WDDM spill!
            base_out = model.base_model.model.model(input_ids=inp, use_cache=False)
            hidden = base_out.last_hidden_state[:, :-1, :]
            shift_lbl = lbl[:, 1:]
            valid_mask = shift_lbl != -100
            valid_hidden = hidden[valid_mask]
            valid_targets = shift_lbl[valid_mask]
            logits = model.base_model.model.lm_head(valid_hidden)
            loss_val = torch.nn.functional.cross_entropy(logits.float(), valid_targets)
            (loss_val / grad_accum).backward()
            aloss += float(loss_val.detach().cpu())
            acnt += 1
            if acnt == grad_accum or i == len(perm) - 1:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt_step += 1
                cur_lr = max(lr * 0.5 * (1.0 + math.cos(math.pi * opt_step / max(total_steps, 1))), lr * 0.1)
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                avg_l = aloss / acnt
                step_losses.append(round(avg_l, 4))
                print(f"[{domain} ep {ep+1}/{epochs} step {opt_step}/{total_steps}] loss={avg_l:.4f}", flush=True)
                aloss, acnt = 0.0, 0

    train_s = time.perf_counter() - t0
    peak_alloc = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
    peak_res = round(torch.cuda.max_memory_reserved() / (1024 * 1024), 1)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    peft_out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(peft_out_dir))
    export_peft_qwen2_to_gguf(peft_out_dir, gguf_out_path)

    del model, optimizer
    torch.cuda.empty_cache()

    return {
        "domain": domain,
        "rank": rank,
        "alpha": alpha,
        "trainable_params": trainable,
        "train_examples": len(rows),
        "model_load_s": round(load_s, 2),
        "train_time_s": round(train_s, 2),
        "peak_vram_allocated_mib": peak_alloc,
        "peak_vram_reserved_mib": peak_res,
        "initial_loss": step_losses[0],
        "final_loss": step_losses[-1],
        "gguf_path": str(gguf_out_path),
        "gguf_size_mib": round(gguf_out_path.stat().st_size / (1024 * 1024), 2),
    }


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    out_dir = root / "results" / "phase5"
    meta = harvest_phase5_datasets(out_dir)
    print("DATASET_META:", json.dumps(meta, indent=2), flush=True)

    train_reports = {}
    for dom in ("code", "data"):
        rep = train_vram_safe_qlora(
            domain=dom,
            dataset_jsonl=Path(meta[dom]["jsonl"]),
            peft_out_dir=out_dir / f"peft_{dom}_r8",
            gguf_out_path=root / "models" / "loras" / f"anm_{dom}_star_r8.gguf",
        )
        train_reports[dom] = rep
        print(f"TRAIN_DONE[{dom}]:", json.dumps(rep, indent=2), flush=True)

    (out_dir / "phase5_train_metrics.json").write_text(json.dumps(train_reports, indent=2), encoding="utf-8")
