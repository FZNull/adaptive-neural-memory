"""Automated test suite verifying quantization accuracy, 3-tier memory invariants,
CUDA DMA byte-exactness, hybrid routing, deterministic execution, and SQLite memory.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from anm.engine import ExecutionEngine, HybridRouter, PersistentMemory
from anm.memory_manager import TieredMemoryManager
from anm.quant import LoRAAdapter, QuantizedMatrix, quantize_int4, quantize_int8, write_aligned_shard
from anm.roofline import MODELS, QUANTS, TARGET_16GB_SINGLE, UPGRADED_64GB_DUAL, evaluate_config


class TestQuantization(unittest.TestCase):
    def test_int4_roundtrip_and_accuracy(self) -> None:
        rng = np.random.default_rng(0)
        w = rng.standard_normal((128, 256)).astype(np.float32) * 0.1
        x = rng.standard_normal(256).astype(np.float32)
        qm = quantize_int4(w, group_size=32)

        raw = qm.to_aligned_bytes()
        self.assertEqual(len(raw) % 4096, 0)
        qm2 = QuantizedMatrix.from_bytes(raw, verify_crc=True)

        y_ref = w @ x
        y_q = qm2.matvec(x)
        rel_err = float(np.linalg.norm(y_ref - y_q) / np.linalg.norm(y_ref))
        self.assertLess(rel_err, 0.12)
        self.assertAlmostEqual(qm2.effective_bpw, 4.5, places=1)

    def test_int8_higher_accuracy_than_int4(self) -> None:
        rng = np.random.default_rng(1)
        w = rng.standard_normal((64, 128)).astype(np.float32)
        x = rng.standard_normal(128).astype(np.float32)
        e4 = float(np.linalg.norm(w @ x - quantize_int4(w).matvec(x)))
        e8 = float(np.linalg.norm(w @ x - quantize_int8(w).matvec(x)))
        self.assertLess(e8, e4 * 0.15)

    def test_lora_serialization_exact(self) -> None:
        rng = np.random.default_rng(2)
        A = rng.standard_normal((16, 128)).astype(np.float16)
        B = rng.standard_normal((256, 16)).astype(np.float16)
        ad = LoRAAdapter("code", 16, 32.0, A, B)
        raw = ad.to_aligned_bytes()
        ad2 = LoRAAdapter.from_bytes("code", raw, verify_crc=True)
        x = np.ones(128, dtype=np.float32)
        np.testing.assert_allclose(ad.apply(x), ad2.apply(x), rtol=1e-5, atol=1e-5)


class TestTieredMemoryAndCUDA(unittest.TestCase):
    def test_budget_eviction_and_cuda_dma_integrity(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            p1, p2, p3 = d / "s1.bin", d / "s2.bin", d / "s3.bin"
            b1 = bytes(range(256)) * 4096  # 1 MiB
            b2 = bytes(reversed(range(256))) * 4096
            b3 = (b"\xAB\xCD" * 512) * 1024
            write_aligned_shard(p1, b1)
            write_aligned_shard(p2, b2)
            write_aligned_shard(p3, b3)

            # VRAM fits 2 shards (2 MiB), RAM fits 2 shards (2 MiB) -> 3rd shard MUST evict!
            mem = TieredMemoryManager(
                vram_budget_bytes=2 * 1024 * 1024,
                ram_budget_bytes=2 * 1024 * 1024,
                policy="LRU",
                use_cuda=True,
                unbuffered_nvme=True,
            )
            try:
                mem.register("s1", p1, kind="core", pinned=True)
                mem.register("s2", p2, kind="lora", pinned=False)
                mem.register("s3", p3, kind="lora", pinned=False)

                mem.ensure_resident("s1", target="VRAM")
                mem.ensure_resident("s2", target="VRAM")
                # Byte-exact roundtrip verification through real RTX 4060 VRAM!
                rb = mem.readback_vram_bytes("s2")
                self.assertEqual(rb, b2)

                # Loading s3 MUST evict s2 (unpinned) and keep s1 (pinned), respecting hard budget
                mem.ensure_resident("s3", target="VRAM")
                self.assertEqual(mem.shards["s1"].tier, "VRAM")
                self.assertEqual(mem.shards["s3"].tier, "VRAM")
                self.assertNotEqual(mem.shards["s2"].tier, "VRAM")
                self.assertLessEqual(mem.vram_used, 2 * 1024 * 1024)
                self.assertLessEqual(mem.ram_used, 2 * 1024 * 1024)
                self.assertGreaterEqual(mem.telemetry.evictions_vram, 1)
            finally:
                mem.close()

    def test_async_prefetch_hits_cache(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "pre.bin"
            write_aligned_shard(p, b"\x42" * (1024 * 1024))
            mem = TieredMemoryManager(
                vram_budget_bytes=4 * 1024 * 1024,
                ram_budget_bytes=4 * 1024 * 1024,
                use_cuda=True,
                unbuffered_nvme=True,
            )
            try:
                mem.register("pre", p, kind="lora")
                mem.prefetch_async("pre", target="VRAM")
                entry, _ = mem.ensure_resident("pre", target="VRAM")
                self.assertEqual(entry.tier, "VRAM")
                self.assertEqual(mem.telemetry.prefetch_hits, 1)
                self.assertEqual(mem.telemetry.prefetch_wasted, 0)
            finally:
                mem.close()


class TestRouterExecutionAndMemory(unittest.TestCase):
    def test_hybrid_router_single_and_dag(self) -> None:
        r = HybridRouter()
        p_code = r.route("Write a python script to compute the 30th Fibonacci number")
        self.assertEqual(p_code.primary_domain, "code")
        self.assertEqual(p_code.method, "rule")
        self.assertEqual(len(p_code.steps), 1)

        p_dag = r.route("Calcula la varianza en csv y luego escribe un python script y verificar")
        self.assertEqual(p_dag.effort, "DEEP")
        self.assertEqual(p_dag.method, "planner")
        self.assertGreaterEqual(len(p_dag.steps), 2)

    def test_execution_oracle_and_sqlite_memory(self) -> None:
        ex = ExecutionEngine(timeout_s=3.0)
        res = ex.run_python("print(2 ** 16)")
        self.assertTrue(res.ok)
        self.assertEqual(res.stdout, "65536")

        with tempfile.TemporaryDirectory() as td:
            db = PersistentMemory(Path(td) / "mem.db")
            try:
                db.save_skill("math", "power of two", "print(2**16)", verified=True)
                hits = db.search_skills("power two")
                self.assertEqual(len(hits), 1)
                # Unverified traces must NEVER enter STaR training queue
                db.record_star_candidate("math", "q1", "bad", oracle_passed=False)
                db.record_star_candidate("math", "q2", "good", oracle_passed=True)
                self.assertEqual(db.star_ready_counts().get("math"), 1)
            finally:
                db.close()


class TestRooflinePhysics(unittest.TestCase):
    def test_roofline_physical_monotonicity(self) -> None:
        # 7B INT4 fits 100% in RTX 4060 VRAM; 70B INT4 overflows 16GB RAM to SSD (<0.1 tok/s)
        m7 = [m for m in MODELS if m.name == "7B-Dense"][0]
        m70 = [m for m in MODELS if m.name == "70B-Dense"][0]
        m30moe = [m for m in MODELS if m.name == "30B-A3B-MoE"][0]
        m100moe = [m for m in MODELS if m.name == "100B-A6B-MoE"][0]
        q4 = [q for q in QUANTS if "INT4" in q.name][0]

        r7 = evaluate_config(m7, q4, TARGET_16GB_SINGLE)
        r70_16 = evaluate_config(m70, q4, TARGET_16GB_SINGLE)
        r30_16 = evaluate_config(m30moe, q4, TARGET_16GB_SINGLE)
        r30_64 = evaluate_config(m30moe, q4, UPGRADED_64GB_DUAL)
        r100m_16 = evaluate_config(m100moe, q4, TARGET_16GB_SINGLE)
        r100m_64 = evaluate_config(m100moe, q4, UPGRADED_64GB_DUAL)

        self.assertEqual(r7.ram_weights_gb, 0.0)
        self.assertGreater(r7.decode_tps_split_inplace, 35.0)
        self.assertGreater(r70_16.ssd_weights_gb, 20.0)
        self.assertLess(r70_16.decode_tps_split_inplace, 0.15)
        # Dual-channel 64GB eliminates SSD spillover and doubles RAM BW on MoEs
        self.assertEqual(r30_64.ssd_weights_gb, 0.0)
        self.assertGreater(r30_64.decode_tps_split_inplace, r30_16.decode_tps_split_inplace * 2.2)
        self.assertGreater(r100m_64.decode_tps_split_inplace, r100m_16.decode_tps_split_inplace * 8.0)


class TestPhase2Helpers(unittest.TestCase):
    def test_code_and_answer_extractors_and_gguf_lora(self) -> None:
        from anm.llm_backend import write_gguf_lora_adapter
        from experiments.phase2_agent import extract_final_answer, extract_python_code
        from experiments.phase2_benchmark import answer_matches

        txt = "Thinking...\n```python\nprint(42)\n```\nDone."
        self.assertEqual(extract_python_code(txt), "print(42)")
        self.assertEqual(extract_final_answer("Step 1\nFINAL_ANSWER: 1,679.80."), "1,679.80")
        self.assertTrue(answer_matches("1,679.80", "1679.8", tol=1e-2))
        self.assertFalse(answer_matches("1670.0", "1679.8", tol=1e-2))

        with tempfile.TemporaryDirectory() as td:
            p = write_gguf_lora_adapter(Path(td) / "tiny.gguf", n_layers=2, rank=4, hidden_dim=64, kv_dim=32)
            self.assertTrue(p.exists())
            self.assertEqual(p.read_bytes()[:4], b"GGUF")

    def test_dual_verification_agreement_gate(self) -> None:
        from anm.cema_runtime import needs_selective_audit, parse_structured_code
        from experiments.phase3_benchmark import DualVerificationAgent

        self.assertTrue(DualVerificationAgent._values_agree("18.94", "18.95"))
        self.assertTrue(DualVerificationAgent._values_agree("1,679.80", "1679.8"))
        self.assertFalse(DualVerificationAgent._values_agree("18.94", "7824998.4"))
        self.assertFalse(DualVerificationAgent._values_agree("", "18.94"))

        # Selective audit triggers on systems/dimensional prompts without LoRA or on repairs,
        # NOT on promoted domain LoRA pass-1 clean runs.
        self.assertTrue(needs_selective_audit("systems", "Compute roofline GB/s", 1, has_domain_lora=False))
        self.assertFalse(needs_selective_audit("systems", "Compute roofline GB/s", 1, has_domain_lora=True))
        self.assertTrue(needs_selective_audit("systems", "Compute roofline GB/s", 2, has_domain_lora=True))
        self.assertTrue(needs_selective_audit("data", "Compute tax and discount revenue", 1, has_domain_lora=False))
        self.assertTrue(needs_selective_audit("code", "Sort array", 2, has_domain_lora=True))
        self.assertFalse(needs_selective_audit("code", "Find longest subarray", 1, has_domain_lora=False))

        chk, code = parse_structured_code('{"unit_or_edge_check":"ok","python_code":"print(18.94)"}')
        self.assertEqual(chk, "ok")
        self.assertEqual(code, "print(18.94)")

    def test_physical_invariants_catch_kv_omission_and_bounds(self) -> None:
        from anm.cema_runtime import check_output_invariants

        s1_prompt = "A 32B MoE has 3.5B active at 4.5 bpw plus a 0.45 GB KV cache in VRAM. Compute decode throughput in tokens/sec."
        self.assertIsNotNone(check_output_invariants(s1_prompt, "print(19.74)", "19.74"))
        self.assertIsNone(check_output_invariants(s1_prompt, "kv=0.45\nprint(18.94)", "18.94"))
        self.assertIsNotNone(check_output_invariants(s1_prompt, "kv=0.45\nprint(7824998.4)", "7824998.4"))
        self.assertIsNotNone(check_output_invariants("Compute Pearson correlation coefficient r", "print(1.5)", "1.5"))
        self.assertIsNone(check_output_invariants("Compute Pearson correlation coefficient r", "print(0.98)", "0.98"))

    def test_phase6_composite_detector_and_graph_memory(self) -> None:
        from anm.cema_runtime import detect_composite_domains
        from anm.graph_memory import GraphMemory

        self.assertEqual(detect_composite_domains("Parse this CSV of models and compute decode tok/s with KV cache in VRAM"), ["data", "systems"])
        self.assertEqual(detect_composite_domains("Compute Pearson correlation coefficient r"), [])

        with tempfile.TemporaryDirectory() as td:
            gm = GraphMemory(Path(td) / "g.sqlite")
            try:
                gm.record_experience("S1", "systems", "Compute decode throughput with 0.45 GB KV cache in VRAM", "print(18.94)", "18.94", adapter_used="systems")
                gm.record_experience("C1", "code", "Longest balanced even odd subarray", "print(18)", "18", adapter_used="code")
                hits = gm.multi_hop_retrieve("KV cache VRAM roofline adapter", top_k=2)
                self.assertTrue(any("S1" in h["id"] or "systems" in h["id"] for h in hits))
            finally:
                gm.close()

    def test_phase7_composite_dataset_oracle_integrity(self) -> None:
        from experiments.phase2_benchmark import answer_matches
        from experiments.phase7_systems_v2 import build_composite_systems_train

        items = build_composite_systems_train()
        self.assertEqual(len(items), 20)
        ex = ExecutionEngine(timeout_s=4.0)
        try:
            for it in items[:4]:
                r = ex.run_python(it.verified_code)
                self.assertTrue(r.ok and answer_matches(r.stdout, it.expected, it.tol), f"Failed {it.eid}")
        finally:
            ex.close()

    def test_phase8_persistent_worker_speed_timeout_and_logprob_gate(self) -> None:
        from anm.cema_runtime import is_high_uncertainty
        from experiments.phase8_orpo_star import _synthesize_realistic_bug
        from experiments.phase7_systems_v2 import build_composite_systems_train

        ex = ExecutionEngine(timeout_s=0.6, persistent=True)
        try:
            # Warmup persistent worker, then verify sub-15ms execution & timeout recovery
            self.assertTrue(ex.run_python("print(1+1)").ok)
            fast = ex.run_python("print(sum(range(100)))")
            self.assertTrue(fast.ok)
            self.assertEqual(fast.stdout, "4950")
            self.assertLess(fast.elapsed_ms, 25.0)

            # Timeout must kill hung worker and auto-respawn cleanly on next call
            hung = ex.run_python("while True: pass")
            self.assertFalse(hung.ok)
            recovered = ex.run_python("print('alive')")
            self.assertTrue(recovered.ok)
            self.assertEqual(recovered.stdout, "alive")
        finally:
            ex.close()

        self.assertTrue(is_high_uncertainty(-3.1, -0.05))
        self.assertTrue(is_high_uncertainty(-0.5, -0.08))
        self.assertFalse(is_high_uncertainty(-0.4, -0.04))

        comp = build_composite_systems_train()
        self.assertNotEqual(_synthesize_realistic_bug(comp[0]), comp[0].verified_code)
        self.assertNotEqual(_synthesize_realistic_bug(comp[-1]), comp[-1].verified_code)

    def test_phase9_universal_core_router_arithmetic_and_sandbox(self) -> None:
        from anm.core.agent import confidence_label
        from anm.core.memory import ConversationMemory
        from anm.core.registry import discover_models
        from anm.core.router import route_prompt
        from anm.core.sandbox import PersistentSandbox, extract_python_block, has_interactive_io, strip_thinking

        # Pure router: ZERO answer-bypass shortcuts! Even math goes genuinely to the model.
        r_math = route_prompt("cuantos es 123+938 / 4")
        self.assertEqual(r_math.intent, "chat")
        self.assertEqual(r_math.domain, "math")

        r_code = route_prompt("crea un script en python y dame el codigo para generar cadenas aleatorias")
        self.assertEqual(r_code.intent, "code")

        r_deep = route_prompt("diseña una arquitectura de caché distribuida y analiza sus tradeoffs paso a paso")
        self.assertEqual(r_deep.intent, "deep_reason")
        self.assertTrue(r_deep.enable_thinking)

        r_chat = route_prompt("hola")
        self.assertEqual(r_chat.intent, "chat")
        self.assertFalse(r_chat.enable_thinking)

        # <think> stripping & interactive input() guard
        th, _vis = strip_thinking("<think>Let me check 2+2</think>\n```python\nprint(4)\n```")
        self.assertEqual(th, "Let me check 2+2")
        self.assertEqual(extract_python_block("<think>x=1</think>\n```python\nprint(4)\n```"), "print(4)")
        self.assertTrue(has_interactive_io("user = input('Nombre: ')"))
        self.assertFalse(has_interactive_io("print(2 + 2)"))

        # Epistemic confidence labels (domain-calibrated + URL/markup + short casual immunity)
        self.assertEqual(confidence_label(-0.04, -0.9, domain="code"), "Alta")
        self.assertEqual(confidence_label(-0.03, -1.96, domain="math", digit_min_lp=-1.96), "Media")
        self.assertEqual(confidence_label(-0.03, -2.5, domain="math", digit_min_lp=-2.5), "Baja")
        self.assertEqual(confidence_label(-0.22, -3.0, domain="general", digit_min_lp=-3.0, has_markup_code=True), "Alta")
        self.assertEqual(confidence_label(-1.00, -1.33, domain="general", digit_min_lp=-1.33, predicted_tokens=5), "Media")
        self.assertEqual(confidence_label(-0.54, -2.63, domain="general", digit_min_lp=-0.01, predicted_tokens=63), "Media")
        self.assertEqual(confidence_label(-0.68, -3.0, domain="general", predicted_tokens=80), "Baja")

        # Context-mode switcher & Qwen2.5 q8_0 KV regression guard (prevents "666666..." outlier collapse)
        from anm.core.registry import apply_ctx_mode
        profs_all = discover_models(Path(__file__).resolve().parent.parent)
        if "qwen3_30b_moe" in profs_all:
            p8 = apply_ctx_mode(profs_all["qwen3_30b_moe"], "8k")
            p32 = apply_ctx_mode(profs_all["qwen3_30b_moe"], "32k")
            self.assertEqual(p8.ctx_size, 8192)
            self.assertEqual(p32.ctx_size, 32768)
            self.assertGreater(p8.moe_cache_mib or 0, p32.moe_cache_mib or 0)
        if "qwen25_7b_loras" in profs_all:
            self.assertEqual(profs_all["qwen25_7b_loras"].cache_type_k, "q8_0")
            self.assertEqual(profs_all["qwen25_7b_loras"].cache_type_v, "q8_0")
        for mid in ("qwen35_9b", "qwen35_4b", "deepseek_r1_8b"):
            if mid in profs_all and profs_all[mid].draft_model_path is not None:
                self.assertGreaterEqual(profs_all[mid].draft_p_min or 0.0, 0.45)

        # Reflexive `<run_python>` tool tag extraction & CancelHandle synchronous closer
        from anm.core.backend import CancelHandle
        from anm.core.sandbox import extract_reflexive_python

        self.assertEqual(extract_reflexive_python("<run_python>\nprint(3787443 * 342)\n</run_python>"), "print(3787443 * 342)")
        closed_flag = []
        ch = CancelHandle()
        ch.register(lambda: closed_flag.append(True))
        ch.cancel()
        self.assertTrue(ch.is_set() and closed_flag == [True])

        # Sandbox blocks input() instantly, supports REPL trailing expression, and recovers from infinite loops
        sb = PersistentSandbox(timeout_s=1.0, mem_limit_mb=512)
        try:
            self.assertTrue(sb.run("print(1)").ok)
            fast = sb.run("print(2**10)")
            self.assertTrue(fast.ok and fast.stdout == "1024")
            expr_res = sb.run("3787443 * 342")
            self.assertTrue(expr_res.ok and expr_res.stdout == "1295305506")
            inp_res = sb.run("x = input('pass: ')")
            self.assertFalse(inp_res.ok)
            self.assertLess(inp_res.elapsed_ms, 100.0)
            self.assertFalse(sb.run("while True: pass").ok)
            self.assertEqual(sb.run("print('ok')").stdout, "ok")
        finally:
            sb.close()

        # Zero-Loss SQLite FTS5/BM25 + Versioned Facts + KV-Prefix-Invariant Memory
        with tempfile.TemporaryDirectory() as td:
            dbp = Path(td) / "g.sqlite"
            cm = ConversationMemory(dbp, keep_recent_turns=4)
            try:
                for i in range(6):
                    cm.add_turn(f"Pregunta proyecto ANM turno {i} sobre RTX 4060 monocromático", f"Respuesta {i}")
                cm.last_total_tokens = 30000
                dropped = cm.trim_if_needed(ctx_size=32768)
                self.assertGreaterEqual(dropped, 1)
                self.assertEqual(cm.consolidations_done, 1)
                self.assertEqual(cm.history[0]["role"], "user")
                self.assertTrue(cm.upsert_fact("project", "hardware", "RTX 4060 8GB monocromático", source="user"))
                msgs, exact_u = cm.build_messages("SYS_INVARIANT", "Cómo configuramos el proyecto ANM en RTX 4060?")
                # System prompt MUST stay 100% byte-invariant (recall goes into user message!)
                self.assertEqual(msgs[0]["content"], "SYS_INVARIANT")
                self.assertIn("RTX 4060", exact_u)
            finally:
                cm.close()

            # Cross-session recall from SQLite FTS5 + versioned facts
            cm2 = ConversationMemory(dbp, keep_recent_turns=4)
            try:
                recalled = cm2.recall_for_turn("Proyecto ANM RTX 4060 monocromático")
                self.assertTrue(any("RTX 4060" in r for r in recalled))
                msgs2, exact_u2 = cm2.build_messages("SYS_INVARIANT", "Proyecto ANM en RTX 4060?")
                self.assertEqual(msgs2[0]["content"], "SYS_INVARIANT")
                self.assertIn("Memoria verificada relevante", exact_u2)
            finally:
                cm2.close()

    def test_phase14_security_hardening_sandbox_server_and_fts5(self) -> None:
        from anm.core.memory import ConversationMemory, build_fts_query
        from anm.core.registry import discover_models
        from anm.core.sandbox import PersistentSandbox
        from anm.core.server import build_request_validator

        # 1. Adversarial sandbox escapes (every Claude Opus Round-1 vector MUST be blocked!)
        sb = PersistentSandbox(timeout_s=2.0, mem_limit_mb=512)
        try:
            attacks = [
                "import os\nprint(os.listdir('.'))",
                "from os import system\nsystem('echo pwn')",
                "import random\nprint(random._os)",
                "import typing\nprint(typing.sys)",
                "import string\nprint(string.Formatter().get_field('0.__class__', [()], {}))",
                "import collections\nprint(collections._sys)",
                "print('{0.__class__.__mro__}'.format(()))",
                "print('{x}'.format_map({'x': 1}))",
                "def g(): yield 1\nprint(g().gi_frame.f_back)",
                "open('README.md').read()",
                "getattr(int, '__base__')",
                # Claude Opus Round-2 catches C1 & A1:
                "import functools, random\ndef w(): pass\nfunctools.wraps(random.randint, (), ('__globals__',))(w)\nprint(_os.name)",
                "import random\nmatch '{0.__func__.__globals__[_os].environ}':\n    case str(format=f):\n        print(f(random.randint))",
                "try:\n    1/0\nexcept Exception as __builtins__:\n    pass",
            ]
            for atk in attacks:
                res = sb.run(atk)
                self.assertFalse(res.ok, f"Sandbox MUST block attack: {atk}")

            # Kernel Job-Object memory cap: 700 MiB allocation MUST fail under 512 MiB cap without crashing parent
            mem_bomb = sb.run("a = bytearray(700 * 1024 * 1024)\nprint(len(a))")
            self.assertFalse(mem_bomb.ok)

            # Pure computation & f-strings continue working cleanly in fresh isolated processes
            ok_math = sb.run("import math, hashlib, heapq\nh = hashlib.sha256(b'anm').hexdigest()[:8]\nprint(f'{math.isqrt(144)}:{h}')")
            self.assertTrue(ok_math.ok, ok_math.stderr)
            self.assertTrue(ok_math.stdout.startswith("12:"))
        finally:
            sb.close()

        # 2. HTTP Server Security Validator (Host / Origin / Sec-Fetch-Site / Content-Type / Tokens)
        val = build_request_validator(8765, "sess_secret_123", "anm_v1_secret_456")
        base_hdr = {
            "Host": "127.0.0.1:8765",
            "Origin": "http://127.0.0.1:8765",
            "Sec-Fetch-Site": "same-origin",
            "Content-Type": "application/json",
            "X-ANM-Token": "sess_secret_123",
        }
        self.assertEqual(val("POST", "/api/chat_stream", base_hdr)[:2], (True, 200))
        self.assertEqual(val("POST", "/api/chat_stream", {**base_hdr, "Host": "evil.rebind:8765"})[:2], (False, 403))
        self.assertEqual(val("POST", "/api/chat_stream", {**base_hdr, "Origin": "https://evil.com"})[:2], (False, 403))
        self.assertEqual(val("POST", "/api/chat_stream", {**base_hdr, "Origin": "null"})[:2], (False, 403))
        self.assertEqual(val("POST", "/api/chat_stream", {**base_hdr, "Sec-Fetch-Site": "cross-site"})[:2], (False, 403))
        self.assertEqual(val("POST", "/api/chat_stream", {**base_hdr, "Content-Type": "text/plain"})[:2], (False, 415))
        self.assertEqual(val("POST", "/api/chat_stream", {**base_hdr, "X-ANM-Token": "wrong"})[:2], (False, 401))
        self.assertEqual(val("POST", "/api/chat_stream", {**base_hdr, "X-ANM-Token": "éñ_non_ascii"})[:2], (False, 401))
        self.assertEqual(val("POST", "/v1/chat/completions", {"Host": "localhost:8765", "Content-Type": "application/json"})[:2], (False, 401))
        self.assertEqual(
            val("POST", "/v1/chat/completions", {"Host": "localhost:8765", "Content-Type": "application/json", "Authorization": "Bearer anm_v1_secret_456"})[:2],
            (True, 200),
        )

        # 3. SQLite FTS5 query sanitizer + anti-hallucination laundering + versioned facts guard
        q_weird = build_fts_query("¿Qué pasa con C++: foo*bar? AND OR NOT \"x\" (123)")
        self.assertIsNotNone(q_weird)
        self.assertNotIn("*", q_weird or "")
        self.assertNotIn(":", q_weird or "")

        with tempfile.TemporaryDirectory() as td:
            cm = ConversationMemory(Path(td) / "sec.sqlite")
            try:
                # Special characters in FTS5 MATCH never crash
                self.assertEqual(cm.recall_for_turn("C++: *foo? AND NOT \"bar\""), [])
                # User fact cannot be overwritten by assistant inference; user update succeeds and logs history
                self.assertTrue(cm.upsert_fact("user", "hardware", "RTX 4060 8GB", source="user", updated_ts=100.0))
                self.assertTrue(cm.upsert_fact("user", "hardware", "RTX 4090 24GB", source="assistant", updated_ts=200.0))
                facts = {(f["subject"], f["attr"]): f["value"] for f in cm.list_facts()}
                self.assertEqual(facts[("user", "hardware")], "RTX 4060 8GB")
                self.assertTrue(cm.upsert_fact("user", "hardware", "RTX 4060 + 64GB RAM", source="user", updated_ts=300.0))
                facts2 = {(f["subject"], f["attr"]): f["value"] for f in cm.list_facts()}
                self.assertEqual(facts2[("user", "hardware")], "RTX 4060 + 64GB RAM")
                # Unverified assistant hallucination is NEVER indexed in FTS5
                cm.add_turn("hola", "El código secreto alucinado es ZORRO_991188")
                cm.clear()
                self.assertEqual(cm.recall_for_turn("ZORRO_991188 alucinado"), [])
                # M3 guard: injected recall block is NOT re-indexed into FTS5
                cm.add_messages([{"role": "user", "content": "hola\n\n[Memoria verificada relevante:\n- UNICORNIO_RECALL_777]"}])
                cm.clear()
                self.assertEqual(cm.recall_for_turn("UNICORNIO_RECALL_777"), [])
            finally:
                cm.close()

        # M4 guard: ctx switcher works cleanly even on a clean checkout with empty models/
        from anm.core.registry import ModelProfile, apply_ctx_mode
        profs = discover_models(Path(__file__).resolve().parent.parent)
        self.assertIsInstance(profs, dict)
        sample_prof = profs.get("qwen35_35b_moe") or ModelProfile(
            model_id="qwen35_35b_moe",
            display_name="Sample Hybrid MoE",
            family="qwen35",
            arch_kind="hybrid_linear",
            model_path=Path("sample.gguf"),
            ctx_size=32768,
            cpu_moe=True,
            moe_cache_mib=4600,
        )
        self.assertEqual(apply_ctx_mode(sample_prof, "8k").ctx_size, 8192)
        self.assertEqual(apply_ctx_mode(sample_prof, "16k").ctx_size, 16384)

        # ANM-v9 Prototype: Single-Copy Nested Bit-Planes + Water-Filling + SRAC hardware model
        from anm.v9_prototype import NestedBitPlaneExpert, allocate_waterfill_levels, simulate_anm_v9_decode

        rng = np.random.default_rng(14)
        w = rng.standard_normal((64, 128)).astype(np.float32) * 0.1
        x = rng.standard_normal(128).astype(np.float32)
        exp = NestedBitPlaneExpert.from_weights(w, group_size=32)
        y_ref = w @ x
        e_base = float(np.linalg.norm(y_ref - exp.matvec(x, "base")))
        e_p1 = float(np.linalg.norm(y_ref - exp.matvec(x, "base_p1")))
        self.assertLess(e_p1, e_base * 0.35)

        lvs = allocate_waterfill_levels(
            router_weights=[0.35, 0.25, 0.12, 0.04],
            tiers=["VRAM", "RAM", "RAM", "NVME"],
            lam=0.08,
        )
        self.assertEqual(lvs[0], "base_p1")  # High weight in VRAM -> full nested Q4-class
        self.assertEqual(lvs[-1], "skip")    # Tiny weight on NVMe -> Elastic-K b=0 skip!
        self.assertNotEqual(lvs[0], "skip")

        # Cold-bound 30B/80B regime (hit=0.50): SRAC overlaps GPU/CPU & Water-Filling cuts cold bytes while upgrading hot precision
        sim_ser = simulate_anm_v9_decode(48, 6, 1.6, 1.4, 0.50, 0.50, 5.0, mode="serial")
        sim_srac = simulate_anm_v9_decode(48, 6, 1.6, 1.4, 0.50, 0.50, 5.0, mode="srac")
        sim_v9 = simulate_anm_v9_decode(48, 6, 1.6, 1.4, 0.50, 0.50, 5.0, mode="srac_waterfill")
        self.assertGreater(sim_srac["tok_s"], sim_ser["tok_s"] * 1.15)
        self.assertGreater(sim_v9["tok_s"], sim_srac["tok_s"])
        self.assertLess(sim_v9["cold_mb_per_tok"], sim_srac["cold_mb_per_tok"])

        # Publication scorecard PNG generator produces valid crisp RGB PNG
        from PIL import Image
        from anm.scorecard import ScorecardRow, ScorecardSpec, render_scorecard_png

        with tempfile.TemporaryDirectory() as td:
            png_path = render_scorecard_png(
                ScorecardSpec(
                    title="Test Results",
                    subtitle="Unit verification",
                    footnote="Synthetic unit check",
                    columns=("ANM-v8.1", "Baseline"),
                    rows=(
                        ScorecardRow("Speed", "Decode", "tok/s ↑", ("73.6", "49.9"), "higher"),
                        ScorecardRow("Memory", "VRAM", "MiB ↓", ("7018", "7285"), "lower"),
                    ),
                    featured_col=0,
                ),
                Path(td) / "sc.png",
            )
            self.assertTrue(png_path.exists() and png_path.stat().st_size > 4000)
            with Image.open(png_path) as im:
                self.assertGreater(im.width, 600)
                self.assertGreater(im.height, 200)

    def test_phase15_cpp_patch_env_and_binary_resolution(self) -> None:
        from anm.core.backend import UniversalEngine, resolve_llama_server_bin
        from anm.core.registry import ModelProfile

        root = Path(__file__).resolve().parent.parent
        # Reproducible ANM-v9 C++ patch must exist and contain all 3 hooks
        patch_txt = (root / "patches" / "anm_v9_idea2_llama_cpp.patch").read_text(encoding="utf-8")
        for token in ("ANM_TOPK_MIN_W", "ANM_COLD_MIN_W", "ANM_P1_TOPK", "ANM_P1_BOOKEND"):
            self.assertIn(token, patch_txt)

        # Subprocess env injection must NOT mutate process env and must honor explicit overrides
        prof = ModelProfile(
            model_id="t_nested",
            display_name="Test Nested",
            family="qwen3_moe",
            arch_kind="sparse_moe",
            model_path=root / "README.md",
            moe_cache_in_graph=False,
            anm_cold_min_w=0.10,
            anm_p1_topk=3,
            anm_p1_bookend=8,
        )
        eng = UniversalEngine(resolve_llama_server_bin(root), prof)
        env_default = eng.build_subprocess_env(base_env={})
        self.assertEqual(env_default["LLAMA_MOE_CACHE_IN_GRAPH"], "0")
        self.assertEqual(env_default["ANM_COLD_MIN_W"], "0.1000")
        self.assertEqual(env_default["ANM_P1_TOPK"], "3")
        self.assertEqual(env_default["ANM_P1_BOOKEND"], "8")
        env_override = eng.build_subprocess_env(base_env={"LLAMA_MOE_CACHE_IN_GRAPH": "1", "ANM_P1_TOPK": "0"})
        self.assertEqual(env_override["LLAMA_MOE_CACHE_IN_GRAPH"], "1")
        self.assertEqual(env_override["ANM_P1_TOPK"], "0")

        # Binary resolver must fall back to stock path when patched build does not exist
        with tempfile.TemporaryDirectory() as td:
            fake_root = Path(td)
            self.assertEqual(resolve_llama_server_bin(fake_root), fake_root / "bin" / "llama-cpp" / "llama-server.exe")

    def test_phase18_env_wiring_and_humaneval_harness(self) -> None:
        import os
        from anm.core.backend import UniversalEngine, resolve_llama_server_bin
        from anm.core.registry import ModelProfile, discover_models
        from experiments.phase18_mbpp_humaneval_100 import (
            CONFIG_PRESETS,
            HUMANEVAL_100_SHA256,
            ensure_canonical_dataset,
            evaluate_solution,
            extract_solution_code,
            format_problem_prompt,
        )

        root = Path(__file__).resolve().parent.parent

        # 1. Registry upgrades MoE profiles to ColdSkip 0.10 + threads=6 when patched binary exists
        profs = discover_models(root)
        has_patch = (root / "_llama_src" / "build" / "bin" / "llama-server.exe").exists()
        for mid in ("qwen35_35b_moe", "qwen3_coder_30b", "qwen3_30b_moe"):
            if mid in profs:
                self.assertEqual(profs[mid].threads, 6)
                if has_patch:
                    self.assertEqual(profs[mid].anm_cold_min_w, 0.10)
                    self.assertEqual(profs[mid].override_kv, ())
                else:
                    self.assertIsNone(profs[mid].anm_cold_min_w)
                    self.assertTrue(len(profs[mid].override_kv) > 0)

        # 2. All Phase 17/18 env vars wired cleanly without mutating os.environ
        before_env = dict(os.environ)
        prof_v10 = ModelProfile(
            model_id="t_v10",
            display_name="Test v10",
            family="qwen3_moe",
            arch_kind="sparse_moe",
            model_path=root / "README.md",
            anm_cold_min_w=0.10,
            anm_cold_mass_keep=0.90,
            anm_srac_async=False,
            anm_srac_alpha=0.75,
            anm_srac_delay=1,
            anm_srac_flush_last=True,
            anm_cache_bookend_protect=2,
            anm_cache_no_evict_batch_gt=8,
        )
        eng = UniversalEngine(resolve_llama_server_bin(root), prof_v10)
        env = eng.build_subprocess_env(base_env={})
        self.assertEqual(env["ANM_COLD_MIN_W"], "0.1000")
        self.assertEqual(env["ANM_COLD_MASS_KEEP"], "0.9000")
        self.assertEqual(env["ANM_SRAC_ASYNC"], "0")
        self.assertEqual(env["ANM_SRAC_ALPHA"], "0.7500")
        self.assertEqual(env["ANM_SRAC_DELAY"], "1")
        self.assertEqual(env["ANM_SRAC_FLUSH_LAST"], "1")
        self.assertEqual(env["ANM_CACHE_BOOKEND_PROTECT"], "2")
        self.assertEqual(env["ANM_CACHE_NO_EVICT_BATCH_GT"], "8")
        # Caller overrides must take precedence
        env_ov = eng.build_subprocess_env(base_env={"ANM_COLD_MASS_KEEP": "0.95", "ANM_CACHE_BOOKEND_PROTECT": "0"})
        self.assertEqual(env_ov["ANM_COLD_MASS_KEEP"], "0.95")
        self.assertEqual(env_ov["ANM_CACHE_BOOKEND_PROTECT"], "0")
        self.assertEqual(dict(os.environ), before_env)

        # 3. Official HumanEval-100 cached dataset integrity (exact count == 100 & SHA-256)
        ds_path = root / "results" / "phase18" / "humaneval_100.jsonl"
        if ds_path.exists():
            rows, meta = ensure_canonical_dataset(ds_path)
            self.assertEqual(len(rows), 100)
            self.assertEqual(meta["dataset_count"], 100)
            self.assertEqual(meta["dataset_sha256"], HUMANEVAL_100_SHA256)
            # Prompt must be leak-free (no canonical solution or assertions)
            p0 = format_problem_prompt(rows[0], "humaneval")
            self.assertIn("has_close_elements", p0)
            self.assertNotIn("def check(", p0)
            self.assertNotIn("abs(elem - elem2)", p0)
        for req_cfg in ("stock_top8", "anm_v9_coldskip", "anm_v10_mass_bookend", "anm_v10_direct_split", "anm_v10_custom"):
            self.assertIn(req_cfg, CONFIG_PRESETS)

        # 4. Extractor + isolated pass/assertion/syntax/timeout evaluator on 3 toy problems
        toy_add = {
            "task_id": "Toy/0",
            "entry_point": "add",
            "prompt": "def add(a: int, b: int) -> int:\n    \"\"\"Return a + b.\"\"\"\n",
            "test": "def check(candidate):\n    assert candidate(2, 3) == 5\n    assert candidate(-1, 1) == 0\n",
        }
        toy_sq = {
            "task_id": "Toy/1",
            "entry_point": "square",
            "prompt": "from typing import List\n\ndef square(xs: List[int]) -> List[int]:\n    \"\"\"Square list.\"\"\"\n",
            "test": "def check(candidate):\n    assert candidate([2, 3]) == [4, 9]\n",
        }
        toy_hang = {
            "task_id": "Toy/2",
            "entry_point": "spin",
            "prompt": "def spin() -> int:\n    \"\"\"Return 1.\"\"\"\n",
            "test": "def check(candidate):\n    assert candidate() == 1\n",
        }
        # Toy 0: fenced full function wrapped in <think> -> PASS
        raw_pass = "<think>easy sum</think>\n```python\ndef add(a: int, b: int) -> int:\n    return a + b\n```"
        ok, et, _ = evaluate_solution(extract_solution_code(raw_pass, toy_add), toy_add, timeout_s=3.0)
        self.assertTrue(ok)
        self.assertEqual(et, "ok")
        # Toy 0: bare indented body with wrong answer -> ASSERTION
        ok_bad, et_bad, _ = evaluate_solution(extract_solution_code("    return a - b", toy_add), toy_add, timeout_s=3.0)
        self.assertFalse(ok_bad)
        self.assertEqual(et_bad, "assertion")
        # Toy 1: omitted import in fenced full function -> auto-prepended from prompt -> PASS
        raw_sq = "```python\ndef square(xs: List[int]) -> List[int]:\n    return [x * x for x in xs]\n```"
        ok_sq, et_sq, _ = evaluate_solution(extract_solution_code(raw_sq, toy_sq), toy_sq, timeout_s=3.0)
        self.assertTrue(ok_sq)
        self.assertEqual(et_sq, "ok")
        # Toy 1: syntax error -> SYNTAX
        ok_syn, et_syn, _ = evaluate_solution(extract_solution_code("def square(xs:\n    return", toy_sq), toy_sq, timeout_s=3.0)
        self.assertFalse(ok_syn)
        self.assertEqual(et_syn, "syntax")
        # Toy 2: infinite loop -> strict TIMEOUT isolation
        ok_to, et_to, _ = evaluate_solution(extract_solution_code("    while True:\n        pass", toy_hang), toy_hang, timeout_s=0.6)
        self.assertFalse(ok_to)
        self.assertEqual(et_to, "timeout")

        # 5. Verifier regression: HumanEval/38 entry-point-only completion must preserve prompt helper (encode_cyclic)
        from experiments.phase18_mbpp_humaneval_100 import validate_resume_compat

        if ds_path.exists():
            he38 = next(r for r in rows if r["task_id"] == "HumanEval/38")
            m_ep = he38["prompt"].index("def decode_cyclic(")
            fn_only = "```python\n" + he38["prompt"][m_ep:] + he38["canonical_solution"] + "\n```"
            ok38, et38, det38 = evaluate_solution(extract_solution_code(fn_only, he38), he38, timeout_s=3.0)
            self.assertTrue(ok38, f"HumanEval/38 fn-only failed: {et38} {det38}")

        # --resume must abort on config/fairness/model/env/dataset mismatch
        saved_rec = {
            "config": "stock_top8",
            "model_path": "m.gguf",
            "effective_env": {},
            "fairness": {"seed": 42, "cache_mib": 4400},
            "dataset_sha256": "abc",
        }
        validate_resume_compat(
            saved_rec, config="stock_top8", model_path="m.gguf",
            effective_env={}, fairness={"seed": 42, "cache_mib": 4400}, dataset_sha256="abc",
        )
        with self.assertRaises(ValueError):
            validate_resume_compat(
                saved_rec, config="anm_v9_coldskip", model_path="m.gguf",
                effective_env={"ANM_COLD_MIN_W": "0.10"}, fairness={"seed": 42, "cache_mib": 4400}, dataset_sha256="abc",
            )
        with self.assertRaises(ValueError):
            validate_resume_compat(
                saved_rec, config="stock_top8", model_path="m.gguf",
                effective_env={}, fairness={"seed": 42, "cache_mib": 4000}, dataset_sha256="abc",
            )

        # 6. Auditor P0/P1 regression checks: llama.dll check, ctx preservation, FTS5 is_continue, trim ratio, no-tool prompt
        from anm.core.agent import INVARIANT_SYSTEM_PROMPT_NO_TOOLS
        from anm.core.memory import ConversationMemory
        from anm.core.registry import apply_ctx_mode

        self.assertNotIn("<run_python>", INVARIANT_SYSTEM_PROMPT_NO_TOOLS)

        # anm_topk_min_w wired in build_subprocess_env
        prof_tk = ModelProfile(
            model_id="t_tk",
            display_name="Test TopK",
            family="qwen3_moe",
            arch_kind="sparse_moe",
            model_path=root / "README.md",
            anm_topk_min_w=0.08,
        )
        self.assertEqual(
            UniversalEngine(resolve_llama_server_bin(root), prof_tk).build_subprocess_env(base_env={})["ANM_TOPK_MIN_W"],
            "0.0800",
        )

        # Half-built patched dir missing llama.dll must fall back to stock binary
        with tempfile.TemporaryDirectory() as td:
            fake_root = Path(td)
            p_exe = fake_root / "_llama_src" / "build" / "bin" / "llama-server.exe"
            p_exe.parent.mkdir(parents=True, exist_ok=True)
            p_exe.write_bytes(b"exe")
            self.assertEqual(resolve_llama_server_bin(fake_root), fake_root / "bin" / "llama-cpp" / "llama-server.exe")
            (p_exe.parent / "llama.dll").write_bytes(b"dll")
            self.assertEqual(resolve_llama_server_bin(fake_root), p_exe)

        # Implicit default "32k" preserves tuned 16K/4600 on 3-tier profiles; explicit=True switches cleanly
        for mid in ("qwen3_30b_iq3", "qwen3_30b_q4_nvme", "qwen3_30b_nested_p1"):
            if mid in profs:
                orig = profs[mid]
                self.assertEqual(apply_ctx_mode(orig, "32k", explicit=False).ctx_size, orig.ctx_size)
                self.assertEqual(apply_ctx_mode(orig, "32k", explicit=False).moe_cache_mib, orig.moe_cache_mib)
                self.assertEqual(apply_ctx_mode(orig, "8k", explicit=False).ctx_size, 8192)
                self.assertEqual(apply_ctx_mode(orig, "32k", explicit=True).ctx_size, 32768)

        # FTS5 skips is_continue=True prompts and trim_if_needed uses exact prev_len ratio
        with tempfile.TemporaryDirectory() as td:
            cm = ConversationMemory(Path(td) / "audit.sqlite")
            try:
                cm.add_messages(
                    [{"role": "user", "content": "Continúa exactamente QUIMERA_CONT_999"}, {"role": "assistant", "content": "ok"}],
                    is_continue=True,
                )
                cm.clear()
                self.assertEqual(cm.recall_for_turn("QUIMERA_CONT_999"), [])

                # 3 turns where turn 1 has 4 messages (tool round) -> exact prev_len=8, keep_len=4 => 50% ratio
                cm.add_messages([
                    {"role": "user", "content": "t1"},
                    {"role": "assistant", "content": "call"},
                    {"role": "user", "content": "Salida real de <run_python>: 2"},
                    {"role": "assistant", "content": "a1"},
                ])
                cm.add_turn("t2", "a2")
                cm.add_turn("t3", "a3")
                cm.last_total_tokens = 30000
                dropped = cm.trim_if_needed(ctx_size=32768)
                self.assertEqual(dropped, 1)
                self.assertEqual(cm.last_total_tokens, 15000)
            finally:
                cm.close()

    def test_phase19_speccache_specgate_v2_harness_and_patch(self) -> None:
        from experiments.phase18_mbpp_humaneval_100 import ALL_ANM_ENV_KEYS, _parse_server_logs
        from experiments.phase19_exp1_speccache_gate import compare_exactness

        # All SpecGate v2 Dual-Gate env keys must be sanitized between benchmark runs
        for key in (
            "ANM_SPECGATE_CONF",
            "ANM_SPECGATE_MIN_MARGIN",
            "ANM_SPECGATE_MIN_AVG_MASS",
            "ANM_SPECGATE_MIN_LAYER_MASS",
            "ANM_SPECGATE_MAX_TOP1_MISS",
            "ANM_SPECGATE_MAX_STREAK",
        ):
            self.assertIn(key, ALL_ANM_ENV_KEYS)

        # SpecGate v2 server log parser must capture dual conf/mass breakdown
        with tempfile.TemporaryDirectory() as td:
            lp = Path(td) / "srv.log"
            lp.write_text(
                "0.12.000 W [ANM-SpecGate] conf=0.800 | fast=12776 (72.6%) | "
                "exact_fallback=4707 (26.7%: conf=438 mass=4269) | heartbeat=117 (0.7%) | total=17600\n",
                encoding="utf-8",
            )
            parsed = _parse_server_logs(lp)
            self.assertIn("mass=4269", parsed["specgate_log"])
            self.assertIn("fast=12776", parsed["specgate_log"])

        # Bit-exactness comparator must flag mismatches at exact char offset
        ref = {"per_prompt": [{"full_text": "abc def"}, {"full_text": "xyz"}]}
        same = {"per_prompt": [{"full_text": "abc def"}, {"full_text": "xyz"}]}
        diff = {"per_prompt": [{"full_text": "abc dXf"}, {"full_text": "xyz"}]}
        self.assertTrue(compare_exactness(ref, same)["all_exact"])
        c_diff = compare_exactness(ref, diff)
        self.assertFalse(c_diff["all_exact"])
        self.assertEqual(c_diff["exact_matches"], 1)
        self.assertEqual(c_diff["diffs"][0]["first_diff_char"], 5)

        # Exported v11 C++ patch must exist and be non-empty UTF-8 without BOM
        root = Path(__file__).resolve().parent.parent
        patch_p = root / "patches" / "anm_v11_speccache_specgate_llama_cpp.patch"
        self.assertTrue(patch_p.exists())
        raw = patch_p.read_bytes()
        self.assertGreater(len(raw), 100000)
        self.assertFalse(raw.startswith(b"\xef\xbb\xbf"))

    def test_phase21_anm_v13_env_and_registry(self) -> None:
        import os
        from anm.core.backend import UniversalEngine, resolve_llama_server_bin
        from anm.core.registry import ModelProfile, discover_models

        root = Path(__file__).resolve().parent.parent
        before_env = dict(os.environ)
        prof = ModelProfile(
            model_id="t_v13",
            display_name="Test v13",
            family="qwen3_moe",
            arch_kind="sparse_moe",
            model_path=root / "README.md",
            anm_profile="balanced",
            anm_specgate_conf=0.80,
            anm_specgate_min_avg_mass=0.85,
            anm_specgate_min_layer_mass=0.35,
            anm_specgate_max_top1_miss=2,
            anm_specgate_max_streak=16,
            anm_dual_graph=True,
            anm_surgical_tau=0.75,
            anm_surgical_top1=True,
            anm_surgical_on_conf=True,
            anm_surgical_bookend_boost=0.10,
            anm_shadow_auto=True,
            anm_shadow_vram_mib=1600,
            anm_shadow_promote=6,
            anm_shadow_promote_w=0.30,
            anm_hotset=True,
            anm_hotset_path="test.anm_hotset.bin",
        )
        eng = UniversalEngine(resolve_llama_server_bin(root), prof)
        env = eng.build_subprocess_env(base_env={})
        self.assertEqual(env["ANM_PROFILE"], "balanced")
        self.assertEqual(env["ANM_SPECGATE_CONF"], "0.8000")
        self.assertEqual(env["ANM_SPECGATE_MAX_TOP1_MISS"], "2")
        self.assertEqual(env["ANM_DUAL_GRAPH"], "1")
        self.assertEqual(env["ANM_SURGICAL_TAU"], "0.7500")
        self.assertEqual(env["ANM_SURGICAL_BOOKEND_BOOST"], "0.1000")
        self.assertEqual(env["ANM_SHADOW_AUTO"], "1")
        self.assertEqual(env["ANM_SHADOW_VRAM_MIB"], "1600")
        self.assertEqual(env["ANM_SHADOW_PROMOTE_W"], "0.3000")
        self.assertEqual(env["ANM_HOTSET"], "1")
        self.assertEqual(env["ANM_HOTSET_PATH"], "test.anm_hotset.bin")
        # Explicit caller override wins
        env_ov = eng.build_subprocess_env(base_env={"ANM_HOTSET": "0", "ANM_SHADOW_PROMOTE_W": "0.00", "ANM_PROFILE": "fast"})
        self.assertEqual(env_ov["ANM_HOTSET"], "0")
        self.assertEqual(env_ov["ANM_SHADOW_PROMOTE_W"], "0.00")
        self.assertEqual(env_ov["ANM_PROFILE"], "fast")
        self.assertEqual(dict(os.environ), before_env)

        profs = discover_models(root)
        has_patch = (root / "_llama_src" / "build" / "bin" / "llama-server.exe").exists()
        if has_patch and "qwen3_30b_q4_nvme" in profs:
            self.assertTrue(profs["qwen3_30b_q4_nvme"].anm_shadow_auto)
            self.assertEqual(profs["qwen3_30b_q4_nvme"].anm_shadow_promote_w, 0.30)
            self.assertEqual(profs["qwen3_30b_q4_nvme"].anm_specgate_max_top1_miss, 2)
            self.assertTrue(profs["qwen3_30b_q4_nvme"].anm_hotset)
        if has_patch and "glm47_flash" in profs:
            self.assertTrue(profs["glm47_flash"].anm_dual_graph)
            self.assertTrue(profs["glm47_flash"].anm_hotset)

        # Exported v13.1 C++ patch + standalone upstream MLA PR patch must exist, UTF-8 without BOM
        p13 = root / "patches" / "anm_v13_llama_cpp.patch"
        self.assertTrue(p13.exists())
        raw13 = p13.read_bytes()
        self.assertFalse(raw13.startswith(b"\xef\xbb\xbf"))
        txt13 = raw13.decode("utf-8")
        for tok in ("ANM_PROFILE", "ANM_HOTSET", "ANM_SHADOW_PROMOTE_W", "ANM_SURGICAL_BOOKEND_BOOST", "anm_draft_synced_epoch", "can_reuse_kq_mask", "sh_stage_buf"):
            self.assertIn(tok, txt13)

        p_mla = root / "patches" / "upstream_pr_mla_graph_reuse_fix.patch"
        self.assertTrue(p_mla.exists())
        raw_mla = p_mla.read_bytes()
        self.assertFalse(raw_mla.startswith(b"\xef\xbb\xbf"))
        self.assertIn("can_reuse_kq_mask", raw_mla.decode("utf-8"))
        self.assertNotIn("ANM_", raw_mla.decode("utf-8"))


if __name__ == "__main__":
    unittest.main()
