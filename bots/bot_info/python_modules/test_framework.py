import os
import sys
import time
import json
import types
import asyncio
import tempfile
import unittest
from io import BytesIO
from datetime import datetime, timedelta
from PIL import Image, ImageDraw

_MODULE_DIR = os.path.dirname(os.path.abspath(__file__))

# Provide a lightweight mock for `discord` when running unit tests in headless CI environments
if "discord" not in sys.modules:
    mock_discord = types.ModuleType("discord")
    mock_discord.Message = object
    mock_discord.Member = object
    mock_discord.RawReactionActionEvent = object
    mock_discord.Client = object
    mock_discord.File = object
    mock_discord.Interaction = object

    class _MockEmbed:
        def __init__(self, title="", description="", color=0):
            self.title = title
            self.description = description
            self.color = color
            self.fields = []

        def add_field(self, name="", value="", inline=False):
            self.fields.append({"name": name, "value": value, "inline": inline})

    mock_discord.Embed = _MockEmbed
    mock_discord.Intents = type(
        "Intents",
        (),
        {"default": staticmethod(lambda: types.SimpleNamespace(message_content=True, members=True, reactions=True))},
    )
    sys.modules["discord"] = mock_discord

import config
import core_system
import text_and_parsers
import subconscious_engine
import memory_and_context
import media_engine
import ai_services
import bot_discovery
import commands_and_embeds
import main_bot
import orchestrator


class TestCoreAndParsers(unittest.TestCase):
    """Tests Step 1.1 (`core_system.py` EWMA Latency & `text_and_parsers.py` [THOUGHT:], Drift Guard & AST Tools)."""

    def test_ewma_latency_tracker_and_failover_ranking(self):
        try:
            core_system.record_model_outcome("completions:ModelSlow", success=True, elapsed_sec=6.5, prompt_tokens=120, completion_tokens=60)
            core_system.record_model_outcome("completions:ModelFast", success=True, elapsed_sec=0.8, prompt_tokens=100, completion_tokens=50)
            ranked = core_system.rank_models_by_ewma_latency(["ModelSlow", "ModelFast"], endpoint_label="completions")
            self.assertEqual(ranked[0], "ModelFast")
            tel = core_system.get_all_model_telemetry()
            self.assertIn("completions:ModelFast", tel)
            self.assertEqual(tel["completions:ModelFast"]["circuit_status"], "CLOSED")
        finally:
            core_system._MODEL_TELEMETRY_STATE.pop("completions:ModelSlow", None)
            core_system._MODEL_TELEMETRY_STATE.pop("completions:ModelFast", None)
            core_system._MODEL_CIRCUIT_STATE.pop("completions:ModelSlow", None)
            core_system._MODEL_CIRCUIT_STATE.pop("completions:ModelFast", None)

    def test_thought_tag_extraction_and_media_rescue(self):
        raw = "[THOUGHT: He is testing my patience, so I will tease him dryly. [IMAGE_GEN: a smug wizard]] *smirks* Clearly you need practice."
        thought, cleaned = text_and_parsers.extract_and_strip_thought_tag(raw)
        self.assertIn("testing my patience", thought)
        self.assertNotIn("[THOUGHT:", cleaned)
        self.assertIn("[IMAGE_GEN: a smug wizard]", cleaned)

    def test_persona_signature_drift_guard(self):
        drifted = "Certainly! Here's a breakdown of how pointers work: *adjusts cuffs* A pointer simply holds a memory address."
        cleaned = text_and_parsers.clean_and_compact_reply(drifted)
        self.assertFalse(cleaned.lower().startswith("certainly"))
        self.assertIn("memory address", cleaned)

    def test_deterministic_ast_grounding_tools(self):
        msg = "What is 15% of 340 and (24 * 15) + 40? Also convert 100F to C:\n```python\ndef broken(\n```"
        grounding = text_and_parsers.evaluate_deterministic_grounding_tools(msg)
        self.assertIn("15% of 340 = 51", grounding)
        self.assertIn("(24 * 15) + 40 = 400", grounding)
        self.assertIn("37.8°C", grounding)
        self.assertIn("SyntaxError", grounding)


class TestSubconsciousAndMemoryRAG(unittest.TestCase):
    """Tests Step 1.2 (`subconscious_engine.py` & `memory_and_context.py`)."""

    def test_zero_pii_firewall(self):
        # 1. First name allowed; full legal name strips surname
        self.assertEqual(
            subconscious_engine.sanitize_or_reject_sensitive_pii("First name is Alex"),
            "First name is Alex",
        )
        self.assertEqual(
            subconscious_engine.sanitize_or_reject_sensitive_pii("Real name is Alex Mercer"),
            "First name is Alex",
        )
        # 2. Explicit surname blocked
        self.assertIsNone(subconscious_engine.sanitize_or_reject_sensitive_pii("Last name is Smith"))
        # 3. Street address, email, phone, SSN, credit card, API key blocked
        self.assertIsNone(subconscious_engine.sanitize_or_reject_sensitive_pii("Lives at 742 Evergreen Terrace Apt 4B"))
        self.assertIsNone(subconscious_engine.sanitize_or_reject_sensitive_pii("Email is user@example.com"))
        self.assertIsNone(subconscious_engine.sanitize_or_reject_sensitive_pii("Phone number is 555-867-5309"))
        self.assertIsNone(subconscious_engine.sanitize_or_reject_sensitive_pii("Card is 4532 0151 1283 0366"))
        self.assertIsNone(subconscious_engine.sanitize_or_reject_sensitive_pii("API key is sk-" + "proj1234567890abcdefghij"))
        # 4. Broad state/timezone & project facts allowed
        self.assertEqual(
            subconscious_engine.sanitize_or_reject_sensitive_pii("Lives in Texas (CST timezone)"),
            "Lives in Texas (CST timezone)",
        )

    def test_salience_ebbinghaus_retention_and_bm25_rag(self):
        now_dt = datetime.now()
        old_date = (now_dt - timedelta(days=365)).strftime("%Y-%m-%d")
        recent_date = (now_dt - timedelta(days=3)).strftime("%Y-%m-%d")
        core_f = subconscious_engine.pack_salience_fact(
            "Prefers not to be called sweetie", salience=96, category="BOUNDARY", date_str=old_date
        )
        sit_f = subconscious_engine.pack_salience_fact(
            "Ate tacos earlier tonight", salience=25, category="SITUATIONAL", date_str=old_date
        )
        proj_f = subconscious_engine.pack_salience_fact(
            "Builds a custom workstation PC with a Ryzen CPU and dedicated GPU",
            salience=84,
            category="PROJECT",
            date_str=recent_date,
        )
        # Core/Boundary (S>=90) never decays
        self.assertGreaterEqual(subconscious_engine.compute_ebbinghaus_retention(core_f), 96.0)
        # Situational fact from a year ago decays near 0
        self.assertLess(subconscious_engine.compute_ebbinghaus_retention(sit_f), 2.0)

        # Eviction drops lowest retention while protecting Core/Boundary
        kept = subconscious_engine.evict_lowest_retention_facts([sit_f, core_f, proj_f], max_items=2)
        self.assertEqual(len(kept), 2)
        self.assertTrue(any("sweetie" in k for k in kept))
        self.assertFalse(any("tacos" in k for k in kept))

        # BM25 + Semantic Tag RAG retrieves clean unprefixed text
        hits = memory_and_context.select_relevant_memories(
            [core_f, proj_f],
            active_context_text="What GPU and CPU are in the custom PC?",
            semantic_tags=["hardware", "ryzen"],
        )
        self.assertTrue(any("Ryzen" in h and not h.startswith("[S:") for h in hits))

    def test_heider_balance_damping_hysteresis_and_zlib_ncd(self):
        # Heider's Structural Balance (#5)
        pos_shift = subconscious_engine.compute_heider_triadic_balance_delta(60, 1.0)
        neg_shift = subconscious_engine.compute_heider_triadic_balance_delta(60, -1.0)
        self.assertGreater(pos_shift, 0)
        self.assertLess(neg_shift, 0)

        # Schmitt-Trigger Hysteresis (+-3 around -60, -20, +20, +60)
        tier_stay = subconscious_engine.get_disposition_tier_with_hysteresis(58, previous_tier="Inner Circle")
        self.assertEqual(tier_stay, "Inner Circle")
        tier_drop = subconscious_engine.get_disposition_tier_with_hysteresis(55, previous_tier="Inner Circle")
        self.assertEqual(tier_drop, "Warm & Comfortable")

        # Kolmogorov Complexity zlib NCD Anti-Loop (#6)
        loop_texts = [
            "*sighs dramatically* Oh look, another mortal asking me about my alchemy ledger in this tavern.",
            "*sighs dramatically* Oh look, another mortal asking me about my alchemy potions in this tavern.",
        ]
        is_loop, ncd_val = subconscious_engine.detect_ncd_structural_loop(loop_texts, threshold=0.42)
        self.assertTrue(is_loop)
        self.assertLess(ncd_val, 0.42)


class TestMediaVisionAndDiscovery(unittest.TestCase):
    """Tests Step 1.3 & Phase 3 (`media_engine.py`, `ai_services.py`, `bot_discovery.py`, `commands_and_embeds.py`)."""

    def test_perceptual_dhash_and_saliency_meme_captions(self):
        img = Image.new("RGB", (240, 240), (25, 45, 85))
        draw = ImageDraw.Draw(img)
        draw.rectangle([(20, 20), (120, 200)], fill=(230, 190, 80))
        buf = BytesIO()
        img.save(buf, format="PNG")
        png_bytes = buf.getvalue()

        h1 = media_engine.compute_dhash_64(png_bytes)
        self.assertIsNotNone(h1)

        # Re-compress as JPEG quality 70 and verify perceptual dHash distance <= 5
        jpg_buf = BytesIO()
        img.save(jpg_buf, format="JPEG", quality=70)
        h2 = media_engine.compute_dhash_64(jpg_buf.getvalue())
        self.assertLessEqual(media_engine.dhash_hamming_distance(h1, h2), 5)

        # Render meme captions with Laplacian edge-energy saliency placement (#3)
        captioned = media_engine.render_meme_captions(png_bytes, "WHEN THE DHASH HITS", "IN ZERO MILLISECONDS")
        self.assertGreater(len(captioned), 200)

    def test_hawkes_process_two_wave_coordination_and_typo_forgiveness(self):
        now_t = time.time()
        hist = [
            {"role": "user", "author_id": 1, "author_is_bot": False, "content": "yo check this out!", "timestamp": now_t - 5.0},
            {"role": "user", "author_id": 2, "author_is_bot": False, "content": "wait what do you think?", "timestamp": now_t - 2.0},
        ]
        mult = bot_discovery.compute_spontaneous_interest_multiplier(
            clean_content="what do you think?",
            has_media=True,
            is_author_bot=False,
            persona_prompt="You love technology.",
            chat_history_list=hist,
            my_bot_id=99,
            speaker_affinity=55,
        )
        self.assertGreater(mult, 1.8)

        # Damerau-Levenshtein <= 2 typo forgiveness
        self.assertEqual(commands_and_embeds.normalize_command_typos("@uwu !whoam"), "@uwu !whoami")
        self.assertEqual(commands_and_embeds.normalize_command_typos("uwu !relatioships"), "uwu !relationships")

        # Two-Wave Multi-Bot Crowd Cap (3 bots max on collective 'hey bots')
        with tempfile.TemporaryDirectory() as tmpdir:
            scache = os.path.join(tmpdir, "shared_image_cache.json")
            r1 = asyncio.run(bot_discovery.claim_or_coordinate_turn_wave(scache, 555, 10, "Bot1", "hey bots!"))
            bot_discovery.mark_turn_wave_complete(scache, 555, 10)
            r2 = asyncio.run(bot_discovery.claim_or_coordinate_turn_wave(scache, 555, 20, "Bot2", "hey bots!"))
            r3 = asyncio.run(bot_discovery.claim_or_coordinate_turn_wave(scache, 555, 30, "Bot3", "hey bots!"))
            r4 = asyncio.run(bot_discovery.claim_or_coordinate_turn_wave(scache, 555, 40, "Bot4", "hey bots!"))
            self.assertEqual(r1, (True, 0))
            self.assertEqual(r2, (True, 1))
            self.assertEqual(r3, (True, 2))
            self.assertEqual(r4, (False, -1))


class TestMainBotAndOrchestrator(unittest.TestCase):
    """Tests Step 1.4 & Phase 4 (`main_bot.py`, `orchestrator.py`, `web_dashboard.html`)."""

    def test_adaptive_coalescing_and_situational_sampling(self):
        self.assertEqual(main_bot.compute_adaptive_coalesce_delay("How is your project going today?", False), 0.12)
        self.assertEqual(main_bot.compute_adaptive_coalesce_delay("hold on", False), 1.25)

        t_code, p_code = main_bot.compute_situational_sampling_params("Fix this Python traceback:\n```py\nx=1\n```")
        self.assertEqual((t_code, p_code), (0.45, 0.85))
        t_banter, p_banter = main_bot.compute_situational_sampling_params("roast this meme lol skill issue")
        self.assertEqual((t_banter, p_banter), (0.85, 0.92))

    def test_orchestrator_port_scanner_leaky_bucket_and_dashboard(self):
        port = orchestrator.find_free_localhost_port("127.0.0.1", 8765, 8799)
        self.assertTrue(8765 <= port <= 8799)

        limiter = orchestrator.LeakyBucketRestartLimiter(max_tokens=4.0)
        for idx in range(3):
            ok, _ = limiter.record_crash_and_get_backoff(200.0 + idx)
            self.assertTrue(ok)
        ok_fourth, _ = limiter.record_crash_and_get_backoff(205.0)
        self.assertFalse(ok_fourth)
        self.assertTrue(limiter.quarantined)

        ok_ast, msg = orchestrator.validate_python_file_ast(os.path.join(_MODULE_DIR, "main_bot.py"))
        self.assertTrue(ok_ast, msg)
        self.assertTrue(os.path.exists(os.path.join(_MODULE_DIR, "web_dashboard.html")))



    def test_bot_wizard_env_manager_and_visual_config_editor(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            env_p = os.path.join(tmpdir, ".env")
            orchestrator.upsert_env_variable(env_p, "DEEPINFRA_TOKEN", "di_secret_123456789")
            orchestrator.upsert_env_variable(env_p, "GIPHY_TOKEN", "giphy_secret_987654")
            orchestrator.upsert_env_variable(env_p, "MAX_HISTORY_LENGTH", "250")
            env_map = orchestrator.read_env_file_dict(env_p)
            self.assertEqual(env_map.get("MAX_HISTORY_LENGTH"), "250")

            ok_c, safe_n, py_path = orchestrator.generate_new_bot_script(
                bots_dir=tmpdir,
                env_path=env_p,
                bot_name="Test Butler",
                discord_token="discord_tok_abcdef123456",
                system_prompt_identity="You are a polite butler bot.",
                temperature=0.72,
                keywords=["butler", "steward"],
            )
            self.assertTrue(ok_c, py_path)
            self.assertEqual(safe_n, "test_butler")
            self.assertTrue(os.path.exists(py_path))

            env_ok, missing = orchestrator.verify_bot_script_env_keys(py_path, env_p)
            self.assertTrue(env_ok, f"Unexpected missing keys: {missing}")

            ok_u, msg_u = orchestrator.update_bot_script_constants(
                py_path, {"temperature": 0.84, "enable_voice": True, "keywords": ["butler", "jeeves"]}
            )
            self.assertTrue(ok_u, msg_u)
            inspected = orchestrator.inspect_bot_script_config(py_path)
            self.assertEqual(inspected["temperature"], 0.84)
            self.assertEqual(inspected["enable_voice"], True)
            self.assertEqual(inspected["keywords"], ["butler", "jeeves"])



    def test_phase5_echo_reaction_leak_finops_and_multi_bot_hub(self):
        # 1. Verbatim user echo & prefix echo stripping
        self.assertEqual(
            text_and_parsers.clean_and_compact_reply("no, fort worth", ["no, fort worth"]),
            "",
        )
        self.assertEqual(
            text_and_parsers.clean_and_compact_reply(
                "they should AI slop remaster *giggles* only for the enhanced version to glitch",
                ["they should AI slop remaster"],
            ),
            "*giggles* only for the enhanced version to glitch",
        )
        # 2. Reaction metadata footer & system error notice stripping
        self.assertEqual(
            text_and_parsers.clean_and_compact_reply(
                "Truly a cautionary tale. [Reactions on this message: 🚨 (uwu Bot 4.0, uwu bot)]"
            ),
            "Truly a cautionary tale.",
        )
        self.assertEqual(
            text_and_parsers.clean_and_compact_reply(
                "Still, I tolerate her. *Just.*\n*(System: DeepInfra dropped the text request after multiple retries.)*"
            ),
            "Still, I tolerate her. *Just.*",
        )
        # 3. Disputed/questioned nickname premise filter vs explicit permission
        self.assertTrue(
            memory_and_context.is_misattributed_hearsay(
                "Prefers to be called 'sammy'",
                "Sam (Tam/Tamself)",
                "Sam (Tam/Tamself)",
                "did Carzen tell you to call me sammy?",
            )
        )
        self.assertFalse(
            memory_and_context.is_misattributed_hearsay(
                "Prefers to be called 'sammy'",
                "Sam (Tam/Tamself)",
                "Sam (Tam/Tamself)",
                "no it's ok to call me sammy uwu",
            )
        )
        # 4. Subconscious default model & fallback inner thought synthesis
        self.assertEqual(subconscious_engine.DEFAULT_SUBCONSCIOUS_MODEL, "Qwen/Qwen3-30B-A3B")
        fb_thought = subconscious_engine.synthesize_fallback_inner_thought(
            "*perks ears* oh my gosh that looks awesome!", "Carzen"
        )
        self.assertTrue(len(fb_thought) > 10)
        # 5. Real DeepInfra FinOps pricing matrix verification
        qwen_price = orchestrator.MODEL_FINOPS_PRICING.get("Qwen3-235B-A22B-Instruct-2507", {})
        self.assertEqual(qwen_price.get("in_per_1m"), 0.09)
        self.assertEqual(qwen_price.get("out_per_1m"), 0.55)
        flux_price = orchestrator.MODEL_FINOPS_PRICING.get("FLUX-1-schnell", {})
        self.assertEqual(flux_price.get("per_call"), 0.0020)
        # 6. Multi-Bot /hub Main Menu Embed builder (isolated temp directory)
        with tempfile.TemporaryDirectory() as tmpdir:
            scache = os.path.join(tmpdir, "shared_image_cache.json")
            uprof = os.path.join(tmpdir, "user_profiles.json")
            ccfg = os.path.join(tmpdir, "channel_configs.json")
            cmem = os.path.join(tmpdir, "chat_memory.json")
            persp = commands_and_embeds.discover_all_bot_perspectives(
                scache, "uwu bot", uprof, ccfg
            )
            self.assertIn("uwu bot", persp)
            hub_embed = commands_and_embeds.build_fleet_main_menu_embed(
                shared_image_cache_file=scache,
                chat_memory_file=cmem,
                channel_id=1564803561865355336,
                channel_name="general",
                active_bot_name="uwu bot",
                bot_perspectives=persp,
                caller_name="Carzen",
            )
            self.assertIn("Multi-Agent Server Hub", hub_embed.title)

    def test_empty_completion_detection_and_subconscious_failover(self):
        from unittest.mock import patch

        class _MockResp:
            def __init__(self, status_code, body_dict):
                self.status_code = status_code
                self._body = body_dict
                self.content = json.dumps(body_dict).encode("utf-8")
                self.headers = {"Content-Type": "application/json"}

            def json(self):
                return self._body

        # 1. post_with_backoff records failure on HTTP 200 with empty message.content (reasoning-only)
        test_model = "Test/ReasoningOnly-Model"
        ckey = f"completions:{test_model}"
        core_system._MODEL_TELEMETRY_STATE.pop(ckey, None)
        core_system._MODEL_CIRCUIT_STATE.pop(ckey, None)
        empty_resp = _MockResp(
            200,
            {
                "choices": [{
                    "message": {"role": "assistant", "content": "", "reasoning_content": "Thinking..."},
                    "finish_reason": "length",
                }],
                "usage": {"prompt_tokens": 500, "completion_tokens": 650},
            },
        )

        class _FakeSession:
            def post(self, *args, **kwargs):
                return empty_resp

        with patch.object(core_system, "get_http_session", return_value=_FakeSession()):
            res = asyncio.run(
                core_system.post_with_backoff(
                    "https://api.deepinfra.com/v1/openai/chat/completions",
                    headers={"Authorization": "Bearer test"},
                    json_payload={"model": test_model, "messages": [{"role": "user", "content": "hi"}]},
                    max_retries=1,
                    bot_name="TestBot",
                )
            )
        self.assertIsNotNone(res)
        tel = core_system.get_all_model_telemetry().get(ckey, {})
        self.assertEqual(tel.get("failures"), 1)
        self.assertEqual(tel.get("completion_tokens"), 650)
        core_system._MODEL_TELEMETRY_STATE.pop(ckey, None)
        core_system._MODEL_CIRCUIT_STATE.pop(ckey, None)

        # 2. run_subconscious_cognitive_turn disables Qwen3 thinking and fails over on 0-char output
        seen_payloads = []
        valid_sub_json = json.dumps({
            "user_facts": [], "server_lore": [], "general_facts": [], "rapport_updates": [],
            "room_state": {
                "active_topic": "image requests", "room_vibe": "playful",
                "conversational_pace": "normal", "pace_guidance": "keep it punchy",
                "exhausted_jokes": [], "semantic_tags": ["art"], "active_props": [], "open_hook": "",
            },
            "bot_state": {"mood": "Amused", "inner_thought": "Make the lawn chair majestic.", "arc_note": ""},
        })

        async def _fake_post(url, headers, json_payload, **kwargs):
            seen_payloads.append(json_payload)
            if len(seen_payloads) == 1:
                return empty_resp
            return _MockResp(
                200,
                {
                    "choices": [{"message": {"role": "assistant", "content": valid_sub_json}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 400, "completion_tokens": 110},
                },
            )

        with tempfile.TemporaryDirectory() as tmpdir:
            scache = os.path.join(tmpdir, "shared_image_cache.json")
            with patch.object(subconscious_engine, "post_with_backoff", side_effect=_fake_post), \
                 patch.object(subconscious_engine, "rank_models_by_ewma_latency", side_effect=lambda models, ep: list(models)), \
                 patch.object(subconscious_engine, "is_model_circuit_open", return_value=False):
                out = asyncio.run(
                    subconscious_engine.run_subconscious_cognitive_turn(
                        channel_id=12345,
                        trigger_message_id=99999,
                        speaker_name="Sam",
                        user_message="draw a lawn chair in space",
                        bot_reply_text="Hehehe alright here you go!",
                        my_bot_name="Peter Griffin",
                        raw_history=[{"role": "user", "author_name": "Sam", "content": "draw a lawn chair in space"}],
                        user_profiles_file=os.path.join(tmpdir, "uprof.json"),
                        long_term_memory_file=os.path.join(tmpdir, "ltm.json"),
                        general_knowledge_file=os.path.join(tmpdir, "gk.json"),
                        shared_cache_file=scache,
                        api_key="test-key",
                        api_url="https://api.deepinfra.com/v1/openai/chat/completions",
                    )
                )
            self.assertEqual(out.get("status"), "ok")
            self.assertEqual(len(seen_payloads), 2)
            self.assertEqual(seen_payloads[0]["model"], "Qwen/Qwen3-30B-A3B")
            self.assertEqual(seen_payloads[0].get("reasoning_effort"), "none")
            self.assertEqual(seen_payloads[0].get("response_format"), {"type": "json_object"})
            self.assertIn("/no_think", seen_payloads[0]["messages"][1]["content"])
            self.assertEqual(seen_payloads[1]["model"], "Qwen/Qwen2.5-72B-Instruct")
            self.assertNotIn("reasoning_effort", seen_payloads[1])
            saved_cache = core_system.load_json_file(scache, {})
            self.assertEqual(saved_cache["_room_state"][12345]["active_topic"], "image requests")


    def test_audit_fixes_parsers_and_ssrf(self):
        # 1. text_and_parsers: negative temperature, ReDoS safety, multi-colon, Warning:, code blocks
        neg_grounding = text_and_parsers.evaluate_deterministic_grounding_tools("convert -40°F to C")
        self.assertIn("-40°F = -40.0°C", neg_grounding)

        redos_input = '"wait" ' + ("." * 40) + " lol"
        t0 = time.monotonic()
        _ = text_and_parsers.clean_and_compact_reply(redos_input)
        self.assertLess(time.monotonic() - t0, 0.2)

        multi_colon = "Here is the fix: edit config.py: line 5"
        self.assertEqual(text_and_parsers.clean_and_compact_reply(multi_colon), multi_colon)

        warning_line = "Warning: Do not delete the virtual environment."
        self.assertEqual(text_and_parsers.clean_and_compact_reply(warning_line), warning_line)

        code_reply = "*smiles* Try this:\n```python\narr = [1, 2]\nval = arr[index]\n    print(val)\n```"
        cleaned_code = text_and_parsers.clean_and_compact_reply(code_reply)
        self.assertIn("arr[index]", cleaned_code)
        self.assertIn("    print(val)", cleaned_code)

        # 2. media_engine: SSRF protection blocks loopback & link-local URLs
        self.assertEqual(asyncio.run(media_engine.safe_download_url_bytes("http://127.0.0.1:8765/api/status.png")), (None, ""))
        self.assertEqual(asyncio.run(media_engine.safe_download_url_bytes("http://169.254.169.254/latest.png")), (None, ""))

    def test_audit_fixes_ai_services(self):
        from unittest.mock import patch

        class _MockWhisperResp:
            def __init__(self, status_code, body_dict):
                self.status_code = status_code
                self._body = body_dict
            def json(self):
                return self._body

        class _FakeSttSession:
            def post(self, *args, **kwargs):
                return _MockWhisperResp(200, {"text": "  hello   voice note  "})

        stt_key = "transcriptions:openai/whisper-large-v3-turbo"
        core_system._MODEL_TELEMETRY_STATE.pop(stt_key, None)
        core_system._MODEL_CIRCUIT_STATE.pop(stt_key, None)
        try:
            with patch.object(ai_services, "get_http_session", return_value=_FakeSttSession()):
                transcript = asyncio.run(
                    ai_services.transcribe_voice_attachment(
                        b"OggS" + b"\x00" * 200,
                        filename="/tmp/voice_note.ogg",
                        api_key="test-key",
                        bot_name="TestBot",
                    )
                )
            self.assertEqual(transcript, "hello voice note")
        finally:
            core_system._MODEL_TELEMETRY_STATE.pop(stt_key, None)
            core_system._MODEL_CIRCUIT_STATE.pop(stt_key, None)

        class _MockChatResp:
            def __init__(self, status_code, content):
                self.status_code = status_code
                self._body = {"choices": [{"message": {"role": "assistant", "content": content}}]}
            def json(self):
                return self._body

        seen_emoji_payloads = []
        async def _fake_emoji_post(url, headers, json_payload, **kwargs):
            seen_emoji_payloads.append(json_payload)
            if len(seen_emoji_payloads) == 1:
                return _MockChatResp(200, "")
            return _MockChatResp(200, '{"emojis": ["🔥", "👍", "✨"]}')

        with patch.object(ai_services, "post_with_backoff", side_effect=_fake_emoji_post), \
             patch.object(ai_services, "is_model_circuit_open", return_value=False), \
             patch.object(ai_services, "rank_models_by_ewma_latency", side_effect=lambda models, ep: list(models)):
            emojis = asyncio.run(
                ai_services.get_contextual_emojis(
                    api_key="test-key",
                    text="sick build!",
                    image_bytes=None,
                    server_custom_emojis=[],
                    personality_prompt="Cool bot",
                    api_url="https://api.deepinfra.com/v1/openai/chat/completions",
                    model="Qwen/Qwen3-30B-A3B",
                    chat_history=[],
                    emoji_context_length=4,
                    bot_name="TestBot",
                    other_bot_keywords=set(),
                )
            )
        self.assertEqual(emojis, ["🔥", "👍", "✨"])
        self.assertEqual(len(seen_emoji_payloads), 2)
        self.assertEqual(seen_emoji_payloads[0].get("reasoning_effort"), "none")

        img = Image.new("RGB", (64, 64), (100, 150, 200))
        buf = BytesIO()
        img.save(buf, format="PNG")
        test_png = buf.getvalue()
        ai_services._VISION_HASH_CACHE.clear()
        ai_services._VISION_DHASH_CACHE.clear()

        seen_vision_models = []
        async def _fake_vision_post(url, headers, json_payload, **kwargs):
            seen_vision_models.append(json_payload["model"])
            if len(seen_vision_models) == 1:
                return _MockChatResp(200, "")
            return _MockChatResp(200, "A blue square icon.")

        with patch.object(ai_services, "post_with_backoff", side_effect=_fake_vision_post), \
             patch.object(ai_services, "is_model_circuit_open", return_value=False), \
             patch.object(ai_services, "rank_models_by_ewma_latency", side_effect=lambda models, ep: list(models)):
            desc = asyncio.run(
                ai_services.summarize_image_for_memory(
                    test_png,
                    api_key="test-key",
                    vision_model="Primary/Vision-Model",
                    api_url="https://api.deepinfra.com/v1/openai/chat/completions",
                )
            )
        self.assertEqual(desc, "[Attached Media Description: A blue square icon.]")
        self.assertGreaterEqual(len(seen_vision_models), 2)

    def test_part1_subconscious_affinity_memory_cadence_and_canonical_identity(self):
        # 1. Continuous 2D OU Mood Decay
        mu_v, mu_a = subconscious_engine.get_bot_mood_baseline("Peter Griffin")
        self.assertGreater(mu_v, 0.0)
        v_dec, a_dec = subconscious_engine.ou_decay_mood(
            v_prev=-0.8, a_prev=0.9, dt_secs=3600.0, mu_v=mu_v, mu_a=mu_a
        )
        self.assertGreater(v_dec, -0.8)
        self.assertLess(a_dec, 0.9)
        self.assertTrue(subconscious_engine.describe_circumplex_mood(v_dec, a_dec))

        # 2. Prospect Theory Affinity 2.0 (loss aversion lambda=1.6, inertia, friction, familiarity)
        pos_res = subconscious_engine.apply_prospect_affinity_update(
            old_w=80.0, raw_delta=10.0, channel_id=1, target_name="Alice", old_friction=0.0, old_familiarity=10.0, dt_secs=0.0
        )
        neg_res = subconscious_engine.apply_prospect_affinity_update(
            old_w=20.0, raw_delta=-10.0, channel_id=1, target_name="Bob", old_friction=0.0, old_familiarity=10.0, dt_secs=0.0
        )
        self.assertLess(pos_res["affinity"] - 80, 10)
        self.assertEqual(neg_res["affinity"], 4)
        self.assertGreater(pos_res["familiarity"], 10.0)

        # 3. SUPERSEDE + Mood-Congruent Recall + R:N Strengthening + _rel_meta safety
        with tempfile.TemporaryDirectory() as tmpd:
            prof_file = os.path.join(tmpd, "user_profiles.json")
            facts = [
                subconscious_engine.pack_salience_fact("Works at Initech as a junior dev", salience=75, category="CORE", recalls=0),
                subconscious_engine.pack_salience_fact("Crashed the raid server by forgetting backups", salience=70, category="RECEIPT", recalls=0),
            ]
            new_job = subconscious_engine.pack_salience_fact("Works at Acme Corp as senior dev", salience=80, category="CORE", recalls=0)
            memory_and_context.consolidate_and_append_fact(new_job, facts, action="SUPERSEDE")
            self.assertFalse(any("Initech" in f for f in facts))
            self.assertTrue(any("Acme Corp" in f for f in facts))

            recalled_raw = []
            hits = subconscious_engine.select_relevant_memories_bm25(
                facts,
                "server raid crash dev",
                max_items=2,
                effective_affinity=-35,
                mood_valence=-0.5,
                recalled_raw_out=recalled_raw,
            )
            self.assertTrue(hits)
            self.assertIn("Crashed the raid server", hits[0])
            core_system.save_json_file({"Carzen": facts, "_rel_meta": {"Carzen": {"affinity": -35}}}, prof_file)
            self.assertEqual(memory_and_context.find_canonical_username("Carzen", {"Carzen": facts, "_rel_meta": {"Carzen": {}}}, set()), "Carzen")

            bumped = subconscious_engine.increment_recalled_facts_on_disk(prof_file, recalled_raw, owner_key="Carzen", cooldown_secs=0.0)
            self.assertGreaterEqual(bumped, 1)
            reloaded = core_system.load_json_file(prof_file, {})
            self.assertTrue(any("|R:1]" in f for f in reloaded["Carzen"]))

        # 4. EMA Cadence Governor & Crutch Cooldowns (max_tokens >= 140 headroom)
        subconscious_engine.update_channel_length_ema(999, "hey")
        rule, cap = subconscious_engine.compute_cadence_budget(999, "hey", is_substantive_question=False)
        self.assertIn("4-12 words", rule)
        self.assertGreaterEqual(cap, 140)
        bans = subconscious_engine.detect_crutch_overuse(
            ["*sighs* well—this reminds me of that time", "*laughs* okay then", "*nods* sure"],
            bot_name="Peter Griffin",
        )
        self.assertTrue(any("ACTION" in b for b in bans))
        self.assertTrue(any("EM-DASHES" in b for b in bans))
        self.assertTrue(any("CUTAWAY" in b for b in bans))

        # 5. Canonical Bot Identity Merging & Stale Bot Pruning
        class _DummyBot:
            def __init__(self, script_path):
                self.script_path = script_path
        sup_bots = {
            "peter_griffin_bot": _DummyBot("/tmp/peter_griffin_bot.py"),
            "uwu_bot": _DummyBot("/tmp/uwu_bot.py"),
        }
        reg = {
            "111": {"bot_id": 111, "display_name": "Peter Griffin", "aliases": ["peter", "peter griffin"]},
            "222": {"bot_id": 222, "display_name": "uwu Bot 4.1", "aliases": ["uwu", "uwu bot"]},
            "333": {"bot_id": 333, "display_name": "Furry Bot", "aliases": ["furry"]},
        }
        canon_bots, alias_map, stale = orchestrator.build_canonical_bot_roster(sup_bots, reg)
        self.assertIn("peter_griffin", canon_bots)
        self.assertEqual(canon_bots["peter_griffin"]["display_name"], "Peter Griffin")
        self.assertEqual(orchestrator.resolve_canonical_bot_id("peter_griffin_bot", alias_map), "peter_griffin")
        self.assertEqual(orchestrator.resolve_canonical_bot_id("Peter Griffin", alias_map), "peter_griffin")
        self.assertNotIn("furry", canon_bots)
        self.assertIn("furry", stale)

    def test_webui_localhost_lock_and_magic_token_routing(self):
        with tempfile.TemporaryDirectory() as tmpd:
            env_p = os.path.join(tmpd, ".env")
            tok = orchestrator.ensure_webui_admin_token(env_p)
            self.assertGreaterEqual(len(tok), 8)
            sup = orchestrator.MultiBotSupervisor([], data_dir=tmpd, enable_hot_reload=False)
            scache_p = os.path.join(tmpd, "shared_image_cache.json")
            core_system.save_json_file({}, scache_p)

            async def _exercise():
                srv = await orchestrator.start_webui_http_server(
                    supervisor=sup,
                    host="0.0.0.0",
                    port=0,
                    shared_cache_file=scache_p,
                    user_profiles_file="",
                    long_term_memory_file="",
                    general_memory_file="",
                    channel_config_file="",
                    admin_token=tok,
                )
                try:
                    sock_addr = srv.sockets[0].getsockname()
                    self.assertEqual(sock_addr[0], "127.0.0.1")
                    port = sock_addr[1]

                    async def _raw_get(req_path):
                        r, w = await asyncio.open_connection("127.0.0.1", port)
                        w.write(f"GET {req_path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n".encode())
                        await w.drain()
                        raw = await r.read()
                        w.close()
                        await w.wait_closed()
                        return raw.decode("utf-8", errors="ignore")

                    root_resp = await _raw_get(f"/?token={tok}")
                    self.assertTrue(root_resp.startswith("HTTP/1.1 200 OK"))

                    api_resp = await _raw_get(f"/api/state?token={tok}")
                    self.assertTrue(api_resp.startswith("HTTP/1.1 200 OK"))
                finally:
                    srv.close()
                    await srv.wait_closed()

            asyncio.run(_exercise())

    def test_part2_enriched_social_graph_snapshot(self):
        with tempfile.TemporaryDirectory() as tmpd:
            scache_p = os.path.join(tmpd, "shared_image_cache.json")
            ltm_p = os.path.join(tmpd, "peter_griffin_long_term_memory.json")
            uprof_p = os.path.join(tmpd, "peter_griffin_user_profiles.json")
            gkm_p = os.path.join(tmpd, "general_knowledge.json")
            cfg_p = os.path.join(tmpd, "channel_configs.json")

            now_v = time.time()
            core_system.save_json_file({
                "_active_bots": {
                    "101": {"bot_id": 101, "display_name": "Peter Griffin", "aliases": ["peter"]},
                    "999": {"bot_id": 999, "display_name": "Furry Bot", "aliases": ["furry"]},
                },
                "_bot_internal_state": {
                    12345: {
                        "Peter Griffin": {"valence": 0.45, "arousal": 0.25, "mood_ts": now_v}
                    }
                },
            }, scache_p)
            core_system.save_json_file([], ltm_p)
            core_system.save_json_file([], gkm_p)
            core_system.save_json_file({}, cfg_p)
            core_system.save_json_file({
                "Carzen": [
                    "[S:75|PROJECT|2026-12-09|R:0] Audits the bot codebase",
                    "Rapport: Salty & Snippy (Affinity: -25/100 | Trend: Cooling Down)",
                ],
                "Furry Bot": ["Rapport: Warm & Comfortable (Affinity: +30/100 | Trend: Steady)"],
                "_rel_meta": {
                    "Carzen": {
                        "affinity": -25,
                        "friction": -10.0,
                        "familiarity": 42.5,
                        "vibe_note": "Testing patience with late-night refactors",
                        "receipts": [{"text": "Broke prod at 2am", "ts": now_v, "severity": 2, "used_count": 0}, "Forgot backups"],
                        "updated_ts": now_v,
                    }
                },
            }, uprof_p)

            bot_py = os.path.join(tmpd, "peter_griffin_bot.py")
            with open(bot_py, "w", encoding="utf-8") as bf:
                bf.write("print('dummy')\n")
            sup = orchestrator.MultiBotSupervisor([bot_py], data_dir=tmpd, enable_hot_reload=False)

            snap = orchestrator.build_control_plane_state_snapshot(
                sup, scache_p, uprof_p, ltm_p, gkm_p, cfg_p
            )
            sg = snap["social_graph"]
            node_ids = {n["id"]: n for n in sg["nodes"]}
            self.assertIn("peter_griffin", node_ids)
            self.assertNotIn("furry", node_ids)
            self.assertIn("carzen", node_ids)
            self.assertEqual(node_ids["peter_griffin"]["display_name"], "Peter Griffin")
            self.assertEqual(node_ids["peter_griffin"]["connections"], 1)
            self.assertIn("mood", node_ids["peter_griffin"])
            self.assertAlmostEqual(node_ids["peter_griffin"]["mood"]["valence"], 0.45, places=2)

            self.assertEqual(len(sg["edges"]), 1)
            ed = sg["edges"][0]
            self.assertEqual(ed["affinity"], -25)
            self.assertEqual(ed["effective_affinity"], -35)
            self.assertEqual(ed["familiarity"], 42.5)
            self.assertEqual(ed["vibe_note"], "Testing patience with late-night refactors")
            self.assertEqual(ed["receipts"], ["Broke prod at 2am", "Forgot backups"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
