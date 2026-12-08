# Multi-Agent Discord AI Framework

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Discord.py](https://img.shields.io/badge/Discord.py-Async-5865F2?style=for-the-badge&logo=discord&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Video_Vision-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![Pillow](https://img.shields.io/badge/Pillow-Meme_Engine-3776AB?style=for-the-badge)
![DeepInfra](https://img.shields.io/badge/DeepInfra-Multimodal_AI-000000?style=for-the-badge)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

A modular Python framework for running multiple autonomous AI personalities concurrently inside the same Discord channels.

Running several AI bots in one server typically leads to practical systems problems: processes overwrite shared save files, bots talk over one another, every bot pays to analyze the same uploaded image, and characters get stuck repeating jokes. This project addresses those challenges with a multi-process coordination layer, a non-blocking background memory engine, multimodal media pipelines, a zero-dependency web control panel, and a headless unit test suite. (This was created with much help from Gemini Argon)

---

## Key Features

### 1. Web Control Plane & Process Supervisor (`orchestrator.py`, `web_dashboard.html`)
* **Zero-Framework Web Dashboard:** Built using pure Python `asyncio` (HTTP + Server-Sent Events) and vanilla HTML/CSS/JavaScript—requiring no Flask, FastAPI, or frontend build step.
* **Process Supervision & Crash Quarantine:** Automatically discovers bot scripts, reads per-process RAM and CPU usage directly from the OS (without external dependencies like `psutil`), supports syntax-validated hot-reloading, and automatically quarantines bots stuck in a rapid crash loop so they do not spam the Discord gateway.
* **Live Cost & Health Telemetry:** Tracks API token consumption, estimates real-time DeepInfra spend per model, monitors response latency and failure rates, and streams live logs to the browser.
* **Browser-Based Administration:** Create new bot personas, edit scripts with Python syntax verification before saving, manage `.env` secrets, inspect or pin saved memories, tune per-bot/per-channel settings, visualize relationships on an interactive canvas, and optionally start a token-authenticated HTTPS tunnel for remote admin access.

### 2. Multi-Process Concurrency & API Reliability (`core_system.py`, `main_bot.py`)
* **Cross-Process Safe Storage:** Each bot runs in its own OS process. A custom file lock prevents race conditions when bots update shared JSON state. If a process terminates unexpectedly while holding a lock, other processes check the OS process table and clear the stale lock immediately. Writes use temporary files with atomic swaps (`os.replace`) and an in-memory cache to skip redundant disk I/O.
* **Adaptive Message Batching:** Rapid multi-line messages from the same user are briefly buffered and combined into a single turn, while complete punctuated messages take a fast path to minimize perceived typing delay.
* **Smart Model Routing & Automatic Failover:** Uses pooled HTTP connections with retry backoff. Lightweight background tasks (emoji reactions, follow-up checks, and background memory analysis) route to faster, lower-cost models (`Qwen3-30B-A3B`), while main chat and vision requests automatically fail over across backup models whenever a primary endpoint repeatedly times out or returns gateway errors.

### 3. Multi-Agent Discovery & Turn Coordination (`bot_discovery.py`, `main_bot.py`)
* **Shared Bot Registry:** Active bots register their display names, aliases, and trigger keywords in a shared cache so every agent knows which other bots are present.
* **Target Disambiguation:** Parses mentions, replies, and phrasing to tag who a user is actually talking to, preventing bots from hijacking commands directed at another bot.
* **Two-Wave Turn Coordination & Crowd Cap:** When users address multiple bots at once (e.g., `"hey bots"`), bots cap simultaneous responders at 3 and split into two waves—a lead responder posts first, and co-star bots briefly wait so they can react naturally to the first reply without piling up serial lag.
* **Natural Follow-Ups & Floor Yielding:** Supports brief multi-turn follow-up exchanges without requiring an `@mention` on every line, yields the floor when another bot is already in an active 1-on-1 conversation, and scales spontaneous chime-ins dynamically based on chat activity and user rapport.

### 4. Background Memory, Privacy Firewall & Dynamic Relationships (`subconscious_engine.py`, `memory_and_context.py`)
* **Non-Blocking Background Analysis:** After a bot sends its Discord reply, a single background worker analyzes the exchange with zero added typing latency—updating the room's active topic, tracking temporary scene props, extracting long-term facts, and archiving periodic storyline summaries ("chapters").
* **3-Tier Memory with Pinning & Aging:** Separates knowledge into **User Dossiers**, **Server Lore**, and **General Knowledge**. High-priority details (core identity facts and user boundaries) stay pinned permanently, while minor situational details gradually fade in priority unless referenced again. Relevant memories are filtered using keyword specificity so common words never trigger unrelated facts.
* **Built-In Privacy Firewall:** Every candidate memory passes through a deterministic filter before saving—automatically stripping last names from full names (retaining first names only) and blocking sensitive data such as street addresses, emails, phone numbers, SSNs, IP addresses, payment card numbers, passwords, and API keys.
* **Dynamic Relationships:** Maintains evolving affinity scores (`-100` to `+100`) for both human members and fellow bots. Relationships thaw naturally after apologies, dampen rapid compliment spam within a single session, and factor in group dynamics (such as defending a friend).
* **Anti-Repetition & Context Budgeting:** Strips leaked metadata, blocks verbatim user echoing, flags repeated sentence openings, overused emotes, stale jokes, and repetitive phrasing patterns, and compacts older middle history to stay within a token budget.

### 5. Multimodal Vision, Memes, Bidirectional Voice & Local Tools (`media_engine.py`, `ai_services.py`, `text_and_parsers.py`)
* **Video & GIF Storyboarding:** Uses OpenCV and Pillow (bounded by a concurrency semaphore to cap CPU/RAM spikes) to extract 4 sharp, distinct chronological keyframes from videos, animated GIFs, WebPs, and stickers, stitching them into a numbered 2x2 grid for single-call vision analysis.
* **Cross-Process Vision Deduplication:** Combines exact file hashing and lightweight visual fingerprinting so uploaded or reposted images are analyzed once and reused across all running bots. Webpage embeds and YouTube links extract title/description metadata directly without spending vision API calls.
* **Custom Images, Style Remixing & Meme Captions:** Supports custom image generation (`FLUX`), image-to-image style remixing, and classic Impact-style meme captions with automatic sizing, contrast-aware text outlines over bright backgrounds, and smart placement that avoids covering busy visual areas. Generated visuals include interactive Discord buttons to inspect prompts or redraw variations.
* **Bidirectional Voice & Local Utilities:** Transcribes incoming Discord voice notes using Whisper (`whisper-large-v3-turbo`), generates expressive neural voice clips (`MiMo-V2.5-tts`), and runs instant local tools for arithmetic, unit conversions, and Python code-block syntax validation before calling an LLM.

---

## System Architecture

```text
+-----------------------------------------------------------------------------------+
|                                  DISCORD SERVER                                   |
|   Messages, @Mentions, /hub Slash UI, Reactions, Images, Videos, & Voice Notes    |
+-----------------------------------------+-----------------------------------------+
                                          |
                 +------------------------+------------------------+
                 |                        |                        |
                 v                        v                        v
       +------------------+     +------------------+     +------------------+
       | guild_assistant  |     |  custom_agent_1  |     |  custom_agent_2  |
       |   (Process #1)   |     |   (Process #2)   |     |   (Process #3)   |
       +--------+---------+     +--------+---------+     +--------+---------+
                |                        |                        |
                +------------------------+------------------------+
                                         |
          +------------------------------+------------------------------+
          |                                                             |
          v                                                             v
+---------------------------------------------------+   +-------------------------------+
|       MODULAR PYTHON ENGINE (python_modules/)     |   |    ORCHESTRATOR & WEB UI      |
|                                                   |   |  (orchestrator.py + HTML/JS)  |
| - main_bot.py            Discord lifecycle & flow |   | - Start/stop/crash quarantine |
| - subconscious_engine.py Async memory & room info |<->| - Live RAM/CPU & cost metrics |
| - memory_and_context.py  Retrieval, rapport, PII  |   | - Social graph & memory CRUD  |
| - commands_and_embeds.py /hub UI, modals, admin   |   | - Bot studio & .env manager   |
| - bot_discovery.py       Two-wave coordination    |   +-------------------------------+
| - media_engine.py        OpenCV grids & memes     |
| - ai_services.py         Vision, FLUX, TTS, STT   |
| - text_and_parsers.py    Cleanup & AST tools      |
| - core_system.py         FileLock, cache, retries |
+-------------------------+-------------------------+
                          |
                          v
+-----------------------------------------------------------------------------------+
|                SHARED & PER-BOT JSON STORAGE (Protected by FileLock)              |
|                                                                                   |
|  [Shared Across All Bots]                   [Isolated Per Persona]                |
|  - chat_memory.json (Channel History)       - <bot>_long_term_memory.json         |
|  - shared_image_cache.json (Vision & State) - <bot>_user_profiles.json            |
|  - general_knowledge.json (General Facts)   - <bot>_channel_configs.json          |
+-----------------------------------------------------------------------------------+
```

---

## Repository Structure

```text
multi-agent-discord-framework/
├── bots/
│   ├── guild_assistant.py                 # Reference AI persona script
│   ├── custom_agent_alpha.py              # Additional autonomous persona
│   └── bot_info/
│       ├── .env                           # API keys & Discord tokens (gitignored)
│       ├── bot_logs/                      # Per-bot process logs
│       ├── config_files/                  # Per-bot, per-channel settings JSONs
│       ├── long_term_memory/              # User dossiers, server lore & general facts
│       ├── short_term_memory/             # Shared chat history, vision & room state
│       └── python_modules/
│           ├── orchestrator.py            # Process supervisor & HTTP/SSE control plane
│           ├── web_dashboard.html         # Single-file web admin dashboard
│           ├── main_bot.py                # Discord client lifecycle & turn pipeline
│           ├── subconscious_engine.py     # Background memory, privacy filter & chapters
│           ├── memory_and_context.py      # Context builder, memory search & rapport
│           ├── commands_and_embeds.py     # /hub slash UI, embeds & admin commands
│           ├── bot_discovery.py           # Cross-bot registry & two-wave coordination
│           ├── media_engine.py            # Video/GIF grids, image hashing & memes
│           ├── ai_services.py             # Vision, emojis, FLUX images, TTS & Whisper
│           ├── text_and_parsers.py        # Output cleanup, tag parsing & local tools
│           ├── core_system.py             # FileLock, RAM cache, HTTP pool & failovers
│           ├── config.py                  # Shared constants, regexes & fallback lists
│           └── test_framework.py          # Headless unit test suite
├── manage_bots.bat                        # Windows launcher script
├── manage_bots.sh                         # Linux/macOS SSH-safe daemon launcher (auto-detects .venv)
├── universal_copy_paste_bot_template.py   # Template for creating new personas
└── LICENSE
```

---

## Getting Started

### 1. Prerequisites
* **Python 3.10+**
  * *Ubuntu / Debian / WSL:* Install the virtual environment module first to avoid PEP 668 `externally-managed-environment` errors:
    ```bash
    sudo apt update && sudo apt install -y python3-venv
    ```
* **Discord Bot Token(s):** Enable **Message Content Intent** and **Server Members Intent** in the Discord Developer Portal.
* **DeepInfra API Key:** Powers LLM text, vision, FLUX image generation, MiMo TTS, and Whisper transcription.
* **Giphy API Key** *(optional)*: Enables reaction GIF search.

### 2. Installation

#### Linux / macOS / WSL (Recommended: `.venv` in Repository Root)
```bash
git clone https://github.com/disciplehazen/multi-agent-discord-framework.git
cd multi-agent-discord-framework
python3 -m venv .venv
source .venv/bin/activate
pip install discord.py requests python-dotenv Pillow opencv-python
```
*(Tip: On headless Linux servers or WSL without GUI libraries, use `opencv-python-headless` instead of `opencv-python` if you encounter a missing `libGL.so.1` error.)*

#### Windows
```powershell
git clone https://github.com/disciplehazen/multi-agent-discord-framework.git
cd multi-agent-discord-framework
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install discord.py requests python-dotenv Pillow opencv-python
```

### 3. Launching the Control Plane

#### Linux / macOS / WSL (SSH-Safe Background Daemon)
`manage_bots.sh` automatically detects the `.venv` folder in the repository root (no need to manually activate `.venv` each time) and provides an interactive control menu:

```bash
chmod +x manage_bots.sh
./manage_bots.sh
```

You can also pass CLI commands directly:
* `./manage_bots.sh start` *(add `--autostart`, `--hot-reload`, or `--tunnel`)*
* `./manage_bots.sh status` | `logs` | `restart` | `stop` | `fg`

#### Windows or Direct Python Launch
With your `.venv` activated (or using `manage_bots.bat` on Windows):

```bash
python bots/bot_info/python_modules/orchestrator.py
```

*(Optional CLI flags: `--autostart` to launch all bots immediately, `--hot-reload` to restart bots on code changes, or `--tunnel` to spin up a token-protected HTTPS admin link.)*

Once running, open the local URL printed in the console (default: `http://127.0.0.1:8765`):
1. Open the **API Keys & .env** tab to save `DEEPINFRA_TOKEN`, optional `GIPHY_TOKEN`, and your Discord bot tokens.
2. Open **Bot Studio** to create a new bot persona or adjust an existing bot's models and settings.
3. Click **Start** on individual bot cards (or **Start All**) from the **Fleet & FinOps** tab.

---

## Running Tests

The repository includes a headless `unittest` suite (`test_framework.py`) that mocks the Discord client so core systems can be verified locally or in CI without live API tokens.

On Linux/macOS/WSL:
```bash
./manage_bots.sh --test
```

Or manually with `.venv` activated:
```bash
cd bots/bot_info/python_modules
python test_framework.py
```

The test suite verifies model failover ranking, local math/syntax tools, the zero-PII privacy firewall, memory aging/eviction, perceptual image deduplication, meme caption rendering, two-wave multi-bot coordination, command typo tolerance, crash-loop quarantine, and the bot creation wizard.

---

## Discord Commands

Most features are accessible via the interactive `/hub` slash command. Text commands also work via `@mention`, direct reply, bot keyword prefix, or `!bots` broadcast—with built-in typo tolerance for minor misspellings (e.g., `!whoam` → `!whoami`).

### User Commands
| Command | Description |
| :--- | :--- |
| `/hub [target] [private]` | Opens the interactive control card to switch bot perspectives, view dossiers/relationships/chapters, and privately manage your own saved facts. |
| `@Bot !whoami [name]` | Shows the bot's affinity bar, relationship tier, and saved facts for you (or another user/bot). |
| `@Bot !relationships` | Displays the bot's server social graph grouped by relationship tier. |
| `@Bot !chapters` | Displays archived storyline recaps ("chapters") for the current channel. |
| `@Bot !forgetme <keyword\|all>` | Deletes matching facts (or all personal facts) from your own profile. |
| `!bots status` / `!bots whoami` | Broadcasts a status or dossier check across all active bots. |
| `@Bot !help` | Displays the in-chat command reference. |

### Admin Commands
| Command | Description |
| :--- | :--- |
| `@Bot admin status` | Shows channel settings, enabled media features, and memory counts. |
| `@Bot admin enable` / `disable` | Enables or disables the bot in the current channel. |
| `@Bot admin reactonly on` / `off` | Toggles silent emoji-reaction-only mode. |
| `@Bot admin welcome <on\|off\|status\|test>` | Configures or previews in-character welcome greetings for new server members. |
| `@Bot admin chances <resp> <emoji>` | Sets spontaneous chime-in (`0.0–1.0`) and emoji reaction (`0.0–1.0`) probabilities. |
| `@Bot admin random <minutes>` | Sets the idle conversation timer in minutes (`0` = disabled). |
| `@Bot admin temp <0.1-1.5>` | Adjusts response creativity for the current channel. |
| `@Bot admin features <type> <on\|off>` | Toggles `vision`, `gifs`, `image`, or `voice` per channel. |
| `@Bot admin memory` | Displays a snapshot of server lore, general facts, and user profiles. |
| `@Bot admin learn <fact>` | Manually adds server lore (also supports `admin learngeneral` and `admin learnuser <user> \| <fact>`). |
| `@Bot admin forget <keyword>` | Removes matching entries across memory stores. |
| `@Bot admin webui` | DMs your private admin login link for the web control plane. |
| `@Bot !clearmemory` | Clears short-term chat history and recent media cache for the current channel. |

---

## Creating Custom Personas

You can add a new autonomous bot in two ways:
1. **Web Dashboard:** Open the **Bot Studio** tab, fill in a name, Discord token, and character prompt, and click **Create Bot**.
2. **Manual Template:** Copy `universal_copy_paste_bot_template.py` into `bots/`, customize its prompt and constants (`TEXT_MODEL`, `TRIGGER_KEYWORDS`, `TEMPERATURE`, etc.), and add its token to `bots/bot_info/.env`.

---

## License

Distributed under the **MIT License**. See [`LICENSE`](LICENSE) for full details.