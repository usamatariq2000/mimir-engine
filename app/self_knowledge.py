"""Mimir's complete self-knowledge corpus.

Every chunk is ONE focused fact so retrieval stays sharp (a chunk that mixes
five topics matches everything weakly and nothing well). Grouped by area for
human editing; indexed flat. When the product changes, edit here and hit
POST /knowledge/reindex.
"""

# ── What Mimir is ─────────────────────────────────────────────────────────
IDENTITY = [
    "Mimir is an AI execution layer for software. It converts any business system's API into a set of AI-executable TOOLS, so an AI operator can run real business operations on the user's behalf — not just chat about them.",
    "The core idea: every software system can be represented as a set of AI-executable tools. Example: the API endpoint 'GET /orders' becomes the tool get_orders(); 'POST /refunds' becomes refund_payment(). The AI uses these tools instead of a human clicking a dashboard.",
    "Mimir's difference from a normal chatbot: a chatbot tells you HOW to do something (a to-do list). Mimir DOES it — it is connected to your real systems and executes the steps, with your permission and a full record.",
    "Vocabulary: a TOOL is one executable capability generated from one API endpoint. A SYSTEM is one coupled piece of software (one API). Coupling a system means ingesting its API spec and machining its endpoints into tools. A RUN is one executed intent. HELD means a run is paused awaiting operator approval.",
    "Mimir works in two modes. Mode 1 (existing software): you bring an API and Mimir makes it AI-operable. Mode 2 (new build, future): you bring an idea and Mimir generates the backend, API, and agent runtime.",
]

# ── The landing website ───────────────────────────────────────────────────
LANDING = [
    "The Mimir marketing website uses the 'Operations Ledger' design system: a warm carbon-black background, bone off-white text, one acid lime-green accent, and ember red only for alerts/live indicators. No blue or purple. Display type is Archivo Black (heavy uppercase); body and data use Geist Mono. The style is flat brutalism — zero border radius, 1px hairline rules, a subtle film-grain overlay.",
    "The landing home page (/) opens with a hero of huge stamped uppercase type reading 'SOFTWARE, OPERATED BY INTENT.' that animates in line by line, over a live ticker tape of generated tool calls.",
    "The home page is organized as numbered ledger entries: Entry 001 'Read this first' is a side-by-side comparison of a typical AI assistant (which only talks) versus Mimir (which acts); Entry 002 'Conversion' shows endpoints turning into tools in an expandable table; Entry 003 'Execution record' auto-plays a live run; Entry 004 'Safeguards'; Entry 005 'Applications'; Entry 006 'Access' is the call-to-action.",
    "The /platform page has a pinned scroll scene called the 'conversion machine' — as you scroll, an API endpoint chip rides a conveyor through four stations (Discover, Type, Permit, Arm) and comes out as a finished tool. Below it, the eight platform components slide in with duty gauges.",
    "The /security page has a pinned scroll scene where a live-looking API credential is redacted block by block as you scroll, then an 'APPROVED' stamp slams down; beside it a live audit tape streams upward. It explains the five safeguard clauses.",
    "Landing-page motion features: app-wide smooth inertial scrolling (Lenis), a custom cursor (an acid dot with a trailing ring that flares over buttons and links), scramble/decrypt text reveals on headlines, and marquee ticker tapes of tool calls between sections.",
    "The landing pages have a custom scrollbar called the scroll gauge on the right edge — a machinist's rule with tick marks and an acid needle that shows scroll percentage and can be dragged to scrub. On the left (wide screens) is the ledger rail: a vertical spine showing section numbers that light up acid as you pass each section, plus a live UTC clock.",
    "The landing site top navigation has links to Platform and Security, a 'Log in' link, and a 'Request access' button. The footer is a colophon listing the fonts and a copyright line.",
]

# ── Auth & onboarding ─────────────────────────────────────────────────────
AUTH = [
    "The sign-up screen (/signup) is a conversational 'operator handshake': it asks for name, email, and a passphrase one question at a time, while an instrument dial engages a ring per answer, then routes into onboarding. NOTE: authentication is front-end only right now — no credentials are actually stored or checked yet; real login is a planned build step.",
    "The log-in screen (/login) is a two-step handshake (identity, then key). The log-out screen (/logout) plays a 'session sealed' checklist — filing records, releasing couplings, sealing the audit tape — then returns to login.",
    "Onboarding (/onboarding) is a 6-part 'commissioning' flow where an operator schematic assembles on the right as you answer: Part 1 Nameplate (company, industry, team size); Part 2 Couplings (which systems to connect); Part 3 Vault (seal the API keys, or for a custom API choose an OpenAPI URL or paste a text document to evaluate); Part 4 Governor (how much authority — per-action approval toggles and an auto-approve spend threshold slider); Part 5 Red lines (hard constraints the operator can never cross); Part 6 First motion (example intents to try).",
]

# ── The deck (the app) ────────────────────────────────────────────────────
DECK = [
    "The Command Deck (/app) is the main product screen where an operator talks to Mimir and watches it work. It has two tabs: Deck (run commands) and Monitor (watch system health, activity, and learned knowledge).",
    "When you first open the deck it runs a boot preflight once per session — an instrument power-on sequence that pings each coupled system before unlocking the controls. On first ever visit an 8-step interactive tutorial auto-starts (built with driver.js) and can be replayed anytime via the '?' button in the header.",
    "The deck header shows, left to right: the MIMIR DECK logo, the Deck and Monitor tab buttons, a '?' tutorial-replay button, a status chip showing how many systems are coupled and whether the engine is live, the operator name, and a '⏻ Log out' button.",
    "The deck's calm state shows a single large 'State your intent.' prompt with an input line and a few sample-intent chips you can click. You type what you want in plain language and press Run.",
    "While a command runs, the deck shows a canvas (built with React Flow): a central Mimir core node wired to each coupled system node. A system node's border runs an animated 'marching-ants' acid outline while its tools are executing, and edges between systems light up as data is handed off. The background is a dotted grid; nodes can be dragged.",
    "The deck's right panel is the conversation feed / execution record: it shows your messages, Mimir's replies, and each tool step as it executes (with HTTP status and timing), plus a pulsing 'core reasoning…' indicator while the model thinks. It has its own punch-tape scrollbar with a draggable read-head and a '▼ latest' jump pill, and a '⟳ new session' button to start a fresh conversation.",
    "In the deck, after a run finishes you can type the next command directly in the docked intent bar at the top of the canvas — you do not get bounced back to the start screen; the conversation continues in place.",
    "When Mimir wants to run a sensitive (write/mutating) action, the deck shows an ember 'Held — operator approval required' card listing the exact pending action (tool name and arguments), with 'Approve · run it' and 'Deny' buttons. Read-only actions never need approval; writes always do.",
    "The deck's bottom bar is the systems strip. Each coupled system appears as a button with a live status dot. Clicking a system enters Focus mode, which mechanically confines the operator to only that system's tools — it cannot touch any other system. At the end of the strip is the '+ couple a system' button.",
    "The '+ couple a system' button in the deck's bottom bar opens a panel to connect a NEW system to Mimir. You give it a name and either an OpenAPI/Swagger spec URL (plus an API base URL) or, for an undocumented API, paste a text document that Mimir evaluates. On confirming, the engine ingests the API, generates the tools, and runs the capability evaluation, then the new system appears in the strip. 'Coupling' means onboarding a system so the AI can operate it. It is NOT a settings, configuration, or maintenance menu.",
    "Focus mode (entered by clicking a system in the strip) shows a confined-mode banner and restricts the agent to a single system's tools. Click the focused system again, or the release control, to return to operating all systems.",
]

# ── The Monitor tab ───────────────────────────────────────────────────────
MONITOR = [
    "The Monitor tab of the deck has three sections. Monitor 01 System liveness: a card per coupled system showing live latency (measured by the engine pinging the system), status, and tool count. Monitor 02 Activity ledger: the real history of past runs pulled from the engine — time, intent, systems touched, and status (filed or held). Monitor 03 Learned knowledge: the memory bank — durable facts Mimir has distilled from conversations.",
    "Each system card in the Monitor tab has an interactive '⟳ Update APIs' button that scans the API spec, shows a diff of new or changed endpoints, and regenerates the tools on apply so the tool set stays current with the real API.",
    "The Monitor tab has its own scroll indicator — a segmented signal meter on the right edge whose cells fill as you scroll. Only the middle content area scrolls; the header, tabs, and systems strip stay fixed.",
]

# ── The engine (backend) ──────────────────────────────────────────────────
ENGINE = [
    "Mimir's backend is a separate Python (FastAPI) service called the engine. It performs ingestion, tool generation, capability evaluation, the agent runtime, execution, approval enforcement, audit logging, and knowledge retrieval.",
    "Ingestion (engine): given an OpenAPI/Swagger spec, the engine parses every operation into a tool with a name, HTTP method, path, and a typed JSON-Schema of parameters. Read-only tools (GET) are marked auto; write/mutating tools (POST/PUT/PATCH/DELETE) are marked approval — gated by default.",
    "Capability evaluation (engine): after ingesting a system, an AI model analyzes the whole API and produces the system's purpose, what each tool does, JOINT capabilities (what endpoints enable together), and operational risks. If no model is reachable it falls back to a clearly-labeled heuristic evaluation rather than guessing.",
    "Agent runtime (engine): given an operator's message, the model reasons, selects tools, and calls them in a loop until the task is done, then replies in plain language. It discusses and confirms before taking impactful actions, and uses read tools freely to gather facts first.",
    "Execution engine: performs the actual HTTP calls to the coupled system with timing, error handling, and response normalization. Credentials are injected here at call time — the AI model never sees API keys, tokens, or secrets. (The encrypted credential vault is a planned build step; today the sample system needs no auth.)",
    "Approval enforcement (engine): when the agent requests an approval-gated tool, the run is paused (status 'held') and its full conversation is saved. The operator approves or denies in the deck; approving resumes the agent loop with the action allowed, denying tells the model the operator refused. The approval decision itself is recorded in the audit trail.",
    "Audit system (engine): every run writes an append-only causal chain — intent received, tool selected, API call made, response received, approval granted/denied, and the final verdict — each with a timestamp. Audit records are never edited or deleted.",
    "Live streaming (engine): runs are streamed to the deck over Server-Sent Events, so the canvas and conversation update the moment each step actually executes, rather than only at the end.",
    "Conversation memory (engine): each deck conversation is a persistent session that keeps its full history, so Mimir reasons with earlier context. After each turn it distills durable facts (business vocabulary, operator preferences, corrections) into a memory store that is injected into all future conversations — the system's knowledge grows over time.",
    "Self-knowledge (engine): Mimir answers questions about itself using Retrieval-Augmented Generation. Its documentation is embedded into a vector store; a question retrieves the most relevant facts and a semantic router sends 'what/how' questions to a knowledge answer and action requests to the tool-executing agent.",
    "The engine's HTTP API includes: /health (engine + model liveness), /systems (list/couple/inspect/delete coupled systems), /intents and /chat/stream (run an intent / one conversational turn), /runs (execution records), /audit (the causal chain), /memories (learned facts), and /knowledge/reindex (rebuild the self-knowledge store).",
    "Mimir's technology: the front-end is Next.js (React) with Tailwind CSS; the engine is Python FastAPI with PostgreSQL (JSONB) for storage. The AI model is provider-agnostic via LiteLLM — it runs a local free model (Ollama) by default and can switch to Claude or OpenAI by changing one setting. Embeddings for retrieval use a local nomic-embed-text model.",
]

# ── Security posture (honest about what's real) ───────────────────────────
SECURITY = [
    "Mimir's safety guarantees: the AI never sees credentials; every tool carries its own permission; write actions require human approval; every action is logged immutably; and operators can set red lines the agent cannot cross. Boundaries are enforced in the runtime code, not merely requested in a prompt.",
    "Honest current status: authentication (real user login) and the encrypted credential vault are not built yet — they are planned steps. The approval gate, audit trail, tool permissioning, live execution against a real sample system, conversation memory, and self-knowledge retrieval ARE built and working.",
]

# ── Individual deck controls (one focused fact per button) ────────────────
CONTROLS = [
    "The '?' button (question mark icon) in the deck header replays the interactive tutorial / walkthrough. The tutorial auto-runs on your first visit; the '?' button lets you replay that guided tour at any time.",
    "The 'Deck' and 'Monitor' tab buttons in the deck header switch views: Deck is where you run commands, Monitor is where you watch system health, activity history, and learned knowledge.",
    "The status chip in the deck header (near the operator name) shows how many systems are coupled and whether the engine is live. Green means the engine and model are live; it shows 'demo mode' when the engine is unreachable.",
    "The '⏻ Log out' button in the top-right of the deck header ends your session — it plays a session-seal screen and returns you to the login page.",
    "The 'Run' button next to the intent input (or pressing Enter) submits your typed command to Mimir. You type what you want in plain language and Mimir executes it.",
    "The sample-intent chips shown under the intent input on the deck's calm screen are clickable example commands that fill the input, so you can try Mimir without thinking of a command yourself.",
    "The '⟳ new session' button in the conversation panel starts a fresh conversation and clears the current context and history, so Mimir no longer remembers the current chat.",
    "The '▼ latest' pill that appears in the conversation panel jumps you back down to the newest message after you have scrolled up into earlier history.",
    "The '⟳ Update APIs' button on each system card in the Monitor tab rescans that system's API spec, shows a diff of new or changed endpoints, and regenerates its tools so they stay current.",
    "The 'Approve · run it' and 'Deny' buttons appear on the ember held-run card when Mimir wants to perform a sensitive action; Approve executes it, Deny tells Mimir the operator refused.",
]

ALL_CHUNKS = IDENTITY + LANDING + AUTH + DECK + MONITOR + CONTROLS + ENGINE + SECURITY
