# agent.py

# ======================================================
# 🎧 DAY 4: SIMPLE FAQ SDR + LEAD CAPTURE AGENT
# 🚀 Voice-Based Sales Development Representative (SDR)
# ======================================================
import os
import json
import re
import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Annotated, Optional, Literal

from dotenv import load_dotenv
from pydantic import Field

# LiveKit agent imports (same as your environment)
from livekit.agents import (
    Agent,
    AgentSession,
    JobContext,
    JobProcess,
    RoomInputOptions,
    WorkerOptions,
    cli,
    function_tool,
    RunContext,
)

# Plugins (adjust names if your environment differs)
from livekit.plugins import murf, silero, google, deepgram, noise_cancellation
from livekit.plugins.turn_detector.multilingual import MultilingualModel

logger = logging.getLogger("sdr_agent")
load_dotenv(".env.local")

# ------------------------------
# Config / Files
# ------------------------------
FAQ_FILE = "company_faq.json"
LEADS_DIR = "./leads/"

# ------------------------------
# Default company + FAQ (Indian company)
# Replace or extend this JSON with the company you pick.
# ------------------------------
DEFAULT_COMPANY = {
    "company": {
        "name": "Freshworks",
        "description": "Freshworks provides cloud-based SaaS tools for customer engagement, ITSM and CRM (Freshdesk, Freshservice, Freshworks CRM).",
        "trusted_by": "75,000+ businesses"
    },
    "faqs": [
        {
            "id": "what_is_freshworks",
            "question": "What does Freshworks do?",
            "answer": "Freshworks builds cloud-based SaaS for customer support, IT service management, CRM and marketing: Freshdesk (helpdesk), Freshservice (ITSM), Freshworks CRM (sales)."
        },
        {
            "id": "who_is_it_for",
            "question": "Who is this for?",
            "answer": "Freshworks products target support, sales, marketing and IT teams across small businesses to large enterprises needing customer engagement and helpdesk capabilities."
        },
        {
            "id": "is_there_a_free_tier",
            "question": "Do you have a free tier or trial?",
            "answer": "Yes — several Freshworks products offer a Free plan or free trial (for example, Freshdesk has a Free plan and trials for higher tiers). Check product pricing pages for current details."
        },
        {
            "id": "pricing_basics",
            "question": "What are the pricing basics?",
            "answer": "Pricing varies by product and plan. Entry-level paid plans often start from single-digit to low-double-digit USD per user/month depending on the product and billing cadence. Confirm exact pricing on product pages."
        },
        {
            "id": "ai_features",
            "question": "Does Freshworks use AI?",
            "answer": "Yes — Freshworks includes AI capabilities (Freddy AI) for automations and assistants in certain plans and add-ons."
        }
    ]
}

# ------------------------------
# Helpers: load / persist FAQ & leads
# ------------------------------
def ensure_faq_file():
    """Create FAQ file if missing, then load and return data."""
    base_dir = os.path.dirname(__file__) if "__file__" in globals() else os.getcwd()
    path = os.path.join(base_dir, FAQ_FILE)
    if not os.path.exists(path):
        print(f"⚠️ {FAQ_FILE} not found. Creating default FAQ at {path} ...")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(DEFAULT_COMPANY, f, indent=2)
        print("✅ company_faq.json created.")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

COMPANY_CONTENT = ensure_faq_file()
FAQ_LIST = COMPANY_CONTENT.get("faqs", [])
COMPANY_INFO = COMPANY_CONTENT.get("company", {})

def save_lead(lead: dict) -> str:
    os.makedirs(LEADS_DIR, exist_ok=True)
    ts = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    filename = os.path.join(LEADS_DIR, f"lead_{ts}.json")
    with open(filename, "w", encoding="utf-8") as f:
        json.dump(lead, f, indent=2)
    return filename

# ------------------------------
# Simple FAQ matcher (keyword overlap)
# ------------------------------
def match_faq(user_text: str):
    """
    Find the best FAQ matching the user_text using simple token overlap.
    Returns the FAQ dict or None.
    """
    if not user_text:
        return None
    toks = set(re.findall(r"\w+", user_text.lower()))
    best = None
    best_score = 0
    for faq in FAQ_LIST:
        corpus = (faq.get("question","") + " " + faq.get("answer","")).lower()
        corpus_toks = set(re.findall(r"\w+", corpus))
        score = len(toks & corpus_toks)
        # also boost matches containing key question words
        if score > best_score:
            best_score = score
            best = faq
    # threshold: require at least one overlap
    return best if best_score >= 1 else None

# ------------------------------
# SDR State
# ------------------------------
@dataclass
class SDRState:
    # Currently captured lead fields
    lead: dict = None
    # what lead field agent will ask next (None when not capturing)
    next_field: Optional[str] = None
    # whether we are actively capturing
    capturing: bool = False

    def start_lead(self):
        # initialize lead object
        self.lead = {
            "name": None,
            "company": None,
            "email": None,
            "role": None,
            "use_case": None,
            "team_size": None,
            "timeline": None,
            "captured_at": datetime.utcnow().isoformat() + "Z",
            "source_company": COMPANY_INFO.get("name")
        }
        self.capturing = True
        self.next_field = "name"

    def set_field(self, field, value):
        if not self.lead:
            self.start_lead()
        if field in self.lead:
            self.lead[field] = value
            # progress to next field in order
            order = ["name","company","email","role","use_case","team_size","timeline"]
            try:
                idx = order.index(field)
                self.next_field = order[idx+1] if idx+1 < len(order) else None
            except ValueError:
                self.next_field = None
            return True
        return False

    def finish(self):
        self.capturing = False
        filename = save_lead(self.lead or {})
        return filename

# ------------------------------
# Tools exposed to the agent
# ------------------------------
@function_tool
async def select_company(ctx: RunContext[SDRState], company_name: Annotated[str, Field(description="Company name to set (optional)")]) -> str:
    """
    Sets/acknowledges the company the SDR is representing.
    By default we load from company_faq.json.
    """
    # We simply confirm the loaded company
    name = COMPANY_INFO.get("name", "Our Company")
    return f"Representing {name}. Short description: {COMPANY_INFO.get('description','')}"

@function_tool
async def answer_faq(ctx: RunContext[SDRState], question: Annotated[str, Field(description="User question about product/company/pricing")]) -> str:
    """
    Answer using only entries from the loaded FAQ file.
    If no match found, politely offer to connect to a specialist.
    """
    faq = match_faq(question)
    if faq:
        return faq.get("answer")
    else:
        return ("I don't have that information in our FAQ. "
                "Would you like me to capture some details and connect you to a product specialist or book a demo?")

@function_tool
async def start_lead_capture(ctx: RunContext[SDRState]) -> str:
    """
    Begin a lead capture flow. This will initialize lead fields and ask for the first field.
    """
    state: SDRState = ctx.userdata
    state.start_lead()
    return ("Thanks — I can capture a few details to help our team follow up. "
            "May I have your full name?")

@function_tool
async def collect_lead_field(ctx: RunContext[SDRState], field_name: Annotated[str, Field(description="Field name to store (name,company,email,role,use_case,team_size,timeline)")], value: Annotated[str, Field(description="Value to store for the field")]) -> str:
    """
    Store a single lead field and return prompt for the next one (or summary if finished).
    Use this tool as the agent collects info from the user.
    """
    state: SDRState = ctx.userdata
    f = (field_name or "").strip().lower()
    v = (value or "").strip()
    if not state.lead:
        state.start_lead()
    if f not in state.lead:
        return f"Unknown field '{f}'. Please provide one of: name, company, email, role, use_case, team_size, timeline."
    # simple email validation for email field
    if f == "email":
        if not re.match(r"[^@]+@[^@]+\.[^@]+", v):
            return "That doesn't look like a valid email. Could you provide an email address (e.g., name@company.com)?"
    state.set_field(f, v)
    # confirm
    confirmation = f"Noted {f}: {v}."
    if state.next_field:
        # ask next
        prompts = {
            "name": "May I have your full name?",
            "company": "Which company are you with?",
            "email": "What's the best email to reach you?",
            "role": "What's your role there?",
            "use_case": "What's the main use case you have in mind?",
            "team_size": "How large is your team? (e.g., 1-5, 6-20, 21-100)",
            "timeline": "What's your timeline to start? (now / soon / later)"
        }
        return f"{confirmation} {prompts.get(state.next_field,'Anything else?')}"
    else:
        # all fields captured
        filename = state.finish()
        summary = summarize_lead(state.lead)
        return f"{confirmation} All set — saved lead. {summary} (File saved: {filename})"

@function_tool
async def finish_lead(ctx: RunContext[SDRState]) -> str:
    """
    Finish the lead capture and return a verbal summary.
    """
    state: SDRState = ctx.userdata
    if not state.lead:
        return "No lead information found. If you'd like, I can capture a lead now."
    filename = state.finish()
    summary = summarize_lead(state.lead)
    return f"Thanks — I saved the lead. {summary} File: {filename}"

# ------------------------------
# Utility: create a short summary string for the lead
# ------------------------------
def summarize_lead(lead: dict) -> str:
    if not lead:
        return "No lead data."
    name = lead.get("name") or "(unknown)"
    comp = lead.get("company") or "(unknown)"
    role = lead.get("role") or "(unknown)"
    use_case = lead.get("use_case") or "(not specified)"
    team = lead.get("team_size") or "?"
    timeline = lead.get("timeline") or "(not specified)"
    return f"Lead summary — {name} from {comp}, {role}. Use case: {use_case}. Team size: {team}. Timeline: {timeline}."

# ------------------------------
# SDR Agent behavior / instructions
# ------------------------------
class SDRAgent(Agent):
    def __init__(self):
        company_name = COMPANY_INFO.get("name", "Our Company")
        faqlist = ", ".join([f"{f['id']}" for f in FAQ_LIST])
        super().__init__(
            instructions=f"""
You are an SDR (Sales Development Representative) named 'Asha' representing {company_name}.
Your job:
- Greet visitors warmly and ask what brought them here.
- Ask what they are working on and keep the conversation focused on understanding their needs.
- Use only the provided FAQ tool (`answer_faq`) to answer factual questions about product, pricing, free tier, and who the product is for.
- Do NOT invent product/pricing details not present in the FAQ. If you lack info, say you'll connect to a specialist.
- Offer to capture lead details and use `start_lead_capture` and `collect_lead_field` tools to save lead data.
- When the user says 'that's all' or requests follow-up, use `finish_lead` to save and provide a short summary.
Available FAQ entries: {faqlist}
""",
            tools=[select_company, answer_faq, start_lead_capture, collect_lead_field, finish_lead]
        )

# ------------------------------
# Entry point for LiveKit worker
# ------------------------------
def prewarm(proc: JobProcess):
    # load VAD model once per process (example)
    proc.userdata["vad"] = silero.VAD.load()

async def entrypoint(ctx: JobContext):
    ctx.log_context_fields = {"room": ctx.room.name}
    print("🚀 SDR Agent — Starting session")
    print(f"📣 Representing: {COMPANY_INFO.get('name')}")
    print(f"📚 Loaded {len(FAQ_LIST)} FAQ items")

    # initialize SDR state for this session
    userdata = SDRState()

    # create AgentSession (adjust plugins/params as in your environment)
    session = AgentSession(
        stt=deepgram.STT(model="nova-3"),
        llm=google.LLM(model="gemini-2.5-flash"),  # not required for FAQ answers but okay to have
        tts=murf.TTS(voice="en-US-matthew", style="Conversational", text_pacing=True),
        turn_detection=MultilingualModel(),
        vad=ctx.proc.userdata.get("vad"),
        userdata=userdata,
    )

    # store session so tools can access it if needed
    userdata.agent_session = session

    # start agent session
    await session.start(
        agent=SDRAgent(),
        room=ctx.room,
        room_input_options=RoomInputOptions(noise_cancellation=noise_cancellation.BVC()),
    )

    await ctx.connect()

if __name__ == "__main__":
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint, prewarm_fnc=prewarm))
