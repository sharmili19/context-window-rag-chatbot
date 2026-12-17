"""Dark theme CSS. Every text/background pair below is chosen for WCAG AA contrast (4.5:1+)."""

CSS = """
<style>
:root {
  --bg: #0B1020; --sidebar: #111827; --chat: #0F172A; --accent: #6366F1; --accent-strong: #4F46E5;
  --cyan: #06B6D4; --user: #24324A; --ai: #172033; --text: #F8FAFC; --muted: #CBD5E1;
  --subtle: #94A3B8; --line: #334155; --field: #1E293B;
}
html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] { background: var(--chat); color: var(--text); }
[data-testid="stHeader"] { background: rgba(15,23,42,.9); }
.block-container { max-width: 62rem; padding-top: 2rem; padding-bottom: 7rem; }
.stApp, .stApp p, .stApp li, .stApp span, .stApp label, .stApp div, .stApp td, .stApp th { color: var(--text); }
.stApp [data-testid="stCaptionContainer"], .stApp small, .stApp .stCaption { color: var(--muted) !important; }
.stApp h1, .stApp h2, .stApp h3, .stApp h4 { color: var(--text); letter-spacing: -.01em; }
.stApp a { color: #67E8F9 !important; text-underline-offset: 2px; }
.stApp hr { border-color: var(--line); }
section[data-testid="stSidebar"], section[data-testid="stSidebar"] > div { background: var(--sidebar); border-right: 1px solid var(--line); }
section[data-testid="stSidebar"] .block-container { padding-top: 1.2rem; }

/* Brand */
.brand { display:flex; align-items:center; gap:.65rem; margin: 0 0 1rem 0; }
.brand-logo { width:34px; height:34px; border-radius:10px; background: linear-gradient(135deg,var(--accent),var(--cyan));
  display:flex; align-items:center; justify-content:center; font-weight:800; color:#fff; font-size:1rem; }
.brand-name { font-weight:700; font-size:1.05rem; color:var(--text); line-height:1.1; }
.brand-sub { font-size:.74rem; color:var(--muted); }

/* Buttons */
.stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] > button {
  background: var(--field); color: var(--text); border: 1px solid var(--line); border-radius: 10px; transition: border-color .15s, background .15s; }
.stButton > button:hover, .stDownloadButton > button:hover { border-color: var(--accent); background: #273449; color: var(--text); }
.stButton > button:focus-visible { outline: 2px solid var(--cyan); outline-offset: 2px; }
.stButton > button[kind="primary"], [data-testid="stFormSubmitButton"] > button[kind="primary"] { background: var(--accent-strong); border-color: var(--accent-strong); color:#fff; font-weight:600; }
.stButton > button[kind="primary"]:hover { background: var(--accent); border-color: var(--accent); color:#fff; }
.stButton > button:disabled { color: var(--subtle); opacity:.7; }

/* Inputs */
.stTextInput input, .stTextArea textarea, .stNumberInput input, [data-baseweb="select"] > div {
  background: var(--field) !important; color: var(--text) !important; border-color: var(--line) !important; border-radius: 10px; }
.stTextInput input::placeholder, .stTextArea textarea::placeholder { color: var(--subtle) !important; opacity: 1; }
[data-baseweb="popover"] li, [data-baseweb="menu"] { background: var(--field); color: var(--text); }
[data-testid="stChatInput"] { background: var(--ai); border: 1px solid var(--line); border-radius: 16px; }
[data-testid="stChatInput"] textarea { color: var(--text) !important; background: transparent !important; }
[data-testid="stChatInput"] textarea::placeholder { color: var(--subtle) !important; opacity: 1; }
[data-testid="stChatInput"] button { color: var(--muted); }
[data-testid="stChatInput"] button:not(:disabled) { color: #fff; background: var(--accent-strong); }
[data-testid="stBottom"], [data-testid="stBottomBlockContainer"] { background: var(--chat); }
[data-testid="stFileUploader"] section { background: var(--field); border: 1px dashed #475569; border-radius: 12px; }
[data-testid="stFileUploader"] section * { color: var(--muted) !important; }
[data-testid="stFileUploader"] button { color: var(--text) !important; }

/* Chat bubbles */
div[data-testid="stChatMessage"] { border: 1px solid var(--line); border-radius: 16px; padding: .85rem 1.05rem; margin-bottom: .75rem; background: var(--ai); }
div[data-testid="stChatMessage"]:has(.msg-user) { background: var(--user); border-color: #3B4C68; }
div[data-testid="stChatMessage"] p, div[data-testid="stChatMessage"] li { line-height: 1.62; font-size: 1rem; }
div[data-testid="stChatMessage"] code { background: #0B1220; color: #E2E8F0; border-radius: 6px; padding: .08rem .35rem; }
div[data-testid="stChatMessage"] pre code { padding: 0; }
div[data-testid="stChatMessage"] table { border-collapse: collapse; }
div[data-testid="stChatMessage"] th, div[data-testid="stChatMessage"] td { border: 1px solid var(--line); padding: .4rem .65rem; }
div[data-testid="stChatMessage"] th { background: #1E293B; }

/* Sources, chips, notes */
.src-chip { display:inline-block; background:#1E293B; border:1px solid var(--line); color:var(--text); border-radius:999px; padding:.15rem .65rem; margin:.15rem .3rem .15rem 0; font-size:.8rem; }
.src-chip b { color: #A5B4FC; }
.route-note { color: var(--muted); font-size: .8rem; margin-bottom: .4rem; }
.hero { border:1px solid var(--line); border-radius:18px; padding:1.6rem 1.6rem 1.3rem; background: linear-gradient(135deg,#172033 0%,#131C30 100%); margin-bottom:1.1rem; }
.hero h1 { font-size:1.7rem; margin:0 0 .35rem 0; }
.hero p { color: var(--muted); margin:0; max-width: 46rem; }
.status-ok { color:#6EE7B7; } .status-bad { color:#FCA5A5; }
[data-testid="stExpander"] { border:1px solid var(--line); border-radius:12px; background: var(--sidebar); }
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary * { color: var(--text) !important; }
[data-testid="stAlert"] { border-radius: 12px; }
[data-testid="stImage"] img { border-radius: 12px; border: 1px solid var(--line); aspect-ratio: 4/3; object-fit: cover; }
[data-testid="stMetricValue"] { color: var(--text); } [data-testid="stMetricLabel"] * { color: var(--muted) !important; }

@media (max-width: 720px) {
  .block-container { padding-left: .8rem; padding-right: .8rem; }
  .hero { padding: 1.1rem; } .hero h1 { font-size: 1.35rem; }
  div[data-testid="stChatMessage"] { padding: .7rem .75rem; }
}
@media (prefers-reduced-motion: reduce) { * { transition: none !important; animation: none !important; } }
</style>
"""
