"""Heart Risk Check - hardened, animated black-and-red Streamlit app (educational demo only)."""
from __future__ import annotations

import hashlib
import hmac
import html
import io
import json
import logging
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from matplotlib.colors import LinearSegmentedColormap

log = logging.getLogger("heart_app")
BASE = Path(__file__).resolve().parent
MODEL_PATH = BASE / "heart_model.joblib"
HASH_PATH = BASE / "heart_model.sha256"
METRICS_PATH = BASE / "metrics.json"
DATA_PATH = BASE / "heart_clean.csv"

RED, GREEN, AMBER = "#FF2D3D", "#22C55E", "#F59E0B"
TRACK, TEXT, MUTED = "#2A2A2E", "#F4F4F5", "#A1A1AA"

st.set_page_config(page_title="Heart Risk Check", page_icon="❤️", layout="wide")

# --------------------------------------------------------------------------- options
CHEST_PAIN = {"ATA": "Atypical angina", "NAP": "Non-anginal pain",
              "ASY": "No symptoms (asymptomatic)", "TA": "Typical angina"}
SEX = {"M": "Male", "F": "Female"}
FBS = {0: "No (120 mg/dl or lower)", 1: "Yes (above 120 mg/dl)"}
ECG = {"Normal": "Normal", "ST": "ST-T wave abnormality", "LVH": "Left ventricular hypertrophy"}
ANGINA = {"N": "No", "Y": "Yes"}
SLOPE = {"Up": "Upsloping", "Flat": "Flat", "Down": "Downsloping"}
CHOICES = {"Sex": SEX, "ChestPainType": CHEST_PAIN, "FastingBS": FBS,
           "RestingECG": ECG, "ExerciseAngina": ANGINA, "ST_Slope": SLOPE}
RANGES = {"Age": (18, 90), "RestingBP": (80, 200), "Cholesterol": (100, 600),
          "MaxHR": (60, 210), "Oldpeak": (-2.0, 6.0)}

DEFAULTS = {"Age": 54, "Sex": "M", "ChestPainType": "ATA", "RestingBP": 130,
            "Cholesterol": 220, "CholUnknown": False, "FastingBS": 0,
            "RestingECG": "Normal", "MaxHR": 145, "ExerciseAngina": "N",
            "Oldpeak": 1.0, "ST_Slope": "Up"}
PRESETS = {
    "low": {"Age": 38, "Sex": "F", "ChestPainType": "ATA", "RestingBP": 118,
            "Cholesterol": 190, "CholUnknown": False, "FastingBS": 0,
            "RestingECG": "Normal", "MaxHR": 170, "ExerciseAngina": "N",
            "Oldpeak": 0.0, "ST_Slope": "Up"},
    "high": {"Age": 62, "Sex": "M", "ChestPainType": "ASY", "RestingBP": 145,
             "Cholesterol": 260, "CholUnknown": False, "FastingBS": 1,
             "RestingECG": "ST", "MaxHR": 110, "ExerciseAngina": "Y",
             "Oldpeak": 2.5, "ST_Slope": "Flat"},
}

# --------------------------------------------------------------------------- styling
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,700&family=Manrope:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stApp { font-family: 'Manrope', system-ui, sans-serif; }

/* base: black with a faint red glow, even if config.toml is not picked up */
.stApp { background: radial-gradient(900px 520px at 100% -8%, rgba(255,45,61,.14), transparent 62%), #0A0A0B;
         color: #F4F4F5; }
[data-testid="stHeader"] { background: transparent; }
.stAppDeployButton, [data-testid="stToolbar"], #MainMenu, footer { display: none !important; }
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp p, .stApp label, .stApp li,
.stApp [data-testid="stMarkdownContainer"] { color: #F4F4F5; }
.stApp [data-testid="stCaptionContainer"] { color: #A1A1AA; }
.block-container { padding-top: 1.6rem; max-width: 1180px; }

/* hero */
.hero { position: relative; overflow: hidden; border-radius: 22px; padding: 2.7rem 2.8rem 3.2rem;
        margin-bottom: 1.5rem; border: 1px solid #3A1218;
        background: radial-gradient(110% 170% at 100% 0%, #6B0F1A 0%, #1A0A0D 52%, #0A0A0B 100%);
        box-shadow: 0 24px 60px -28px rgba(255,45,61,.55); }
.hero-text { position: relative; z-index: 2; max-width: 34rem; }
.hero h1 { font-family: 'Fraunces', Georgia, serif; font-size: 2.9rem; line-height: 1.08;
           margin: 0 0 .7rem; color: #fff; }
.hero p { margin: 0; font-size: 1.05rem; line-height: 1.6; color: #E4C9CD; }
.hero .ecg { position: absolute; left: 0; bottom: 8%; width: 100%; height: 32%; opacity: .6; z-index: 1; }
.hero .ecg path { fill: none; stroke: #FF2D3D; stroke-width: 2.5; stroke-linecap: round;
                  stroke-linejoin: round; vector-effect: non-scaling-stroke;
                  stroke-dasharray: 1; stroke-dashoffset: 1;
                  filter: drop-shadow(0 0 6px #FF2D3D); animation: scan 4.5s linear infinite; }
@keyframes scan { 0% { stroke-dashoffset: 1; } 55% { stroke-dashoffset: 0; } 100% { stroke-dashoffset: -1; } }

/* project sticker */
.sticker { position: absolute; top: 1.1rem; right: 2.2rem; width: 160px; z-index: 3;
           transform: rotate(9deg); filter: drop-shadow(0 12px 18px rgba(0,0,0,.65));
           animation: bob 5s ease-in-out infinite; }
.sticker svg { width: 100%; height: auto; display: block; }
.sticker .ring { transform-origin: 100px 100px; animation: spin 24s linear infinite; }
.sticker .beat { transform-box: fill-box; transform-origin: center; animation: beat 1.4s ease-in-out infinite; }
@keyframes bob { 0%, 100% { transform: rotate(9deg) translateY(0); } 50% { transform: rotate(5deg) translateY(-7px); } }
@keyframes spin { to { transform: rotate(360deg); } }
@keyframes beat { 0%, 56%, 100% { transform: scale(1); } 14% { transform: scale(1.16); }
                  28% { transform: scale(1); } 42% { transform: scale(1.1); } }

/* result */
.result { background: #141416; border: 1px solid #2A2A2E; border-radius: 18px; padding: 1.5rem 1.4rem 1.3rem;
          text-align: center; animation: rise .6s ease-out both; }
@keyframes rise { from { opacity: 0; transform: translateY(12px); } }
.result svg { width: 100%; max-width: 330px; }
.arc { animation: fillarc 1.5s cubic-bezier(.2,.8,.2,1) both; }
@keyframes fillarc { from { stroke-dasharray: 0 282.74; } }
.g-num { font-family: 'Fraunces', Georgia, serif; font-size: 34px; font-weight: 700; fill: #F4F4F5; }
.g-lab { font-size: 11px; fill: #A1A1AA; }
.band { display: inline-block; padding: .35rem 1rem; border-radius: 999px; color: #fff; font-weight: 800; margin-top: .4rem; }
.band.high { animation: glow 1.6s ease-in-out infinite; }
@keyframes glow { 0%, 100% { box-shadow: 0 0 0 0 rgba(255,45,61,.6); } 50% { box-shadow: 0 0 0 12px rgba(255,45,61,0); } }
.advice { color: #C4C4CC; line-height: 1.6; margin: .9rem 0 0; }
.note { font-size: .82rem; color: #A1A1AA; margin-top: .8rem; }
.empty { border: 2px dashed #3A3A40; border-radius: 18px; padding: 2.4rem 1.4rem; text-align: center; color: #A1A1AA; }
.empty b { color: #F4F4F5; font-size: 1.1rem; }
.empty .pulse { font-size: 2.6rem; color: #FF2D3D; display: inline-block; animation: beat 1.4s ease-in-out infinite; }

/* widgets */
[data-testid="stForm"] { background: #101012; border: 1px solid #2A2A2E; border-radius: 18px; }
[data-testid="stMetric"] { background: #141416; border: 1px solid #2A2A2E; border-radius: 14px;
                           padding: .9rem 1rem; transition: border-color .25s, transform .25s; }
[data-testid="stMetric"]:hover { border-color: #FF2D3D; transform: translateY(-2px); }
[data-testid="stMetricValue"] { font-family: 'Fraunces', Georgia, serif; }
.stFormSubmitButton > button { background: #FF2D3D; color: #fff; border: 0; font-weight: 800;
                               padding: .65rem 1.6rem; transition: box-shadow .25s, transform .15s; }
.stFormSubmitButton > button:hover { box-shadow: 0 0 22px rgba(255,45,61,.65); transform: translateY(-1px); color: #fff; }
.stButton > button { background: #141416; color: #F4F4F5; border: 1px solid #2A2A2E; transition: border-color .2s, color .2s; }
.stButton > button:hover { border-color: #FF2D3D; color: #FF6B76; }
.stButton > button:focus-visible, .stFormSubmitButton > button:focus-visible { outline: 3px solid #FF6B76; outline-offset: 2px; }
.stTabs [data-baseweb="tab"] { font-weight: 700; padding: .6rem 1.1rem; }

@media (max-width: 760px) {
  .hero { padding: 1.6rem 1.4rem 2.6rem; } .hero h1 { font-size: 2.1rem; padding-right: 6rem; }
  .sticker { width: 96px; right: .8rem; top: .8rem; }
}
@media (prefers-reduced-motion: reduce) {
  .hero .ecg path { animation: none; stroke-dashoffset: 0; }
  .sticker, .sticker .ring, .sticker .beat, .arc, .band.high, .empty .pulse, .result { animation: none; }
}
</style>
"""

ECG_PATH = ("M0 50 L120 50 L140 50 L150 30 L160 70 L170 8 L185 92 L200 50 L300 50 "
            "L330 50 L340 34 L350 66 L360 14 L375 86 L390 50 L470 50 L490 50 "
            "L500 36 L510 64 L520 20 L532 80 L545 50 L600 50")

STICKER = """
<div class="sticker" role="img" aria-label="Lab 16 heart risk project sticker">
<svg viewBox="0 0 200 200">
<defs><radialGradient id="stk" cx=".3" cy=".25" r=".95">
<stop offset="0" stop-color="#FF4A57"/><stop offset="1" stop-color="#8E0D1A"/></radialGradient>
<path id="stkring" d="M28 100 a72 72 0 1 1 144 0 a72 72 0 1 1 -144 0"/></defs>
<circle cx="100" cy="100" r="97" fill="#fff"/>
<circle cx="100" cy="100" r="91" fill="url(#stk)"/>
<ellipse cx="72" cy="46" rx="44" ry="16" fill="#fff" opacity=".13" transform="rotate(-28 72 46)"/>
<g class="ring"><text font-size="12" font-weight="800" fill="#fff" textLength="446" lengthAdjust="spacing">
<textPath href="#stkring">HEART RISK CHECK • ML LAB 16 • AI SCREENING • </textPath></text></g>
<g transform="translate(69 54) scale(.62)"><g class="beat">
<path d="M50 88 C10 60 8 30 30 22 C42 18 50 26 50 32 C50 26 58 18 70 22 C92 30 90 60 50 88 Z" fill="#fff"/>
<path d="M14 52 L34 52 L42 40 L50 68 L58 32 L66 52 L86 52" fill="none" stroke="#E11D2E"
stroke-width="4.5" stroke-linecap="round" stroke-linejoin="round"/></g></g>
<g transform="rotate(-6 100 140)"><rect x="60" y="128" width="80" height="26" rx="7" fill="#0A0A0B"
stroke="#fff" stroke-width="2.5"/>
<text x="100" y="146" text-anchor="middle" font-size="14" font-weight="800" fill="#fff"
letter-spacing="1.5">LAB 16</text></g>
</svg></div>
"""


def _html(markup: str) -> str:
    """Collapse indentation so Markdown never turns HTML into a code block."""
    return " ".join(line.strip() for line in markup.splitlines() if line.strip())


def inject_chrome() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(_html(f"""
        <div class="hero">
          <svg class="ecg" viewBox="0 0 600 100" preserveAspectRatio="none" aria-hidden="true">
            <path pathLength="1" d="{ECG_PATH}"/></svg>
          {STICKER}
          <div class="hero-text">
            <h1>Heart risk check</h1>
            <p>Answer 11 short questions and get an instant, explainable estimate.
               Nothing you enter is saved.</p>
          </div>
        </div>"""), unsafe_allow_html=True)


# --------------------------------------------------------------------------- security
def _secret(name: str):
    try:
        return st.secrets.get(name)
    except Exception:  # no secrets file configured
        return None


def require_login() -> None:
    """Optional access gate. Active only when APP_PASSWORD is set in st.secrets."""
    password = _secret("APP_PASSWORD")
    if not password or st.session_state.get("authed"):
        return
    st.subheader("Enter your access code")
    with st.form("login"):
        entered = st.text_input("Access code", type="password")
        go = st.form_submit_button("Unlock", type="primary")
    if go:
        now = time.time()
        if now < st.session_state.get("locked_until", 0):
            st.error("Too many attempts. Wait a minute, then try again.")
        elif hmac.compare_digest(entered.encode(), str(password).encode()):
            st.session_state.update(authed=True, fails=0)
            st.rerun()
        else:
            fails = st.session_state.get("fails", 0) + 1
            st.session_state["fails"] = fails
            if fails >= 5:
                st.session_state.update(locked_until=now + 60, fails=0)
            time.sleep(1)  # slow down guessing
            st.error("That code isn't right. Check it and try again.")
    st.stop()


def _expected_hash() -> str | None:
    pinned = _secret("MODEL_SHA256")  # strongest: pinned outside the repo
    if pinned:
        return str(pinned).strip().lower()
    if HASH_PATH.is_file():
        return HASH_PATH.read_text(encoding="utf-8").strip().lower()
    return None


@st.cache_resource(show_spinner="Loading model...")
def load_model():
    """Load the model only if its bytes match the trusted SHA-256 (pickle can run code)."""
    raw = MODEL_PATH.read_bytes()
    expected = _expected_hash()
    actual = hashlib.sha256(raw).hexdigest()
    if not expected or not hmac.compare_digest(actual, expected):
        raise RuntimeError("Model integrity check failed.")
    bundle = joblib.load(io.BytesIO(raw))  # load the exact bytes that were verified
    return bundle["model"], list(bundle["feature_cols"])


@st.cache_data(show_spinner=False)
def load_metrics() -> dict:
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


def validate(values: dict) -> dict:
    """Re-check every input on the server; never trust the browser."""
    clean: dict = {}
    for key, options in CHOICES.items():
        if values[key] not in options:
            raise ValueError(f"Invalid value for {key}.")
        clean[key] = values[key]
    for key, (low, high) in RANGES.items():
        number = float(values[key])
        if not low <= number <= high:
            raise ValueError(f"{key} must be between {low} and {high}.")
        clean[key] = number
    if values["CholUnknown"]:
        clean["Cholesterol"] = float("nan")  # the model fills this in itself
    return clean


# --------------------------------------------------------------------------- UI helpers
def apply_preset(name: str) -> None:
    for key, value in PRESETS[name].items():
        st.session_state[f"in_{key}"] = value
    st.session_state.pop("result", None)


def band(p: float) -> tuple[str, str, str, str]:
    if p < 0.35:
        return ("Lower risk", GREEN, "low", "Your answers resemble patients in the dataset who did "
                "not have heart disease. This is not a clearance, so keep up regular check-ups.")
    if p < 0.65:
        return ("Moderate risk", AMBER, "mid", "Your answers sit in the middle. Consider reviewing "
                "them with a doctor, especially if you have symptoms.")
    return ("Higher risk", RED, "high", "Your answers resemble patients in the dataset who had "
            "heart disease. Please talk to a healthcare professional. This tool cannot diagnose.")


def render_result(p: float) -> None:
    p = min(max(p, 0.0), 1.0)
    name, color, cls, advice = band(p)
    arc = 282.74
    st.markdown(_html(f"""
        <div class="result">
          <svg viewBox="0 0 220 125" role="img"
               aria-label="Estimated risk {p * 100:.0f} percent, {html.escape(name)}">
            <path d="M20 110 A90 90 0 0 1 200 110" fill="none" stroke="{TRACK}"
                  stroke-width="16" stroke-linecap="round"/>
            <path class="arc" d="M20 110 A90 90 0 0 1 200 110" fill="none" stroke="{color}"
                  stroke-width="16" stroke-linecap="round" stroke-dasharray="{p * arc:.1f} {arc}"
                  style="filter: drop-shadow(0 0 6px {color});"/>
            <text x="110" y="90" text-anchor="middle" class="g-num">{p * 100:.0f}%</text>
            <text x="110" y="112" text-anchor="middle" class="g-lab">estimated risk</text>
          </svg>
          <div class="band {cls}" style="background:{color}">{html.escape(name)}</div>
          <p class="advice">{html.escape(advice)}</p>
        </div>
        <p class="note">Educational demo. Not medical advice or a diagnosis.</p>"""),
        unsafe_allow_html=True)


def dark_axes(fig, ax) -> None:
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")
    ax.tick_params(colors=MUTED)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)
    for spine in ax.spines.values():
        spine.set_visible(False)


def show_fig(fig, alt: str) -> None:
    """Render a Matplotlib figure as a transparent PNG (st.pyplot no longer accepts savefig options)."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, bbox_inches="tight", transparent=True)
    plt.close(fig)
    st.image(buf.getvalue(), caption=alt)


# --------------------------------------------------------------------------- pages
def page_check(model, feature_cols) -> None:
    for key, value in DEFAULTS.items():
        st.session_state.setdefault(f"in_{key}", value)

    left, right = st.columns([1.15, 1], gap="large")
    with left:
        st.subheader("Your details")
        b1, b2 = st.columns(2)
        b1.button("Try a lower-risk example", on_click=apply_preset, args=("low",))
        b2.button("Try a higher-risk example", on_click=apply_preset, args=("high",))

        with st.form("patient_form"):
            st.markdown("**About you**")
            c1, c2 = st.columns(2)
            c1.slider("Age (years)", *RANGES["Age"], key="in_Age")
            c2.selectbox("Sex", list(SEX), format_func=SEX.get, key="in_Sex")

            st.markdown("**Heart and blood tests**")
            c1, c2 = st.columns(2)
            c1.selectbox("Chest pain type", list(CHEST_PAIN),
                         format_func=CHEST_PAIN.get, key="in_ChestPainType")
            c2.selectbox("Resting ECG result", list(ECG),
                         format_func=ECG.get, key="in_RestingECG")
            c1.slider("Resting blood pressure (mm Hg)", *RANGES["RestingBP"], key="in_RestingBP")
            c2.slider("Cholesterol (mg/dl)", *RANGES["Cholesterol"], key="in_Cholesterol")
            c2.checkbox("I don't have a cholesterol result", key="in_CholUnknown")
            c1.selectbox("Fasting blood sugar above 120 mg/dl?", list(FBS),
                         format_func=FBS.get, key="in_FastingBS")

            st.markdown("**Exercise test**")
            c1, c2 = st.columns(2)
            c1.slider("Highest heart rate reached (bpm)", *RANGES["MaxHR"], key="in_MaxHR")
            c2.selectbox("Chest pain during exercise?", list(ANGINA),
                         format_func=ANGINA.get, key="in_ExerciseAngina")
            c1.slider("ST depression (Oldpeak)", *RANGES["Oldpeak"], step=0.1, key="in_Oldpeak")
            c2.selectbox("ST segment slope", list(SLOPE),
                         format_func=SLOPE.get, key="in_ST_Slope")
            submitted = st.form_submit_button("Calculate my risk", type="primary")

        if submitted:
            try:
                values = validate({k: st.session_state[f"in_{k}"] for k in DEFAULTS})
                row = pd.DataFrame([values])[feature_cols]
                proba = model.predict_proba(row)[0]
                st.session_state["result"] = float(proba[list(model.classes_).index(1)])
            except ValueError as err:
                st.error(str(err))
            except Exception:
                log.exception("Prediction failed")
                st.error("Something went wrong while calculating. Please try again.")

    with right:
        st.subheader("Your result")
        result = st.session_state.get("result")
        if result is None:
            st.markdown(_html("""
                <div class="empty"><div class="pulse">♥</div><br><b>Ready when you are</b><br>
                Fill in the form and press <i>Calculate my risk</i>.
                Your result appears here.</div>"""), unsafe_allow_html=True)
        else:
            render_result(result)
            st.caption("Next: open **How the model performs** to see how reliable this is.")


def page_performance(metrics: dict) -> None:
    st.subheader("How reliable is the model?")
    st.write(f"Scores below come from **{metrics['n_test']} patients the model never saw** "
             "during training, so they are an honest check.")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy", f"{metrics['accuracy'] * 100:.1f}%")
    m2.metric("Precision", f"{metrics['precision'] * 100:.1f}%")
    m3.metric("Recall", f"{metrics['recall'] * 100:.1f}%")
    m4.metric("5-fold CV accuracy", f"{metrics['cv_mean'] * 100:.1f}%",
              help=f"Average over 5 different splits. It varies by about "
                   f"±{metrics['cv_std'] * 100:.1f} points between splits.")
    with st.expander("What do these mean?"):
        st.markdown(
            "- **Accuracy:** how often the model is right overall.\n"
            "- **Precision:** when it says *higher risk*, how often that is correct.\n"
            "- **Recall:** of patients who really had heart disease, how many it caught. "
            "For screening, this is usually the number that matters most.\n"
            "- **Cross-validation:** the test repeated on 5 different splits, to check that "
            "the result is not a lucky one.")

    col_a, col_b = st.columns(2, gap="large")
    with col_a:
        st.markdown("**Where the model gets it right and wrong**")
        cm = metrics["confusion_matrix"]
        fig, ax = plt.subplots(figsize=(4.4, 3.8))
        ax.imshow(cm, cmap=LinearSegmentedColormap.from_list("br", ["#1C1C20", RED]))
        for i in range(2):
            for j in range(2):
                ax.text(j, i, cm[i][j], ha="center", va="center", fontsize=18,
                        fontweight="bold", color="white")
        ax.set_xticks([0, 1], ["No disease", "Disease"])
        ax.set_yticks([0, 1], ["No disease", "Disease"])
        ax.set_xlabel("Model said")
        ax.set_ylabel("Actually")
        dark_axes(fig, ax)
        fig.tight_layout()
        show_fig(fig, "Confusion matrix on the held-out test patients")
    with col_b:
        st.markdown("**What the model pays most attention to**")
        imp = pd.Series(metrics["importances"]).sort_values().tail(11)
        fig, ax = plt.subplots(figsize=(4.4, 3.8))
        ax.barh(imp.index, imp.values, color=RED)
        ax.set_xlabel("Relative importance")
        dark_axes(fig, ax)
        fig.tight_layout()
        show_fig(fig, "Relative importance of each input")


def page_data(metrics: dict, df: pd.DataFrame) -> None:
    st.subheader("About the data")
    st.write("Kaggle *Heart Failure Prediction* dataset: 11 clinical measurements per patient, "
             "and whether the patient had heart disease.")
    d1, d2, d3 = st.columns(3)
    d1.metric("Patients used", metrics["n_records"])
    d2.metric("Duplicates removed", metrics["n_duplicates_removed"])
    d3.metric("Train / test split", f"{metrics['n_train']} / {metrics['n_test']}")
    st.markdown("**Balance of outcomes**")
    counts = metrics["class_counts"]
    st.bar_chart(pd.Series({"No heart disease": counts["0"], "Heart disease": counts["1"]}),
                 color=RED)
    st.markdown("**First 25 patients**")
    st.dataframe(df.head(25), width="stretch")
    st.caption("Cholesterol and blood pressure readings of 0 in the raw file mean "
               "'not measured', so the model treats them as missing.")


def page_privacy() -> None:
    st.subheader("Privacy, safety and limits")
    st.markdown(
        "**Your data**\n"
        "- Answers are used to calculate your result in this browser session only.\n"
        "- Nothing is written to disk, logged or sent to a third party.\n\n"
        "**How the app is protected**\n"
        "- Every input is checked again on the server before it reaches the model.\n"
        "- The model file is verified against a SHA-256 fingerprint before loading, "
        "so a tampered file is refused.\n"
        "- Cross-site request protection is on, uploads are disabled and error details "
        "are hidden from visitors.\n"
        "- An optional access code (with attempt limits) can lock the whole app.\n\n"
        "**What it cannot do**\n"
        "- It is a learning project trained on one public dataset of 900-plus patients.\n"
        "- It does not diagnose, and it must not guide medical decisions. "
        "If you are worried about your heart, see a doctor.")
    if _secret("APP_PASSWORD") and st.button("Lock app"):
        st.session_state.clear()
        st.rerun()


# --------------------------------------------------------------------------- main
inject_chrome()
require_login()

try:
    MODEL, FEATURE_COLS = load_model()
    METRICS = load_metrics()
    DATA = load_data()
except FileNotFoundError:
    st.error("Model files not found. Run `python train_heart.py` first, then restart the app.")
    st.stop()
except Exception:
    log.exception("Startup failure")
    st.error("The model could not be loaded safely. Re-run `python train_heart.py`.")
    st.stop()

tab_check, tab_perf, tab_data, tab_privacy = st.tabs(
    ["Check my risk", "How the model performs", "The data", "Privacy and limits"]
)
with tab_check:
    page_check(MODEL, FEATURE_COLS)
with tab_perf:
    page_performance(METRICS)
with tab_data:
    page_data(METRICS, DATA)
with tab_privacy:
    page_privacy()