import streamlit as st
import os
import tempfile
import html

st.set_page_config(page_title="TalentLens", page_icon="🎯", layout="wide")

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
    html, body, [class*="css"], .stMarkdown, p, div, span, label {
        font-family: 'Plus Jakarta Sans', sans-serif !important;
    }
    html { font-size: 22px; }
    .stApp { background: #FBF7F0; }
    .block-container { padding-top: 2rem; max-width: 1280px; }

    .stTextArea label, .stSelectbox label, .stSlider label {
        font-size: 1.15rem !important; font-weight: 700 !important; color: #1F1B16 !important;
    }
    .stTextArea textarea { font-size: 1.05rem !important; line-height: 1.5; }

    .hero {
        background: linear-gradient(135deg, #FFFFFF 0%, #FDF3E7 100%);
        border: 1px solid #EAD9C2; border-radius: 22px;
        padding: 2.2rem 2.6rem; margin-bottom: 1.8rem;
        box-shadow: 0 8px 30px rgba(194,65,12,0.06);
    }
    .hero-title { font-size: 3.2rem; font-weight: 800; color: #1F1B16; letter-spacing: -1px; margin: 0; }
    .hero-title span { color: #C2410C; }
    .hero-sub { font-size: 1.25rem; color: #8A7E6E; margin-top: 0.5rem; font-weight: 600; }

    .section-label {
        font-size: 1.05rem; font-weight: 800; text-transform: uppercase;
        letter-spacing: 1.5px; color: #B08968; margin: 1.8rem 0 0.8rem 0;
    }
    .stat-card {
        background: #FFFFFF; border: 1px solid #EEE2D0; border-radius: 18px;
        padding: 1.6rem; text-align: center; box-shadow: 0 4px 18px rgba(120,90,50,0.05);
    }
    .stat-num { font-size: 3rem; font-weight: 800; line-height: 1; }
    .stat-label {
        font-size: 0.9rem; font-weight: 700; text-transform: uppercase;
        letter-spacing: 1px; color: #A8967E; margin-top: 0.6rem;
    }
    .cand-card {
        background: #FFFFFF; border: 1px solid #EEE2D0; border-radius: 20px;
        padding: 1.8rem 2rem 1rem 2rem; margin-bottom: 0.4rem;
        box-shadow: 0 4px 20px rgba(120,90,50,0.06);
    }
    .cand-header { display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 0.8rem; }
    .cand-left { display: flex; align-items: center; gap: 1rem; }
    .rank-pill { background: #C2410C; color: #fff; font-weight: 800; font-size: 1.1rem; border-radius: 12px; padding: 0.4rem 0.9rem; }
    .cand-name { font-size: 1.8rem; font-weight: 800; color: #1F1B16; }
    .big-score { font-size: 2.8rem; font-weight: 800; color: #C2410C; }
    .score-slash { font-size: 1.3rem; color:#A8967E; font-weight:700; }
    .badge { display: inline-block; padding: 0.5rem 1.3rem; border-radius: 30px; font-weight: 700; font-size: 1.05rem; margin-right: 0.6rem; }
    .b-pass { background: #E7F4EC; color: #1B7A45; border: 1px solid #B5E0C5; }
    .b-fail { background: #FBE9E7; color: #C0392B; border: 1px solid #F0C4BE; }
    .b-hi   { background: #E8F0FB; color: #1F5FA8; border: 1px solid #C0D8F2; }
    .b-lo   { background: #FBF3E0; color: #B07908; border: 1px solid #F0DFB0; }
    .insight { font-style: italic; color:#6B5F50; font-size:1.2rem; line-height:1.6; margin: 1rem 0; }
    .rf-line { font-size:1.15rem; color:#6B5F50; margin-top:0.6rem; font-weight:600; }
    .sub-label { font-size: 0.95rem; font-weight: 800; text-transform: uppercase; letter-spacing: 1.2px; color: #B08968; margin: 1.2rem 0 0.5rem 0; }
    .dim-box { background: #FCF8F2; border: 1px solid #EEE2D0; border-radius: 14px; padding: 1.3rem 1rem; text-align: center; }
    .dim-num { font-size: 2.6rem; font-weight: 800; line-height: 1; }
    .dim-name { font-size: 0.9rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.8px; color: #A8967E; margin-top: 0.4rem; }
    .bar-track { background:#EEE2D0; border-radius:6px; height:9px; margin-top:0.8rem; overflow:hidden; }
    .bar-fill { height:100%; border-radius:6px; }
    .chip { display:inline-block; padding:0.45rem 1.1rem; margin:0.25rem; border-radius:22px; font-size:1.05rem; font-weight:600; background:#EAF4EE; color:#1B7A45; border:1px solid #C5E3D1; }
    .chip-miss { background:#FBEAE7; color:#C0392B; border:1px solid #F0CCC6; }
    .stButton button[kind="primary"] { background:#C2410C; font-size:1.2rem; font-weight:700; padding:0.85rem 2.6rem; border-radius:12px; border:none; color:#fff; }
    .stButton button[kind="primary"]:hover { background:#9A3412; }
    .stDownloadButton button { font-size:1.05rem !important; font-weight:600 !important; }

    [data-testid="stSpinner"] { min-height: 3.5rem; padding: 0.5rem 0; }
    [data-testid="stSpinner"] p { font-size: 1.05rem !important; line-height: 2 !important; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Warming up the ML pipeline")
def load_pipeline():
    from src.parser import parse_resume
    from src.extractor import extract_candidate_info
    from src.matcher import match_resume_to_job
    from src.scorer import score_candidate, ROLE_WEIGHTS, SHORTLIST_THRESHOLD
    from src.explainer import explain_semantic_decision
    from src.feedback import generate_feedback_report, format_report_text
    return locals()


pipe = load_pipeline()

st.markdown('<div class="hero"><div class="hero-title">Talent<span>Lens</span></div><div class="hero-sub">Semantic resume screening · multi-dimensional scoring · explainable decisions</div></div>', unsafe_allow_html=True)

st.markdown('<div class="section-label">Job Description</div>', unsafe_allow_html=True)
jc1, jc2 = st.columns(2)
with jc1:
    required_skills = st.text_area("Required skills (comma-separated)",
        "Python, Machine Learning, NLP, TensorFlow, scikit-learn, deep learning", height=90)
    experience_req = st.text_area("Experience requirements",
        "2+ years of experience in machine learning or data science", height=80)
with jc2:
    education_req = st.text_area("Education requirements",
        "Bachelor's degree in Computer Science or related field", height=90)
    responsibilities = st.text_area("Responsibilities",
        "Build ML models, develop NLP pipelines, deploy models to production", height=80)

cfg1, cfg2, cfg3 = st.columns([2, 2, 1])
with cfg1:
    role_type = st.selectbox("Weight profile", list(pipe["ROLE_WEIGHTS"].keys()))
with cfg2:
    threshold = st.slider("Shortlist threshold", 0, 100, int(pipe["SHORTLIST_THRESHOLD"]))
with cfg3:
    st.write("")
    st.write("")
    show_rf = st.toggle("RF baseline")

job_description = {
    "required_skills": required_skills,
    "experience_requirements": experience_req,
    "education_requirements": education_req,
    "responsibilities": responsibilities,
    "full_text": " ".join([required_skills, experience_req, education_req, responsibilities])
}

if show_rf:
    from src.classifier import predict_resume

st.markdown('<div class="section-label">Upload Resumes</div>', unsafe_allow_html=True)
uploaded_files = st.file_uploader("Drop PDFs", type=["pdf"],
                                  accept_multiple_files=True, label_visibility="collapsed")
screen_clicked = st.button("Screen Candidates", type="primary", disabled=not uploaded_files)

if uploaded_files and screen_clicked:
    results = []
    progress = st.progress(0, text="Processing...")
    for i, uploaded in enumerate(uploaded_files):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded.read())
            tmp_path = tmp.name
        try:
            parsed = pipe["parse_resume"](tmp_path)
            ci = pipe["extract_candidate_info"](parsed["raw_text"])
            ms = pipe["match_resume_to_job"](ci, job_description)
            sc = pipe["score_candidate"](ci, ms, role_type=role_type, threshold=float(threshold))
            ex = pipe["explain_semantic_decision"](sc)
            rep = pipe["generate_feedback_report"](sc, ex, ci, job_description)
            row = {"scored": sc, "explanation": ex, "report": rep, "file_name": uploaded.name}
            if show_rf:
                try:
                    row["rf"] = predict_resume(parsed["raw_text"])
                except FileNotFoundError:
                    row["rf"] = None
            results.append(row)
        except Exception as e:
            st.error(f"Failed on {uploaded.name}: {e}")
        finally:
            os.unlink(tmp_path)
        progress.progress((i + 1) / len(uploaded_files))
    progress.empty()
    results.sort(key=lambda r: r["scored"]["final_score"], reverse=True)
    st.session_state["results"] = results

if "results" in st.session_state:
    results = st.session_state["results"]
    shortlisted = sum(1 for r in results if r["scored"]["is_shortlisted"])

    st.markdown('<div class="section-label">Summary</div>', unsafe_allow_html=True)
    s1, s2, s3 = st.columns(3)
    s1.markdown(f'<div class="stat-card"><div class="stat-num" style="color:#1F1B16">{len(results)}</div><div class="stat-label">Screened</div></div>', unsafe_allow_html=True)
    s2.markdown(f'<div class="stat-card"><div class="stat-num" style="color:#1B7A45">{shortlisted}</div><div class="stat-label">Shortlisted</div></div>', unsafe_allow_html=True)
    s3.markdown(f'<div class="stat-card"><div class="stat-num" style="color:#C0392B">{len(results)-shortlisted}</div><div class="stat-label">Rejected</div></div>', unsafe_allow_html=True)

    st.markdown('<div class="section-label">Ranked Candidates</div>', unsafe_allow_html=True)

    for rank, r in enumerate(results, 1):
        s = r["scored"]
        name = html.escape(s["name"])
        pass_badge = '<span class="badge b-pass">✓ Shortlisted</span>' if s["is_shortlisted"] else '<span class="badge b-fail">✗ Rejected</span>'
        conf_badge = f'<span class="badge b-{"hi" if s["confidence"]=="High" else "lo"}">{s["confidence"]} confidence</span>'
        insight = html.escape(r["explanation"]["summary"])

        header = f'<div class="cand-card"><div class="cand-header"><div class="cand-left"><span class="rank-pill">#{rank}</span><span class="cand-name">{name}</span></div><div><span class="big-score">{s["final_score"]}</span><span class="score-slash">/100</span></div></div>'
        st.markdown(header, unsafe_allow_html=True)
        st.markdown(f'<div>{pass_badge}{conf_badge}</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="insight">{insight}</div>', unsafe_allow_html=True)

        if r.get("rf"):
            rf = r["rf"]
            col = "#1B7A45" if rf["prediction"] == "Shortlisted" else "#C0392B"
            st.markdown(f'<div class="rf-line">TF-IDF baseline verdict: <b style="color:{col}">{rf["prediction"]}</b> (p={rf["probability"]})</div>', unsafe_allow_html=True)

        st.markdown('<div class="sub-label">Dimension Breakdown</div>', unsafe_allow_html=True)
        dcols = st.columns(4)
        for dcol, (dim, sv) in zip(dcols, s["dimension_scores"].items()):
            c = "#1B7A45" if sv >= 75 else "#B07908" if sv >= 50 else "#C0392B"
            dcol.markdown(f'<div class="dim-box"><div class="dim-num" style="color:{c}">{sv:.0f}</div><div class="dim-name">{dim}</div><div class="bar-track"><div class="bar-fill" style="width:{min(sv,100)}%;background:{c}"></div></div></div>', unsafe_allow_html=True)

        st.markdown('<div class="sub-label">Skills Analysis</div>', unsafe_allow_html=True)
        chips = "".join(f'<span class="chip">✓ {html.escape(x)}</span>' for x in r["report"]["skills_matched"])
        chips += "".join(f'<span class="chip chip-miss">✗ {html.escape(x)}</span>' for x in r["report"]["skills_missing"])
        st.markdown(chips or "—", unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

        st.download_button("📥 Download feedback report",
            pipe["format_report_text"](r["report"]),
            file_name=f"feedback_{s['name'].replace(' ','_')}.txt",
            key=f"dl_{r['file_name']}_{rank}")
        st.write("")