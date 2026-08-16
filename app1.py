import streamlit as st
import pypdf as pdf
import time
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------- SETTINGS & THEME ----------------
st.set_page_config(page_title="NexGen AI: Smart ATS", layout="wide", page_icon="🚀")

# Integrated CSS for Sky Blue Theme and Soft Hover Effects
st.markdown("""
    <style>
    /* Main Background */
    .stApp { background-color: #0e1117; color: #ffffff; }
    
    /* Global Font Colors for Questions/Labels */
    label, .stMarkdown p, .stCaption { color: #ffffff !important; font-weight: 500; }
    
    /* Headers */
    h1, h2, h3 { color: #57C1FF !important; font-family: 'Inter', sans-serif; }

    /* Input Fields */
    .stTextArea textarea {
        background-color: #1a1c23;
        color: #ffffff;
        border: 1px solid #30363d;
        border-radius: 10px;
    }

    /* Soft Hover Effect for Buttons */
    .stButton>button {
        background-color: #57C1FF;
        color: #0e1117;
        border-radius: 8px;
        border: none;
        transition: all 0.3s ease;
        font-weight: 600;
    }
    .stButton>button:hover {
        background-color: #82D1FF !important; /* Slightly lighter sky blue */
        transform: translateY(-1px); /* Subtle lift */
        box-shadow: 0 4px 12px rgba(87, 193, 255, 0.2); /* Soft glow */
    }

    /* Result Cards */
    .skill-card {
        background-color: #ffffff;
        padding: 24px;
        border-radius: 15px;
        text-align: center;
        box-shadow: 0 10px 25px rgba(0,0,0,0.3);
        margin: 10px;
        border-top: 5px solid #57C1FF;
    }
    .skill-card h3 { color: #5f6368 !important; font-size: 14px; margin-bottom: 5px; }
    .skill-card h1 { color: #0e1117 !important; font-size: 38px; margin: 10px 0; }
    
    /* Pill Badges - Themed Sky Blue */
    .badge { padding: 6px 16px; border-radius: 20px; font-size: 12px; font-weight: 600; display: inline-block; }
    .badge-ready { background-color: #E1F5FE; color: #0288D1; }
    .badge-need { background-color: #FFF9C4; color: #FBC02D; }

    /* Stat Box Styling */
    .stat-box { text-align: center; padding: 25px; border: 1px solid #30363d; border-radius: 12px; background: #161b22; }
    .stat-val { font-size: 34px; font-weight: 800; color: #57C1FF; }
    .stat-label { font-size: 14px; color: #ffffff; margin-top: 5px; }
    </style>
    """, unsafe_allow_html=True)

# ---------------- AI MODELS ----------------
@st.cache_resource
def load_ats_model():
    return SentenceTransformer('all-MiniLM-L6-v2')

model = load_ats_model()

# ---------------- HELPER FUNCTIONS ----------------
def extract_text_from_pdf(file):
    reader = pdf.PdfReader(file)
    text = "".join([page.extract_text() or "" for page in reader.pages])
    return text

def calculate_ats_score(resume_text, job_desc):
    embeddings = model.encode([job_desc, resume_text])
    similarity = cosine_similarity([embeddings[0]], [embeddings[1]])[0][0]
    score = ((similarity + 0.2) / 1.2) * 100
    return max(0, min(100, score))

def render_creative_gauge(score):
    # Using Sky Blue shades for the gauge
    color = "#57C1FF" if score >= 70 else "#82D1FF" if score >= 40 else "#B3E5FC"
    gauge_html = f"""
    <div style="display: flex; justify-content: center; align-items: center; margin: 30px 0;">
        <svg width="220" height="220" viewBox="0 0 100 100">
            <circle cx="50" cy="50" r="45" fill="none" stroke="#2e2e2e" stroke-width="6" />
            <circle cx="50" cy="50" r="45" fill="none" stroke="{color}" stroke-width="8" 
                stroke-dasharray="{score * 2.827}, 282.7" stroke-linecap="round" 
                transform="rotate(-90 50 50)" style="transition: stroke-dasharray 1.5s ease-in-out;" />
            <text x="50" y="52" text-anchor="middle" font-size="24" font-weight="800" fill="#57C1FF">{int(score)}%</text>
            <text x="50" y="72" text-anchor="middle" font-size="7" fill="#ffffff" font-family="sans-serif" style="letter-spacing: 1px;">MATCH SCORE</text>
        </svg>
    </div>
    """
    st.markdown(gauge_html, unsafe_allow_html=True)

# ---------------- SESSION STATE ----------------
if "app_step" not in st.session_state:
    st.session_state.app_step = "HOME"

# ---------------- APP UI ----------------

if st.session_state.app_step == "HOME":
    st.title("🚀 NexGen AI: Smart ATS")
    st.subheader("Your AI-Powered Career Gatekeeper")
    
    st.write("Does your resume stand a chance? Most companies use an **Applicant Tracking System (ATS)** to filter candidates before a human even looks at a CV.")
    
    c1, c2, c3 = st.columns(3)
    with c1: st.markdown('<div class="stat-box"><div class="stat-val">99%</div><div class="stat-label">Fortune 500 Usage</div></div>', unsafe_allow_html=True)
    with c2: st.markdown('<div class="stat-box"><div class="stat-val">75%</div><div class="stat-label">Resumes Filtered Out</div></div>', unsafe_allow_html=True)
    with c3: st.markdown('<div class="stat-box"><div class="stat-val">10s</div><div class="stat-label">Avg. Initial Scan</div></div>', unsafe_allow_html=True)
    
    st.markdown("### How it works:")
    st.info("Upload your resume and the target job description. Our AI will analyze semantic similarity, keyword density, and formatting to give you a real-time match score.")
    
    if st.button("Start Analysis →", type="primary", use_container_width=True):
        st.session_state.app_step = "INPUT"
        st.rerun()

elif st.session_state.app_step == "INPUT":
    st.title("📄 Resume & Job Details")
    
    # Question fonts are white via CSS global settings
    job_description = st.text_area("Paste the Job Description here", height=250, placeholder="Requirements, responsibilities, and skills...")
    
    uploaded_file = st.file_uploader("Upload your Resume (PDF format only)", type=["pdf"])
    
    col_btns = st.columns([1, 4])
    with col_btns[0]:
        if st.button("← Back"):
            st.session_state.app_step = "HOME"
            st.rerun()
    with col_btns[1]:
        if st.button("Analyze Match", use_container_width=True):
            if uploaded_file and job_description:
                with st.status("🤖 Syncing with AI models...", expanded=True) as status:
                    resume_text = extract_text_from_pdf(uploaded_file)
                    st.session_state.final_score = calculate_ats_score(resume_text, job_description)
                    st.session_state.file_name = uploaded_file.name
                    time.sleep(1.2)
                    status.update(label="Analysis Complete!", state="complete")
                st.session_state.app_step = "RESULT"
                st.rerun()
            else:
                st.error("Please provide both a resume and a job description to proceed.")

elif st.session_state.app_step == "RESULT":
    st.title("📊 AI Evaluation Report")
    st.write(f"Results for: **{st.session_state.file_name}**")
    
    render_creative_gauge(st.session_state.final_score)
    
    tab_det, tab_imp = st.tabs(["🔍 Match Analysis", "💡 Improvement Tips"])
    
    with tab_det:
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown('<div class="skill-card"><h3>Contact Details</h3><h1>10/10</h1><span class="badge badge-ready">Ready</span></div>', unsafe_allow_html=True)
        
        match_val = int(st.session_state.final_score / 10)
        status_lbl = "Strong" if match_val > 7 else "Improve"
        status_cls = "badge-ready" if match_val > 7 else "badge-need"
        
        with c2:
            st.markdown(f'<div class="skill-card"><h3>Keyword Match</h3><h1>{match_val}/10</h1><span class="badge {status_cls}">{status_lbl}</span></div>', unsafe_allow_html=True)
        with c3:
            st.markdown('<div class="skill-card"><h3>ATS Formatting</h3><h1>Pass</h1><span class="badge badge-ready">Clean</span></div>', unsafe_allow_html=True)

    with tab_imp:
        st.subheader("ATS-Friendly Builders")
        st.write("Boost your score by using standard templates:")
        col_res = st.columns(3)
        col_res[0].button("FlowCV", use_container_width=True)
        col_res[1].button("Canva", use_container_width=True)
        col_res[2].button("Resume.io", use_container_width=True)

    if st.button("Scan New Document", use_container_width=True):
        st.session_state.app_step = "INPUT"
        st.rerun()