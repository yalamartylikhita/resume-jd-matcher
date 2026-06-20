import streamlit as st
import re
import pdfplumber
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Strong stopwords list
STOPWORDS = set([
    "we", "is", "are", "or", "from", "our", "any", "the", "a", "an",
    "in", "to", "of", "and", "for", "with", "on", "at", "by", "as",
    "it", "its", "be", "was", "were", "has", "have", "had", "do", "does",
    "did", "will", "would", "could", "should", "may", "might", "shall",
    "your", "their", "they", "you", "we", "us", "him", "her", "his",
    "this", "that", "these", "those", "such", "both", "each", "more",
    "also", "than", "then", "so", "if", "but", "not", "no", "nor",
    "looking", "join", "required", "requirements", "responsibilities",
    "welcome", "apply", "plus", "bonus", "prior", "various", "sources",
    "senior", "support", "assist", "simple", "good", "learn", "grow",
    "build", "work", "perform", "present", "collect", "understand",
    "expose", "familiarity", "eagerness", "insights", "freshers",
    "intern", "team", "field", "concepts", "advantage", "evaluation",
    "building", "cleaning", "collecting", "manipulation", "personal",
    "academic", "knowledge", "understanding", "experience", "skills"
])

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def extract_text_from_pdf(pdf_file):
    text = ""
    with pdfplumber.open(pdf_file) as pdf:
        for page in pdf.pages:
            text += page.extract_text() or ""
    return text

def get_keywords(text):
    cleaned = clean_text(text)
    words = cleaned.split()
    # Filter out stopwords and very short words
    keywords = set([
        w for w in words
        if w not in STOPWORDS and len(w) > 3
    ])
    return keywords

def match_score(resume_text, jd_text):
    # TF-IDF similarity
    resume_clean = clean_text(resume_text)
    jd_clean = clean_text(jd_text)
    vectorizer = TfidfVectorizer(stop_words='english', ngram_range=(1, 2))
    tfidf_matrix = vectorizer.fit_transform([resume_clean, jd_clean])
    tfidf_score = cosine_similarity(
        tfidf_matrix[0:1], tfidf_matrix[1:2]
    )[0][0] * 100

    # Keyword match
    jd_keywords = get_keywords(jd_text)
    resume_keywords = get_keywords(resume_text)
    matched = resume_keywords.intersection(jd_keywords)
    missing = jd_keywords - resume_keywords

    if len(jd_keywords) > 0:
        keyword_score = (len(matched) / len(jd_keywords)) * 100
    else:
        keyword_score = 0

    # Final score — 40% TF-IDF + 60% keyword match
    final_score = round((tfidf_score * 0.4) + (keyword_score * 0.6), 2)

    return final_score, list(matched), list(missing)

# --- Streamlit UI ---
st.set_page_config(page_title="Resume Match Scorer", page_icon="📄")
st.title("📄 Resume–JD Match Scorer")
st.write("Upload your resume and paste any job description — works for any role!")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Upload Resume (PDF)")
    pdf_file = st.file_uploader("Upload your resume", type=["pdf"])

with col2:
    st.subheader("Job Description")
    jd = st.text_area("Paste the job description here", height=250)

if st.button("Analyse Match"):
    if pdf_file and jd:
        resume_text = extract_text_from_pdf(pdf_file)

        if not resume_text.strip():
            st.error("Could not extract text from PDF. Please try another file.")
        else:
            score, matched, missing = match_score(resume_text, jd)

            st.markdown("---")

            if score >= 70:
                st.success(f"✅ Match Score: {score}% — Strong Match!")
            elif score >= 40:
                st.warning(f"⚠️ Match Score: {score}% — Average Match")
            else:
                st.error(f"❌ Match Score: {score}% — Poor Match")

            st.progress(int(score))

            col3, col4 = st.columns(2)
            with col3:
                st.subheader("✅ Matched Keywords")
                if matched:
                    for kw in matched:
                        st.markdown(f"🟢 {kw}")
                else:
                    st.write("None")
            with col4:
                st.subheader("❌ Missing Keywords")
                if missing:
                    for kw in missing:
                        st.markdown(f"🔴 {kw}")
                else:
                    st.write("None")
    else:
        st.error("Please upload your resume and paste the job description!")