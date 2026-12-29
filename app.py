import re
import pdfplumber
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.metrics.pairwise import cosine_similarity

SHORT_FORMS = {"ml": "machine learning", "nlp": "natural language processing",
               "eda": "exploratory data analysis"}
FILLER = {"looking", "required", "requirements", "responsibilities",
          "experience", "knowledge", "understanding", "familiarity",
          "skills", "intern", "team", "join", "plus", "bonus"}


def read_pdf(file):
    with pdfplumber.open(file) as pdf:
        return " ".join(page.extract_text() or "" for page in pdf.pages)


def clean(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9+#\s]", " ", text)   # keeps C++ and C#
    for short, full in SHORT_FORMS.items():
        text = re.sub(rf"\b{short}\b", full, text)
    return [w for w in text.split()
            if w not in ENGLISH_STOP_WORDS and w not in FILLER]


def match(resume_words, jd_words):
    vectors = TfidfVectorizer(token_pattern=r"\S+").fit_transform(
        [" ".join(resume_words), " ".join(jd_words)])
    similarity = cosine_similarity(vectors[0], vectors[1])[0][0]

    matched = set(jd_words) & set(resume_words)
    missing = set(jd_words) - set(resume_words)
    coverage = len(matched) / len(set(jd_words))

    score = (0.4 * similarity + 0.6 * coverage) * 100
    return round(float(score), 2), sorted(matched), sorted(missing)


st.set_page_config(page_title="Resume Match Scorer", page_icon="📄")
st.title("📄 Resume–JD Match Scorer")

pdf_file = st.file_uploader("Upload your resume (PDF)", type=["pdf"])
jd = st.text_area("Paste the job description", height=200)

if st.button("Analyse Match"):
    if not pdf_file or not jd.strip():
        st.error("Please upload a resume and paste a job description.")
    else:
        resume_words = clean(read_pdf(pdf_file))
        jd_words = clean(jd)

        if not resume_words or not jd_words:
            st.error("Could not find enough text to compare.")
        else:
            score, matched, missing = match(resume_words, jd_words)
            st.subheader(f"Match Score: {score}%")
            st.progress(int(score))
            st.write("**Matched:**", ", ".join(matched) or "None")
            st.write("**Missing:**", ", ".join(missing) or "None")
