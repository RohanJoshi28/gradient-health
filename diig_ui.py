


# app.py
# Streamlit app: Medical Keyword Expander (Gemini)
# Run with: streamlit run app.py
# ---
# Setup:
# 1) Install deps: pip install -r requirements.txt
# 2) Put your Gemini API key in ONE of these places:
#    - Streamlit secrets: create a .streamlit/secrets.toml with:
#        GEMINI_API_KEY = "your_key_here"
#    - Or set an environment variable: export GEMINI_API_KEY="your_key_here"
#
# Notes:
# - Uses Gemini 1.5 Flash (fast, low-cost) and requests JSON output.
# - Produces up to 30 medically-relevant, deduplicated keywords.
# - Prompt explicitly forbids echoing typos from the original query; the model should correct them.
# - Post-processing enforces uniqueness, trims whitespace, and limits to 30.
#
# Disclaimer:
# This tool is for information retrieval and does not provide medical advice.

import os
import json
from typing import List
import streamlit as st

# Optional: if google-generativeai isn't installed, user should install via requirements.txt
import google.generativeai as genai

APP_TITLE = "🩺 Medical Keyword Expander (Gemini)"
MODEL_NAME = "gemini-2.5-flash"

def get_api_key():
    """Returns API key from Streamlit secrets or environment (no UI input)."""
    # Priority: st.secrets -> env var
    return "api_key"

def call_gemini(api_key: str, query: str, extra_context: str, max_keywords: int = 30) -> List[str]:
    genai.configure(api_key=api_key)

    system_directives = f"""
You are a medical information retrieval expert helping generate search keywords for a large corpus of medical case documents.
Your job: expand a user's search query into a high-quality list of up to {max_keywords} relevant keywords.

Hard requirements:
- NEVER include any misspellings or typos that appear in the user's original query.
- If the user's query contains misspellings, slang, or colloquialisms, replace them with the correct medical terms (e.g., use MeSH/ICD-10 style where possible).
- Produce only medically-relevant terms that could plausibly appear in case reports (e.g., diseases, symptoms, findings, procedures, labs, anatomy, imaging, etiologies, risk factors).
- Include useful synonyms, acronyms, and common abbreviations—but only the correct ones (e.g., "myocardial infarction", "MI").
- Avoid PHI (names), dates, hospital names, and non-medical words. No duplicates. No stopwords (e.g., "the", "of", "case").
- Keep each keyword concise (1–4 words).

Output format:
Return ONLY valid JSON with this exact schema:
{{
  "keywords": ["term1", "term2", "... up to {max_keywords} items ..."]
}}
No commentary, no markdown—JSON only.
""".strip()

    user_block = f"""
User query:
{query}

Additional context (optional):
{extra_context or "(none)"} 
""".strip()

    generation_config = {
        "temperature": 0.4,
        "top_p": 0.9,
        "top_k": 40,
        "max_output_tokens": 2048,
        "response_mime_type": "application/json",
    }

    model = genai.GenerativeModel(
        model_name=MODEL_NAME,
        system_instruction=system_directives,
        generation_config=generation_config
    )
    resp = model.generate_content(user_block)
    text = resp.text or ""

    # Try strict JSON parse first
    try:
        data = json.loads(text)
        keywords = data.get("keywords", [])
    except json.JSONDecodeError:
        # Fallback: try to extract JSON block if any
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                data = json.loads(text[start:end+1])
                keywords = data.get("keywords", [])
            except Exception:
                keywords = []
        else:
            keywords = []

    # Post-processing: strip, dedupe, drop empties
    seen = set()
    cleaned = []
    for kw in keywords:
        if not isinstance(kw, str):
            continue
        t = kw.strip()
        if not t:
            continue
        # Normalize inner whitespace
        t = " ".join(t.split())
        # Enforce short length (1–4 words; allow a bit broader in case model returns hyphenations etc.)
        if len(t.split()) > 6:
            continue
        if t.lower() not in seen:
            seen.add(t.lower())
            cleaned.append(t)

    # Limit to max_keywords
    return cleaned[:max_keywords]

def main():
    st.set_page_config(page_title=APP_TITLE, page_icon="🩺", layout="centered")
    st.title(APP_TITLE)
    st.caption("Enter a medical search query and get up to 30 relevant, typo-corrected keywords for case retrieval.")

    # -- Removed API key UI entirely --

    query = st.text_input("Your medical search query", placeholder="e.g., chest pain after viral illness in adolescent athletes")
    extra = st.text_area("Optional context (dataset scope, specialties, modalities, demographics, etc.)", placeholder="e.g., focus on cardiology and sports medicine; include imaging and lab findings")
    max_k = st.slider("Max keywords", min_value=5, max_value=30, value=30, help="Upper bound; the model will return what it deems relevant, up to this many.")

    col1, col2 = st.columns(2)
    with col1:
        run = st.button("Generate Keywords", type="primary")
    with col2:
        st.button("Clear", on_click=lambda: st.experimental_set_query_params(clear="1"))

    st.divider()

    if run:
        api_key = get_api_key()
        if not api_key:
            st.error("Missing API key. Set GEMINI_API_KEY in Streamlit secrets or as an environment variable.")
            st.stop()

        if not query.strip():
            st.error("Enter a medical search query.")
            st.stop()

        try:
            with st.spinner("Thinking…"):
                keywords = call_gemini(api_key, query.strip(), (extra or "").strip(), max_k)
        except Exception as e:
            st.error(f"Gemini API error: {e}")
            st.stop()

        if not keywords:
            st.warning("No keywords returned. Try refining your query or adding optional context.")
            st.stop()

        st.subheader("Suggested keywords")
        st.write(f"Found {len(keywords)} keyword(s):")

        # Show as chips
        for kw in keywords:
            st.code(kw, language=None)

        # Also provide as JSON and CSV-friendly lines
        st.download_button(
            "Download JSON",
            data=json.dumps({"keywords": keywords}, indent=2),
            file_name="keywords.json",
            mime="application/json",
        )

        csv_lines = "\n".join(keywords)
        st.download_button(
            "Download TXT (one per line)",
            data=csv_lines,
            file_name="keywords.txt",
            mime="text/plain",
        )

        st.success("Done!")
    else:
        st.info("Tip: Add specialty and modality context (e.g., 'neurology', 'MRI') for more precise keywords.")

if __name__ == "__main__":
    main()
