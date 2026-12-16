import streamlit as st
from google import genai

def assistant_tab():
    results = st.session_state.get("results", {})
    context = "; ".join(f"{k}: {v}" for k, v in results.items()) or "no screening run yet"
    st.caption("Uses Google Gemini. Don't enter real personal or medical details.")
    question = st.text_area("Ask about your results")
    if st.button("Ask") and question:
        prompt = ("You explain results from a student health screening project in simple words. "
                  "These models can be wrong. Do not diagnose or prescribe. Suggest seeing a doctor. Answer in under 80 words. "
                  f"Results: {context}. Question: {question}")
        try:
            client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])
            reply = client.interactions.create(model="gemini-3.5-flash-lite", input=prompt)
            st.write(reply.output_text)
        except Exception as e:
            st.error(f"Could not get an answer: {e}")