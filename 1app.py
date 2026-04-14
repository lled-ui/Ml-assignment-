import streamlit as st
import requests

API_URL = "https://router.huggingface.co/hf-inference/models/facebook/bart-large-cnn"

def query_huggingface(text: str):
    HF_TOKEN = st.secrets["HF_TOKEN"]

    if not HF_TOKEN.strip():
        raise ValueError("HF token not found.")

    headers = {
        "Authorization": f"Bearer {HF_TOKEN.strip()}",
        "Content-Type": "application/json",
    }

    payload = {
        "inputs": text,
        "parameters": {
            "max_length": 60,
            "min_length": 20,
            "do_sample": False,
        },
    }

    response = requests.post(API_URL, headers=headers, json=payload, timeout=60)
    response.raise_for_status()
    return response.json()

st.set_page_config(
    page_title="AI Text Summarizer",
    page_icon="icon.png"
)

st.title("Welcome to Text Summarization App 🧠")
st.write("This app generates concise summaries using a Hugging Face transformer model.")

user_text = st.text_area(
    "Please enter the text you want to summarize:",
    height=250,
    placeholder="Paste a long article, paragraph, or document text here...",
)

if st.button("Generate Summary"):
    if not user_text.strip():
        st.warning("Please enter some text first.")
    else:
        with st.spinner("Generating summary..."):
            try:
                result = query_huggingface(user_text)

                if isinstance(result, list) and len(result) > 0 and "summary_text" in result[0]:
                    st.subheader("Summary")
                    st.success(result[0]["summary_text"])
                else:
                    st.error("Error generating summary.")
                    st.write(result)

            except requests.exceptions.RequestException as e:
                st.error(f"Request failed: {e}")
            except ValueError as e:
                st.error(str(e))
            except Exception as e:
                st.error(f"An unexpected error occurred: {e}")

st.markdown("---")
st.caption("Model used: facebook/bart-large-cnn")