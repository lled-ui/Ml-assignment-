import streamlit as st
import requests

API_URL = "https://router.huggingface.co/hf-inference/models/facebook/bart-large-cnn"

def query_huggingface(text: str, max_len: int, min_len: int):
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
            "max_length": max_len,
            "min_length": min_len,
            "do_sample": False,
        },
    }

    response = requests.post(API_URL, headers=headers, json=payload, timeout=60)
    response.raise_for_status()
    return response.json()

st.set_page_config(
    page_title="AI Smart Text Summarizer",
    page_icon="icon.png"
)

st.title("AI Smart Text Summarizer 🧠")
st.write("This app converts long text into concise summaries using a Hugging Face transformer model.")

with st.expander("Model Information"):
    st.write("""
**Model:** facebook/bart-large-cnn  
**Type:** Transformer-based  
**Task:** Abstractive Text Summarization
""")

summary_length = st.selectbox(
    "Select summary length:",
    ["Short", "Medium", "Long"]
)

if summary_length == "Short":
    max_len, min_len = 50, 15
elif summary_length == "Medium":
    max_len, min_len = 80, 25
else:
    max_len, min_len = 120, 40

user_text = st.text_area(
    "Please enter the text you want to summarize:",
    height=250,
    placeholder="Paste a long article, paragraph, or document text here..."
)

if user_text.strip():
    st.write(f"Input word count: {len(user_text.split())}")

if st.button("Generate Summary"):
    if not user_text.strip():
        st.warning("Please enter some text first.")
    else:
        if len(user_text.split()) < 30:
            st.warning("Input text is quite short. Better summaries usually come from longer text.")

        with st.spinner("Generating summary..."):
            try:
                result = query_huggingface(user_text, max_len, min_len)

                if isinstance(result, list) and len(result) > 0 and "summary_text" in result[0]:
                    summary = result[0]["summary_text"]

                    st.subheader("Summary")
                    st.success(summary)

                    st.write(f"Summary word count: {len(summary.split())}")

                    st.download_button(
                        label="Download Summary",
                        data=summary,
                        file_name="summary.txt",
                        mime="text/plain"
                    )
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
st.caption("Credits: Group 6")