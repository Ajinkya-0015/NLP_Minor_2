import streamlit as st
from newspaper import Article
from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM, AutoModelForSequenceClassification
import torch
import matplotlib.pyplot as plt
from collections import Counter
import spacy

# Load spaCy model for keyword extraction
nlp = spacy.load("en_core_web_sm")

st.set_page_config(page_title="News Analyzer Pro", layout="wide")

@st.cache_resource(show_spinner=False)
def load_models():
    """Load and cache summarizer and classifier models """
    device = "cuda" if torch.cuda.is_available() else "cpu"    

    # 1. Summarization Model 
    sum_tokenizer = AutoTokenizer.from_pretrained("facebook/bart-large-cnn")
    sum_model = AutoModelForSeq2SeqLM.from_pretrained("facebook/bart-large-cnn").to(device)

    # 2. Zero-shot Classification Model 
    model_name = "facebook/bart-large-mnli"
    classifier = pipeline(
        "zero-shot-classification",
        model=AutoModelForSequenceClassification.from_pretrained(model_name).to(device),
        tokenizer=AutoTokenizer.from_pretrained(model_name),
        device=0 if device == "cuda" else -1,
    )

    return sum_model, sum_tokenizer, classifier

def extract_keywords(text, top_n=5):
    """Extract top-N keywords using spaCy and frequency count"""
    doc = nlp(text.lower())    
    words = [
        token.lemma_ for token in doc
        if not token.is_stop and not token.is_punct and token.is_alpha and len(token.text) > 2
    ]
    most_common = Counter(words).most_common(top_n)
    return [word for word, _ in most_common]

def analyze_article(text, sum_model, sum_tokenizer, classifier):
    """Perform manual summarization and zero-shot classification"""
    
    # 1. Generate Summary
    device = next(sum_model.parameters()).device
    # Tokenize the text and truncate to fit the model's max limit (1024 tokens)
    inputs = sum_tokenizer(text, return_tensors="pt", max_length=1024, truncation=True).to(device)
    
    # Run the generation engine
    summary_ids = sum_model.generate(
        inputs["input_ids"], 
        max_length=150, 
        min_length=30, 
        do_sample=False
    )
    # Decode back to English text
    summary = sum_tokenizer.decode(summary_ids[0], skip_special_tokens=True)

    # 2. Generate Classification
    orientation = classifier(
        text,
        candidate_labels=["political left", "political center", "political right"]
    )

    return {
        'summary': summary,
        'keywords': extract_keywords(text),
        'orientation': dict(zip(
            orientation['labels'],
            orientation['scores']
        ))
    }

def clear_gpu_memory():
    """Clear memory and close plots"""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    plt.close('all')

def show_orientation(orientation):
    """Display orientation prediction as a bar chart"""
    labels = list(orientation.keys())
    values = [v * 100 for v in orientation.values()]

    fig, ax = plt.subplots()
    ax.barh(labels, values, color=['#1f77b4', '#9467bd', '#d62728'])
    ax.set_xlim(0, 100)
    ax.set_xlabel("Confidence Score (%)")
    st.pyplot(fig)

# ---------- Streamlit UI ----------
st.title("📰 News Analyzer")
st.markdown("Analyze political orientation, summarize content, and extract key themes")

url = st.text_input("Article URL:", placeholder="https://www.example.com/news/article")

if st.button("Analyze Article", type="primary") and url:
    try:
        with st.spinner("Loading Transformers v5 models..."):
            sum_model, sum_tokenizer, classifier = load_models()

        with st.spinner("Downloading article..."):
            article = Article(url)
            article.download()
            article.parse()

        with st.spinner("Analyzing content..."):
            analysis = analyze_article(article.text, sum_model, sum_tokenizer, classifier)

        # Layout: Summary + Results
        col1, col2 = st.columns([2, 1])

        with col1:
            st.subheader(article.title)
            if article.publish_date:
                st.caption(f"Published: {article.publish_date.strftime('%Y-%m-%d %H:%M')}")

            with st.expander("📝 Summary", expanded=True):
                st.write(analysis['summary'])

            with st.expander("📜 Full Text"):
                st.write(article.text)

        with col2:
            st.subheader("🔍 Analysis Results")
            show_orientation(analysis['orientation'])

            dominant = max(analysis['orientation'], key=analysis['orientation'].get)
            color_map = {"political left": "blue", "political center": "purple", "political right": "red"}
            confidence = analysis['orientation'][dominant]

            st.markdown(f"""
            <div style="border-left: 5px solid {color_map[dominant]}; 
                        padding-left: 15px; 
                        margin: 10px 0;">
                <h3 style="color: {color_map[dominant]}; margin-bottom: 0;">
                    Predicted: {dominant.title()}
                </h3>
                <p>Confidence: {confidence:.0%}</p>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("### 🔑 Key Themes")
            for keyword in analysis['keywords']:
                st.markdown(f"- `{keyword}`")

    except Exception as e:
        st.error(f"Analysis failed: {str(e)}")
    finally:
        clear_gpu_memory()
        # Clean up the specific variables we updated
        for var in ['sum_model', 'sum_tokenizer', 'classifier', 'article']:
            if var in locals():
                del locals()[var]

st.markdown("---")
st.caption("Note: Uses BART for summarization/classification and spaCy for keyword extraction.")