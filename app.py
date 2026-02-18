"""
EvalOps - TrustCheck AI

An evaluation and observability platform for LLM-based applications.
"""

import os
import streamlit as st

# Page configuration
st.set_page_config(
    page_title="EvalOps - TrustCheck AI",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Sidebar - API Key Input
with st.sidebar:
    st.markdown("### 🔑 OpenAI API Key")
    api_key = st.text_input("OPENAI_API_KEY", type="password", help="Enter your OpenAI API key")
    
    # Save the API key to the environment variable
    if api_key:
        os.environ["OPENAI_API_KEY"] = api_key
        st.success("✅ API Key loaded")
    
    # Clear button
    if st.button('Clear', use_container_width=True):
        st.rerun()
    
    st.divider()
    
    # Configuration info
    st.markdown("### ⚙️ System Configuration")
    st.caption("**Model**: GPT-4o-mini")
    st.caption("**Embedding**: text-embedding-3-small")
    st.caption("**Retrieval**: Hybrid (BM25 + Vector)")
    st.caption("**Database**: SQLite")
    
    st.divider()
    
    # About
    st.markdown("### 📚 About")
    st.markdown("""
    **EvalOps - TrustCheck AI** is an evaluation platform for LLM applications.
    
    Built to answer: *"Can we trust this LLM system, and how do we know when it gets worse?"*
    """)
    
    st.divider()
    
    st.markdown("Designed with :heart: for AI Engineers")

# Main page content
if not api_key:
    st.warning("⚠️ Please enter your OpenAI API key in the sidebar to get started.")

st.title("📊 EvalOps - TrustCheck AI")
st.subheader("Evaluation & Observability for LLM Applications")

st.markdown("""
## Welcome to EvalOps!

This platform helps you **systematically evaluate** and **monitor** your RAG (Retrieval-Augmented Generation) system.

### 🎯 What This Does

- **Run Evaluations**: Test your RAG system against a dataset of questions
- **Measure Quality**: Get scores for faithfulness, relevance, completeness, and hallucination detection
- **Track Over Time**: Compare runs to detect regressions
- **Explainable Results**: Every score includes reasoning from LLM-as-Judge

### 📋 Quick Start

1. **Enter your OpenAI API key** in the sidebar (required)
2. **📝 Run Eval** - Navigate to "Run Evaluation" to execute evaluations
3. **👀 View Results** - See detailed results from past runs
4. **🔄 Compare Runs** - Compare two runs side-by-side to detect regressions

### 🛠️ Tech Stack

- **RAG**: LangChain + ChromaDB (Hybrid Search: BM25 + Vector)
- **LLM**: OpenAI GPT-4o-mini
- **Evaluation**: LLM-as-Judge (4 metrics)
- **Storage**: SQLite
- **UI**: Streamlit

### 🚀 Get Started

""")

if api_key:
    st.success("✅ API Key detected! Use the sidebar to navigate between pages.")
    st.info("💡 **Tip**: Start with 'Run Eval' to execute your first evaluation!")
else:
    st.error("❌ API Key required! Please enter it in the sidebar before proceeding.")

st.divider()

# Dataset info
st.markdown("### 📊 Available Dataset")

try:
    import json
    with open("data/eval_dataset.json", "r") as f:
        dataset = json.load(f)
    
    st.success(f"✅ Dataset loaded: **{len(dataset)} e-commerce questions** ready for evaluation")
    
    with st.expander("👀 Preview Sample Questions"):
        for i, item in enumerate(dataset[:5], 1):
            st.markdown(f"**{i}. {item['question']}**")
            if item.get('required_facts'):
                st.caption(f"   Required facts: {', '.join(item['required_facts'])}")
        if len(dataset) > 5:
            st.caption(f"... and {len(dataset) - 5} more questions")
            
except FileNotFoundError:
    st.error("❌ Evaluation dataset not found at `data/eval_dataset.json`")
except Exception as e:
    st.error(f"❌ Error loading dataset: {str(e)}")

st.divider()

# Documents info
st.markdown("### 📁 Knowledge Base Documents")

try:
    import os
    docs_path = "data/documents"
    if os.path.exists(docs_path):
        files = [f for f in os.listdir(docs_path) if f.endswith('.txt')]
        st.success(f"✅ Knowledge base loaded: **{len(files)} policy documents**")
        
        with st.expander("📄 View Document List"):
            for file in sorted(files):
                st.markdown(f"- {file}")
    else:
        st.error(f"❌ Documents folder not found at `{docs_path}`")
        
except Exception as e:
    st.error(f"❌ Error loading documents: {str(e)}")