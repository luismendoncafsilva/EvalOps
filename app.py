"""
EvalOps - TrustCheck AI

An evaluation and observability platform for LLM-based applications.
Single-page dashboard combining Run Evaluation, View Results, and Compare Runs.
"""

import os
import json
import time
import streamlit as st
from datetime import datetime

from core.database import Database
from core.rag import RAGPipeline
from core.evaluator import Evaluator
from core.metrics import calculate_aggregate_metrics, compare_runs

# Page configuration
st.set_page_config(
    page_title="EvalOps - TrustCheck AI",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state
if "rag_pipeline" not in st.session_state:
    st.session_state.rag_pipeline = None
if "evaluator" not in st.session_state:
    st.session_state.evaluator = None
if "database" not in st.session_state:
    st.session_state.database = None

# Sidebar - API Key and Configuration
with st.sidebar:
    st.markdown("### 🔑 OpenAI API Key")
    api_key = st.text_input("OPENAI_API_KEY", type="password", help="Enter your OpenAI API key")
    
    if api_key:
        os.environ["OPENAI_API_KEY"] = api_key
        st.success("✅ API Key loaded")
    
    st.divider()
    
    st.markdown("### ⚙️ System Configuration")
    st.caption("**Model**: GPT-4o-mini")
    st.caption("**Embedding**: text-embedding-3-small")
    st.caption("**Retrieval**: Hybrid (BM25 + Vector)")
    st.caption("**Database**: SQLite")
    
    st.divider()
    
    st.markdown("### 📚 About")
    st.markdown("""
    **EvalOps - TrustCheck AI** evaluates LLM applications using LLM-as-Judge.
    
    *"Can we trust this LLM system?"*
    """)

# Main page
st.title("📊 EvalOps - TrustCheck AI")
st.subheader("Evaluation & Observability Dashboard")

if not api_key:
    st.warning("⚠️ Please enter your OpenAI API key in the sidebar to proceed.")
    st.stop()

# Load dataset
@st.cache_resource
def load_dataset():
    with open("data/eval_dataset.json", "r") as f:
        return json.load(f)

try:
    dataset = load_dataset()
except Exception as e:
    st.error(f"❌ Error loading dataset: {str(e)}")
    st.stop()

# Initialize core modules
@st.cache_resource
def init_modules():
    db = Database()
    evaluator = Evaluator()
    rag = RAGPipeline()
    return db, evaluator, rag

try:
    db, evaluator, rag = init_modules()
except Exception as e:
    st.error(f"❌ Error initializing modules: {str(e)}")
    st.stop()

# Create tabs
tab1, tab2, tab3 = st.tabs(["🚀 Run Evaluation", "👀 View Results", "🔄 Compare Runs"])

# ============================================================================
# TAB 1: RUN EVALUATION
# ============================================================================
with tab1:
    st.markdown("### 🚀 Run Evaluation")
    st.markdown("Execute evaluations on your dataset or ask custom questions.")
    
    # Toggle between dataset and custom question
    eval_mode = st.radio(
        "Evaluation Mode",
        options=["📊 Dataset Questions", "❓ Custom Question"],
        horizontal=True,
        help="Choose to evaluate dataset questions or ask a custom question"
    )
    
    st.divider()
    
    # ========================================================================
    # MODE 1: DATASET QUESTIONS
    # ========================================================================
    if eval_mode == "📊 Dataset Questions":
        col1, col2 = st.columns(2)
        
        with col1:
            run_name = st.text_input(
                "Run Name",
                value=f"Run {datetime.now().strftime('%Y-%m-%d %H:%M')}",
                help="Give this evaluation run a descriptive name"
            )
        
        with col2:
            num_samples = st.number_input(
                "Number of Questions",
                min_value=1,
                max_value=len(dataset),
                value=min(3, len(dataset)),
                help=f"Evaluate the first N questions (max: {len(dataset)})"
            )
        
        st.divider()
        
        if st.button("▶️ Start Evaluation", use_container_width=True, type="primary"):
            # Create a new run
            try:
                run = db.create_eval_run(
                    name=run_name,
                    config={"model": "gpt-4o-mini", "samples": num_samples}
                )
                st.success(f"✅ Created run: {run_name} (ID: {run.id})")
            except Exception as e:
                st.error(f"❌ Failed to create run: {str(e)}")
                st.stop()
            
            # Initialize RAG pipeline
            progress_bar = st.progress(0)
            status_container = st.empty()
            
            try:
                status_container.info("📂 Initializing RAG pipeline...")
                rag.initialize()
                progress_bar.progress(10)
            except Exception as e:
                st.error(f"❌ Failed to initialize RAG: {str(e)}")
                st.stop()
            
            # Evaluate each sample
            questions_to_eval = dataset[:num_samples]
            results = []
            
            for idx, item in enumerate(questions_to_eval):
                question = item["question"]
                required_facts = item.get("required_facts", [])
                
                progress = 10 + int((idx / num_samples) * 80)
                progress_bar.progress(progress)
                status_container.info(f"⏳ Evaluating Q{idx+1}/{num_samples}: {question[:50]}...")
                
                try:
                    # Retrieve context
                    retrieved_docs = rag.retrieve(question, k=3)
                    
                    # Generate answer
                    answer_result = rag.generate_answer(question, retrieved_docs)
                    answer = answer_result["answer"]
                    context_docs = answer_result["context"]
                    sources = answer_result["sources"]
                    
                    # Evaluate
                    eval_result = evaluator.evaluate_all(
                        question=question,
                        answer=answer,
                        context=context_docs,
                        required_facts=required_facts
                    )
                    
                    # Prepare data for database
                    result_data = {
                        "question": question,
                        "answer": answer,
                        "retrieved_context": [{"source": doc.metadata.get("source"), "content": doc.page_content[:200]} for doc in context_docs],
                        "faithfulness_score": eval_result["faithfulness_score"],
                        "relevance_score": eval_result["relevance_score"],
                        "completeness_score": eval_result["completeness_score"],
                        "hallucination_detected": eval_result["hallucination_detected"],
                        "latency": 0,
                        "tokens_used": 0
                    }
                    
                    # Save to database
                    db.add_eval_result(run.id, result_data)
                    results.append(eval_result)
                    
                except Exception as e:
                    st.warning(f"⚠️ Failed to evaluate Q{idx+1}: {str(e)}")
                    continue
            
            # Update run metrics
            try:
                db.update_run_metrics(run.id)
                progress_bar.progress(100)
                status_container.success("✅ Evaluation complete!")
            except Exception as e:
                st.error(f"❌ Failed to update metrics: {str(e)}")
            
            # Display summary
            st.divider()
            st.markdown("### 📊 Run Summary")
            
            if results:
                metrics = calculate_aggregate_metrics(results)
                
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Avg Faithfulness", f"{metrics['avg_faithfulness']:.3f}")
                with col2:
                    st.metric("Avg Relevance", f"{metrics['avg_relevance']:.3f}")
                with col3:
                    st.metric("Avg Completeness", f"{metrics['avg_completeness']:.3f}")
                with col4:
                    st.metric("Hallucination Rate", f"{metrics['hallucination_rate']:.1f}%")
                
                st.success(f"✅ Successfully evaluated {len(results)} questions")
                st.info(f"Run saved with ID: **{run.id}** - Use 'View Results' tab to see details")
            else:
                st.warning("⚠️ No results to display")
    
    # ========================================================================
    # MODE 2: CUSTOM QUESTION
    # ========================================================================
    else:
        st.markdown("**Ask a single question and get instant evaluation**")
        
        # Initialize RAG if needed
        if st.session_state.rag_pipeline is None:
            try:
                rag.initialize()
                st.session_state.rag_pipeline = rag
            except Exception as e:
                st.error(f"❌ Failed to initialize RAG: {str(e)}")
                st.stop()
        
        # Question input
        custom_question = st.text_area(
            "Your Question",
            placeholder="Enter any question you'd like to ask the system...",
            height=100,
            help="Ask any question about the knowledge base"
        )
        
        # Optional facts input
        col1, col2 = st.columns([3, 1])
        with col1:
            required_facts_text = st.text_area(
                "Expected Facts (Optional)",
                placeholder="Enter facts separated by newlines that should appear in the answer",
                height=80,
                help="Optional: Help the completeness evaluation by specifying expected information"
            )
        
        with col2:
            st.markdown("**Tips:**")
            st.caption("- One fact per line")
            st.caption("- Used to evaluate answer completeness")
            st.caption("- Can be left empty")
        
        # Parse required facts
        required_facts = [f.strip() for f in required_facts_text.split('\n') if f.strip()]
        
        st.divider()
        
        # Evaluate custom question
        if st.button("🔍 Evaluate Question", use_container_width=True, type="primary"):
            if not custom_question.strip():
                st.error("❌ Please enter a question")
            else:
                progress_bar = st.progress(0)
                status_container = st.empty()
                
                try:
                    # Create a run for custom question
                    run = db.create_eval_run(
                        name=f"Custom: {custom_question[:50]}...",
                        config={"model": "gpt-4o-mini", "type": "custom"}
                    )
                    progress_bar.progress(15)
                    
                    # Retrieve context
                    status_container.info("🔍 Retrieving relevant documents...")
                    retrieved_docs = rag.retrieve(custom_question, k=3)
                    progress_bar.progress(30)
                    
                    # Generate answer
                    status_container.info("💬 Generating answer...")
                    answer_result = rag.generate_answer(custom_question, retrieved_docs)
                    answer = answer_result["answer"]
                    context_docs = answer_result["context"]
                    sources = answer_result["sources"]
                    progress_bar.progress(45)
                    
                    # Evaluate
                    status_container.info("📊 Running evaluations (this takes ~10 seconds)...")
                    try:
                        eval_result = evaluator.evaluate_all(
                            question=custom_question,
                            answer=answer,
                            context=context_docs,
                            required_facts=required_facts
                        )
                    except Exception as eval_error:
                        st.error(f"❌ Evaluation failed: {str(eval_error)}")
                        st.info("💡 This might happen with complex questions. Try a simpler question or provide more context.")
                        st.stop()
                    progress_bar.progress(85)
                    
                    # Save to database
                    result_data = {
                        "question": custom_question,
                        "answer": answer,
                        "retrieved_context": [{"source": doc.metadata.get("source"), "content": doc.page_content[:200]} for doc in context_docs],
                        "faithfulness_score": eval_result["faithfulness_score"],
                        "relevance_score": eval_result["relevance_score"],
                        "completeness_score": eval_result["completeness_score"],
                        "hallucination_detected": eval_result["hallucination_detected"],
                        "latency": 0,
                        "tokens_used": 0
                    }
                    
                    db.add_eval_result(run.id, result_data)
                    db.update_run_metrics(run.id)
                    
                    progress_bar.progress(100)
                    status_container.success("✅ Evaluation complete!")
                    
                except Exception as e:
                    st.error(f"❌ Evaluation failed: {str(e)}")
                    st.stop()
                
                # Display results
                st.divider()
                st.markdown("### 📊 Question Evaluation Results")
                
                # Metrics
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Faithfulness", f"{eval_result['faithfulness_score']:.3f}")
                with col2:
                    st.metric("Relevance", f"{eval_result['relevance_score']:.3f}")
                with col3:
                    st.metric("Completeness", f"{eval_result['completeness_score']:.3f}")
                with col4:
                    st.metric("Hallucination", "✅ No" if not int(eval_result['hallucination_detected'] or 0) else "⚠️ Yes")
                
                st.divider()
                
                # Answer and reasoning
                col1, col2 = st.columns([1, 1])
                
                with col1:
                    st.markdown("**📝 Generated Answer:**")
                    st.markdown(answer)
                    
                    st.markdown("**📄 Sources:**")
                    for source in sources:
                        st.caption(f"- {source}")
                
                with col2:
                    st.markdown("**🔍 Evaluation Reasoning:**")
                    st.markdown(f"**Faithfulness:** {eval_result['faithfulness_reason']}")
                    st.markdown(f"**Relevance:** {eval_result['relevance_reason']}")
                    st.markdown(f"**Completeness:** {eval_result['completeness_reason']}")
                    st.markdown(f"**Hallucination:** {eval_result['hallucination_reason']}")
                
                st.divider()
                st.success(f"✅ Question saved with ID: **{run.id}** - View in 'View Results' tab")

# ============================================================================
# TAB 2: VIEW RESULTS
# ============================================================================
with tab2:
    st.markdown("### 👀 View Results")
    st.markdown("Examine evaluation results from past runs.")
    
    # Get all runs
    try:
        all_runs = db.get_all_runs()
    except Exception as e:
        st.error(f"❌ Failed to load runs: {str(e)}")
        all_runs = []
    
    if not all_runs:
        st.info("💡 No runs found. Go to 'Run Evaluation' tab to create one.")
    else:
        # Run selector
        run_options = {f"{run.name} (ID: {run.id}, {run.total_queries or 0} queries)" : run.id for run in all_runs}
        selected_run_display = st.selectbox(
            "Select Run",
            options=run_options.keys()
        )
        selected_run_id = run_options[selected_run_display]
        
        # Load selected run
        try:
            selected_run = db.get_run_by_id(selected_run_id)
            results = db.get_results_by_run(selected_run_id)
        except Exception as e:
            st.error(f"❌ Failed to load run: {str(e)}")
            st.stop()
        
        if selected_run:
            # Display run metrics
            st.divider()
            st.markdown("### 📊 Aggregate Metrics")
            
            col1, col2, col3, col4, col5 = st.columns(5)
            with col1:
                st.metric("Total Queries", selected_run.total_queries or 0)
            with col2:
                st.metric("Avg Faithfulness", f"{selected_run.avg_faithfulness or 0:.3f}")
            with col3:
                st.metric("Avg Relevance", f"{selected_run.avg_relevance or 0:.3f}")
            with col4:
                st.metric("Avg Completeness", f"{selected_run.avg_completeness or 0:.3f}")
            with col5:
                st.metric("Hallucination Rate", f"{selected_run.hallucination_rate or 0:.1f}%")
            
            st.divider()
            
            # Display detailed results
            if results:
                st.markdown("### 📝 Detailed Results")
                
                for i, result in enumerate(results, 1):
                    with st.expander(f"Q{i}: {result.question[:70]}...", expanded=False):
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            st.markdown("**Scores:**")
                            st.metric("Faithfulness", f"{result.faithfulness_score or 0:.3f}")
                            st.metric("Relevance", f"{result.relevance_score or 0:.3f}")
                            st.metric("Completeness", f"{result.completeness_score or 0:.3f}")
                            st.metric("Hallucination Detected", "Yes" if int(result.hallucination_detected or 0) else "No")
                        
                        with col2:
                            st.markdown("**Content:**")
                            st.markdown(f"**Q:** {result.question}")
                            st.markdown(f"**A:** {result.answer[:300]}...")
                            if result.retrieved_context:
                                st.caption(f"**Sources:** {', '.join([str(c) for c in result.retrieved_context][:2])}")
            else:
                st.info("No detailed results available for this run.")

# ============================================================================
# TAB 3: COMPARE RUNS
# ============================================================================
with tab3:
    st.markdown("### 🔄 Compare Runs")
    st.markdown("Compare metrics between two evaluation runs to detect regressions.")
    
    try:
        all_runs = db.get_all_runs()
    except Exception as e:
        st.error(f"❌ Failed to load runs: {str(e)}")
        all_runs = []
    
    if len(all_runs) < 2:
        st.info("💡 At least 2 runs needed for comparison. Create more runs in 'Run Evaluation' tab.")
    else:
        run_options = {f"{run.name} (ID: {run.id})" : run for run in all_runs}
        
        col1, col2 = st.columns(2)
        
        with col1:
            run1_display = st.selectbox("Baseline Run", options=run_options.keys(), key="run1")
            run1 = run_options[run1_display]
        
        with col2:
            run2_display = st.selectbox("Comparison Run", options=run_options.keys(), key="run2")
            run2 = run_options[run2_display]
        
        if run1.id != run2.id:
            st.divider()
            st.markdown("### 📊 Comparison Results")
            
            # Prepare metrics dictionaries
            run1_metrics = {
                "avg_faithfulness": run1.avg_faithfulness or 0,
                "avg_relevance": run1.avg_relevance or 0,
                "avg_completeness": run1.avg_completeness or 0,
                "hallucination_rate": run1.hallucination_rate or 0
            }
            
            run2_metrics = {
                "avg_faithfulness": run2.avg_faithfulness or 0,
                "avg_relevance": run2.avg_relevance or 0,
                "avg_completeness": run2.avg_completeness or 0,
                "hallucination_rate": run2.hallucination_rate or 0
            }
            
            # Calculate deltas
            deltas = compare_runs(run1_metrics, run2_metrics)
            
            # Display comparison
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.markdown("**Faithfulness**")
                st.write(f"Baseline: {run1_metrics['avg_faithfulness']:.3f}")
                st.write(f"Current: {run2_metrics['avg_faithfulness']:.3f}")
                delta_val = deltas['faithfulness_delta']
                col = "green" if delta_val >= 0 else "red"
                st.markdown(f":<span style='color:{col}'>{delta_val:+.3f}</span>", unsafe_allow_html=True)
            
            with col2:
                st.markdown("**Relevance**")
                st.write(f"Baseline: {run1_metrics['avg_relevance']:.3f}")
                st.write(f"Current: {run2_metrics['avg_relevance']:.3f}")
                delta_val = deltas['relevance_delta']
                col = "green" if delta_val >= 0 else "red"
                st.markdown(f":<span style='color:{col}'>{delta_val:+.3f}</span>", unsafe_allow_html=True)
            
            with col3:
                st.markdown("**Completeness**")
                st.write(f"Baseline: {run1_metrics['avg_completeness']:.3f}")
                st.write(f"Current: {run2_metrics['avg_completeness']:.3f}")
                delta_val = deltas['completeness_delta']
                col = "green" if delta_val >= 0 else "red"
                st.markdown(f":<span style='color:{col}'>{delta_val:+.3f}</span>", unsafe_allow_html=True)
            
            with col4:
                st.markdown("**Hallucination Rate**")
                st.write(f"Baseline: {run1_metrics['hallucination_rate']:.1f}%")
                st.write(f"Current: {run2_metrics['hallucination_rate']:.1f}%")
                delta_val = deltas['hallucination_rate_delta']
                col = "green" if delta_val <= 0 else "red"
                st.markdown(f":<span style='color:{col}'>{delta_val:+.1f}%</span>", unsafe_allow_html=True)
        else:
            st.warning("⚠️ Please select two different runs to compare.")