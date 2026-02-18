# 📊 EvalOps - TrustCheck AI

> **An evaluation and observability platform for LLM-based applications using LLM-as-Judge**

## 🎯 What is EvalOps?

EvalOps is a comprehensive evaluation framework for RAG (Retrieval-Augmented Generation) systems. It systematically evaluates your LLM application across multiple dimensions and tracks performance over time to detect regressions.

**Core Question:** *"Can we trust this LLM system, and how do we know when it gets worse?"*

## ✨ Features

### 🚀 Run Evaluation
- Execute evaluations on your dataset with a single click
- Automatically retrieve context, generate answers, and evaluate
- Real-time progress tracking with detailed status updates
- Results instantly saved to SQLite database

### 👀 View Results
- Browse all past evaluation runs
- View aggregate metrics per run
- Expand detailed results for each question
- See faithfulness, relevance, completeness, and hallucination scores

### 🔄 Compare Runs
- Compare two evaluation runs side-by-side
- Color-coded delta metrics (green = improvement, red = regression)
- Detect performance changes across all quality dimensions
- Track system improvements over time

## 📊 Evaluation Metrics

EvalOps evaluates RAG systems on four critical dimensions:

| Metric | Description | Range |
|--------|-------------|-------|
| **Faithfulness** | Is the answer grounded in retrieved context? | 0.0-1.0 |
| **Relevance** | Is the retrieved context relevant to the question? | 0.0-1.0 |
| **Completeness** | Does the answer fully address all aspects of the question? | 0.0-1.0 |
| **Hallucination Rate** | Percentage of answers containing invented information | 0-100% |

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| **RAG Engine** | LangChain + ChromaDB |
| **Retrieval** | Hybrid (BM25 + Vector Search) |
| **LLM** | OpenAI GPT-4o-mini |
| **Embeddings** | OpenAI text-embedding-3-small |
| **Evaluation** | LLM-as-Judge |
| **Database** | SQLite |
| **UI** | Streamlit |

## 🚀 Quick Start

### Prerequisites

- Python 3.10+
- OpenAI API key with billing enabled
- 5-10 minutes setup time

### Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/yourusername/EvalOps.git
   cd EvalOps
   ```

2. **Create a virtual environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up environment variables:**
   Create a `.env` file in the project root:
   ```env
   OPENAI_API_KEY=sk-proj-your-key-here
   ```

5. **Run the Streamlit app:**
   ```bash
   streamlit run app.py
   ```

6. **Open in browser:**
   Navigate to `http://localhost:8501`

## 📁 Project Structure

```
EvalOps/
├── app.py                      # Main Streamlit dashboard
├── requirements.txt            # Python dependencies
├── README.md                   # This file
├── .env                        # Environment variables (create this)
├── evalops.db                  # SQLite database (auto-created)
│
├── core/
│   ├── database.py            # Database models and operations
│   ├── evaluator.py           # LLM-as-Judge evaluation logic
│   ├── rag.py                 # RAG pipeline (retrieve + generate)
│   ├── metrics.py             # Metrics calculation utilities
│   └── __pycache__/
│
├── data/
│   ├── eval_dataset.json      # Evaluation questions and expected answers
│   └── documents/             # Knowledge base documents
│       ├── account_support.txt
│       ├── payment_pricing.txt
│       ├── return_refund_policy.txt
│       ├── shipping_policy.txt
│       └── special_services.txt
```

## 💡 Usage

### 1. Run Evaluations

1. Open the **🚀 Run Evaluation** tab
2. Enter a descriptive run name (e.g., "Baseline - Initial Setup")
3. Select number of questions to evaluate (start with 3 for testing)
4. Click **▶️ Start Evaluation**
5. Watch real-time progress as the system:
   - Retrieves relevant documents
   - Generates answers using RAG
   - Evaluates on all 4 dimensions
6. Results instantly appear in a summary box

### 2. View Results

1. Open the **👀 View Results** tab
2. Select a run from the dropdown
3. See aggregate metrics for that run
4. Expand individual questions to see:
   - Faithfulness, relevance, completeness scores
   - Whether hallucinations were detected
   - The generated answer and source documents

### 3. Compare Runs

1. Open the **🔄 Compare Runs** tab
2. Select a baseline run (e.g., your initial implementation)
3. Select a comparison run (e.g., after making improvements)
4. View side-by-side metrics with color-coded deltas:
   - **Green** = improvement (higher scores or lower hallucination)
   - **Red** = regression (lower scores or higher hallucination)

## 🔑 Getting Your OpenAI API Key

1. Go to [platform.openai.com/account/api-keys](https://platform.openai.com/account/api-keys)
2. Sign in (create an account if needed)
3. Click **Create new secret key**
4. Copy the full key (starts with `sk-`)
5. Paste into the Streamlit sidebar

**Cost Estimate:** ~$0.01-$0.05 per question evaluated (depends on document size and model usage)

## 📚 Sample Dataset

The project includes a sample e-commerce dataset (`data/eval_dataset.json`) with 10 questions covering:
- Return policies
- Shipping & delivery
- Payment methods
- Order management
- Warranty and support

You can replace this with your own evaluation dataset following the same JSON format.

## 🔧 Core Modules

### `evaluator.py` - LLM-as-Judge
```python
evaluator = Evaluator(llm_model="gpt-4o-mini", temperature=0.0)
results = evaluator.evaluate_all(
    question="Your question",
    answer="Generated answer",
    context=retrieved_docs,
    required_facts=["fact1", "fact2"]
)
```

### `rag.py` - Retrieval & Generation
```python
pipeline = RAGPipeline()
pipeline.initialize()
docs = pipeline.retrieve(question, k=3)
result = pipeline.generate_answer(question, docs)
```

### `metrics.py` - Aggregation & Comparison
```python
from core.metrics import calculate_aggregate_metrics, compare_runs

metrics = calculate_aggregate_metrics(results)
deltas = compare_runs(baseline_metrics, current_metrics)
```

### `database.py` - Persistence
```python
db = Database()
run = db.create_eval_run("Test Run", config={})
db.add_eval_result(run.id, result_data)
db.update_run_metrics(run.id)
```

## 🐛 Troubleshooting

### "Invalid API Key" Error
- Verify your OpenAI API key is correct
- Check that billing is enabled on your OpenAI account
- Regenerate a new key if needed

### "Failed to initialize RAG" Error
- Ensure all documents exist in `data/documents/`
- Check that ChromaDB can create its database directory
- Verify internet connection for embeddings API

### Slow Evaluations
- Each evaluation calls OpenAI API 4 times (one per metric)
- Evaluating 3 questions takes ~30-45 seconds
- Time depends on document size and network speed

### Database Lock Issues
- Close the Streamlit app and delete `evalops.db`
- Restart the app to create a fresh database

## 📈 Next Steps for Production

To use EvalOps in production:

1. **Host on a server:** Deploy Streamlit to Heroku, AWS, or similar
2. **Use your own data:** Replace sample dataset with your own Q&A pairs
3. **Monitor continuously:** Set up regular evaluation runs
4. **Alert on regressions:** Add webhooks to notify on metric drops
5. **Scale evaluations:** Use batch processing for large datasets
6. **Custom metrics:** Extend evaluator.py with your own evaluation criteria

## 🤝 Contributing

Contributions welcome! Areas for improvement:

- [ ] Additional evaluation metrics (toxicity, bias, etc.)
- [ ] Support for other LLM providers (Anthropic, Cohere, etc.)
- [ ] Export results to CSV/PDF
- [ ] Visualization dashboards (charts, trends)
- [ ] Batch evaluation via API
- [ ] Multi-model evaluation comparison

## ⚖️ License

MIT License - feel free to use in commercial projects

## 📞 Support

Having issues? Check:
1. [GitHub Issues](https://github.com/yourusername/EvalOps/issues)
2. [OpenAI API Docs](https://platform.openai.com/docs)
3. [Streamlit Docs](https://docs.streamlit.io)

## 🎓 Resources

- [LLM Evaluation Best Practices](https://docs.anthropic.com/en/docs/build-a-bot/evaluating-outputs)
- [RAG Evaluation Framework](https://arxiv.org/abs/2309.15217)
- [LangChain Documentation](https://python.langchain.com)
- [ChromaDB Vector Store](https://docs.trychroma.com)

---

**Built with ❤️ for AI Engineers who care about quality**

*Last Updated: February 2026*
