"""
Quick test script to verify all core modules work.
"""

import sys
import logging
from contextlib import contextmanager

from core.database import Database
from core.rag import RAGPipeline
from core.evaluator import Evaluator
from core.metrics import calculate_aggregate_metrics

logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    stream=sys.stdout,
)
log = logging.getLogger(__name__)

PREVIEW_LENGTH = 150


@contextmanager
def test_step(name: str):
    log.info(f"\n Testing {name}...")
    try:
        yield
        log.info(f"   ✅ {name} passed")
    except Exception as e:
        log.error(f"   ❌ {name} failed: {e}")
        sys.exit(1)


log.info("=" * 60)
log.info("🧪 TESTING EVALOPS CORE MODULES")
log.info("=" * 60)

# Test 1: Database
with test_step("Database"):
    db = Database()
    run = db.create_eval_run("Test Run", {"model": "gpt-4o-mini"})
    log.info(f"   Created run ID: {run.id}")

# Test 2: RAG Pipeline
with test_step("RAG Pipeline"):
    pipeline = RAGPipeline()
    log.info("   📂 Loading documents...")
    pipeline.initialize()

# Test 3: Retrieval
query = "What is your return policy?"
retrieved_docs = []

with test_step("Retrieval"):
    retrieved_docs = pipeline.retrieve(query, k=3)
    log.info(f"   Retrieved {len(retrieved_docs)} documents")
    log.info(f"   📄 First result preview: {retrieved_docs[0].page_content[:PREVIEW_LENGTH]}...")

# Test 4: Answer Generation
result = {}

with test_step("Answer Generation"):
    if not retrieved_docs:
        raise RuntimeError("No documents retrieved — skipping answer generation.")
    result = pipeline.generate_answer(query, retrieved_docs)
    log.info(f"   💬 Answer: {result['answer'][:PREVIEW_LENGTH]}...")
    log.info(f"   📚 Sources: {result['sources']}")

# Test 5: Evaluator
eval_results = {}

with test_step("Evaluator"):
    if not result:
        raise RuntimeError("No answer generated — skipping evaluation.")
    evaluator = Evaluator()
    log.info("   🔍 Running evaluations (this takes ~10 seconds)...")
    eval_results = evaluator.evaluate_all(
        question=query,
        answer=result["answer"],
        context=retrieved_docs,
        required_facts=["30 days", "unworn"],
    )
    log.info(f"   📊 Faithfulness:  {eval_results['faithfulness_score']}")
    log.info(f"   📊 Relevance:     {eval_results['relevance_score']}")
    log.info(f"   📊 Completeness:  {eval_results['completeness_score']}")
    log.info(f"   📊 Hallucination: {'Yes' if eval_results['hallucination_detected'] else 'No'}")

# Test 6: Metrics
with test_step("Metrics"):
    if not eval_results:
        raise RuntimeError("No evaluation results — skipping metrics.")
    metrics = calculate_aggregate_metrics([eval_results])
    log.info(f"   📈 Avg Faithfulness: {metrics['avg_faithfulness']}")
    log.info(f"   📈 Avg Relevance:    {metrics['avg_relevance']}")

log.info("\n" + "=" * 60)
log.info("🎉 ALL TESTS PASSED!")
log.info("=" * 60)
log.info("\n✅ Your EvalOps platform is working correctly!")
log.info("🚀 Ready to run the Streamlit UI!\n")