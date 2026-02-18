"""
Metrics module - Helper functions for calculating aggregate metrics.

This module provides utility functions to compute statistics across
multiple evaluation results.
"""

from typing import List, Dict


def calculate_average(values: List[float]) -> float:
    """
    Calculate average of a list of values.
    
    Args:
        values: List of numeric values
        
    Returns:
        Average value, or 0.0 if list is empty
    """
    if not values:
        return 0.0
    # Convert all values to float for safety
    numeric_values = [float(v or 0) for v in values]
    return sum(numeric_values) / len(numeric_values)


def calculate_aggregate_metrics(results: List[Dict]) -> Dict:
    """
    Calculate aggregate metrics from a list of evaluation results.
    
    Args:
        results: List of evaluation result dictionaries
        
    Returns:
        Dictionary with aggregate metrics:
            - avg_faithfulness
            - avg_relevance
            - avg_completeness
            - hallucination_rate (percentage)
            - total_queries
    """
    if not results:
        return {
            "avg_faithfulness": 0.0,
            "avg_relevance": 0.0,
            "avg_completeness": 0.0,
            "hallucination_rate": 0.0,
            "total_queries": 0
        }
    
    # Extract scores with type safety
    faithfulness_scores = [float(r.get('faithfulness_score', 0) or 0) for r in results]
    relevance_scores = [float(r.get('relevance_score', 0) or 0) for r in results]
    completeness_scores = [float(r.get('completeness_score', 0) or 0) for r in results]
    hallucinations = [int(r.get('hallucination_detected', 0) or 0) for r in results]
    
    # Calculate averages
    avg_faithfulness = calculate_average(faithfulness_scores)
    avg_relevance = calculate_average(relevance_scores)
    avg_completeness = calculate_average(completeness_scores)
    
    # Calculate hallucination rate (percentage)
    hallucination_count = sum(hallucinations)
    hallucination_rate = (hallucination_count / len(results)) * 100 if results else 0.0
    
    return {
        "avg_faithfulness": round(avg_faithfulness, 3),
        "avg_relevance": round(avg_relevance, 3),
        "avg_completeness": round(avg_completeness, 3),
        "hallucination_rate": round(hallucination_rate, 2),
        "total_queries": len(results)
    }


def compare_runs(run1_metrics: Dict, run2_metrics: Dict) -> Dict:
    """
    Compare metrics between two evaluation runs.
    
    Args:
        run1_metrics: Aggregate metrics from first run
        run2_metrics: Aggregate metrics from second run
        
    Returns:
        Dictionary with deltas (run2 - run1):
            - faithfulness_delta
            - relevance_delta
            - completeness_delta
            - hallucination_rate_delta
    """
    return {
        "faithfulness_delta": round(
            run2_metrics.get('avg_faithfulness', 0) - run1_metrics.get('avg_faithfulness', 0),
            3
        ),
        "relevance_delta": round(
            run2_metrics.get('avg_relevance', 0) - run1_metrics.get('avg_relevance', 0),
            3
        ),
        "completeness_delta": round(
            run2_metrics.get('avg_completeness', 0) - run1_metrics.get('avg_completeness', 0),
            3
        ),
        "hallucination_rate_delta": round(
            run2_metrics.get('hallucination_rate', 0) - run1_metrics.get('hallucination_rate', 0),
            2
        )
    }