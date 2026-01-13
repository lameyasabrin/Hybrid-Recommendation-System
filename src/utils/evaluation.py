"""
Evaluation Metrics for Recommendation Systems

This module provides comprehensive evaluation metrics for recommendation
systems including ranking metrics, diversity, and coverage.

Author: Your Name
Date: January 2025
"""

import numpy as np
from typing import List, Dict, Union, Tuple
from collections import defaultdict
import warnings


def precision_at_k(
    recommendations: Dict[int, np.ndarray],
    ground_truth: Dict[int, set],
    k: int = 10
) -> float:
    """
    Calculate Precision@K
    
    Args:
        recommendations: Dict mapping user_id to recommended item array
        ground_truth: Dict mapping user_id to set of relevant items
        k: Top-K items to consider
        
    Returns:
        Average Precision@K across all users
    """
    precisions = []
    
    for user_id, rec_items in recommendations.items():
        if user_id not in ground_truth:
            continue
        
        relevant_items = ground_truth[user_id]
        if len(relevant_items) == 0:
            continue
        
        # Take top-k recommendations
        top_k_recs = rec_items[:k]
        
        # Count relevant items in top-k
        n_relevant = len(set(top_k_recs) & relevant_items)
        precision = n_relevant / k
        precisions.append(precision)
    
    return np.mean(precisions) if precisions else 0.0


def recall_at_k(
    recommendations: Dict[int, np.ndarray],
    ground_truth: Dict[int, set],
    k: int = 10
) -> float:
    """
    Calculate Recall@K
    
    Args:
        recommendations: Dict mapping user_id to recommended item array
        ground_truth: Dict mapping user_id to set of relevant items
        k: Top-K items to consider
        
    Returns:
        Average Recall@K across all users
    """
    recalls = []
    
    for user_id, rec_items in recommendations.items():
        if user_id not in ground_truth:
            continue
        
        relevant_items = ground_truth[user_id]
        if len(relevant_items) == 0:
            continue
        
        # Take top-k recommendations
        top_k_recs = rec_items[:k]
        
        # Count relevant items in top-k
        n_relevant = len(set(top_k_recs) & relevant_items)
        recall = n_relevant / len(relevant_items)
        recalls.append(recall)
    
    return np.mean(recalls) if recalls else 0.0


def f1_score_at_k(
    recommendations: Dict[int, np.ndarray],
    ground_truth: Dict[int, set],
    k: int = 10
) -> float:
    """
    Calculate F1-Score@K (harmonic mean of Precision and Recall)
    
    Args:
        recommendations: Dict mapping user_id to recommended item array
        ground_truth: Dict mapping user_id to set of relevant items
        k: Top-K items to consider
        
    Returns:
        Average F1@K across all users
    """
    precision = precision_at_k(recommendations, ground_truth, k)
    recall = recall_at_k(recommendations, ground_truth, k)
    
    if precision + recall == 0:
        return 0.0
    
    return 2 * (precision * recall) / (precision + recall)


def ndcg_at_k(
    recommendations: Dict[int, np.ndarray],
    ground_truth: Dict[int, set],
    k: int = 10
) -> float:
    """
    Calculate Normalized Discounted Cumulative Gain@K
    
    NDCG considers the position of relevant items in the recommendation list.
    
    Args:
        recommendations: Dict mapping user_id to recommended item array
        ground_truth: Dict mapping user_id to set of relevant items
        k: Top-K items to consider
        
    Returns:
        Average NDCG@K across all users
    """
    ndcgs = []
    
    for user_id, rec_items in recommendations.items():
        if user_id not in ground_truth:
            continue
        
        relevant_items = ground_truth[user_id]
        if len(relevant_items) == 0:
            continue
        
        # Take top-k recommendations
        top_k_recs = rec_items[:k]
        
        # Calculate DCG
        dcg = 0.0
        for i, item in enumerate(top_k_recs):
            if item in relevant_items:
                # Relevance = 1 for binary relevance
                dcg += 1.0 / np.log2(i + 2)  # +2 because positions start at 0
        
        # Calculate IDCG (ideal DCG)
        idcg = 0.0
        for i in range(min(len(relevant_items), k)):
            idcg += 1.0 / np.log2(i + 2)
        
        # NDCG
        ndcg = dcg / idcg if idcg > 0 else 0.0
        ndcgs.append(ndcg)
    
    return np.mean(ndcgs) if ndcgs else 0.0


def map_at_k(
    recommendations: Dict[int, np.ndarray],
    ground_truth: Dict[int, set],
    k: int = 10
) -> float:
    """
    Calculate Mean Average Precision@K
    
    MAP considers both precision and the position of relevant items.
    
    Args:
        recommendations: Dict mapping user_id to recommended item array
        ground_truth: Dict mapping user_id to set of relevant items
        k: Top-K items to consider
        
    Returns:
        Mean Average Precision@K
    """
    average_precisions = []
    
    for user_id, rec_items in recommendations.items():
        if user_id not in ground_truth:
            continue
        
        relevant_items = ground_truth[user_id]
        if len(relevant_items) == 0:
            continue
        
        # Take top-k recommendations
        top_k_recs = rec_items[:k]
        
        # Calculate AP
        n_relevant_found = 0
        precision_sum = 0.0
        
        for i, item in enumerate(top_k_recs):
            if item in relevant_items:
                n_relevant_found += 1
                precision_at_i = n_relevant_found / (i + 1)
                precision_sum += precision_at_i
        
        ap = precision_sum / min(len(relevant_items), k) if n_relevant_found > 0 else 0.0
        average_precisions.append(ap)
    
    return np.mean(average_precisions) if average_precisions else 0.0


def hit_rate_at_k(
    recommendations: Dict[int, np.ndarray],
    ground_truth: Dict[int, set],
    k: int = 10
) -> float:
    """
    Calculate Hit Rate@K
    
    Percentage of users who have at least one relevant item in top-K.
    
    Args:
        recommendations: Dict mapping user_id to recommended item array
        ground_truth: Dict mapping user_id to set of relevant items
        k: Top-K items to consider
        
    Returns:
        Hit Rate@K
    """
    hits = 0
    total = 0
    
    for user_id, rec_items in recommendations.items():
        if user_id not in ground_truth:
            continue
        
        relevant_items = ground_truth[user_id]
        if len(relevant_items) == 0:
            continue
        
        # Take top-k recommendations
        top_k_recs = rec_items[:k]
        
        # Check if any relevant item is in top-k
        if len(set(top_k_recs) & relevant_items) > 0:
            hits += 1
        total += 1
    
    return hits / total if total > 0 else 0.0


def coverage(
    recommendations: Dict[int, np.ndarray],
    n_items: int,
    k: int = 10
) -> float:
    """
    Calculate catalog coverage
    
    Percentage of items that appear in at least one recommendation list.
    
    Args:
        recommendations: Dict mapping user_id to recommended item array
        n_items: Total number of items in catalog
        k: Top-K items to consider
        
    Returns:
        Coverage (0-1)
    """
    recommended_items = set()
    
    for rec_items in recommendations.values():
        top_k_recs = rec_items[:k]
        recommended_items.update(top_k_recs)
    
    return len(recommended_items) / n_items


def diversity(
    recommendations: Dict[int, np.ndarray],
    item_similarity_matrix: np.ndarray,
    k: int = 10
) -> float:
    """
    Calculate intra-list diversity
    
    Average dissimilarity between items in each recommendation list.
    
    Args:
        recommendations: Dict mapping user_id to recommended item array
        item_similarity_matrix: Item-item similarity matrix (N_items × N_items)
        k: Top-K items to consider
        
    Returns:
        Average diversity score (0-1)
    """
    diversities = []
    
    for rec_items in recommendations.values():
        top_k_recs = rec_items[:k]
        
        if len(top_k_recs) < 2:
            continue
        
        # Calculate pairwise dissimilarity
        dissimilarities = []
        for i in range(len(top_k_recs)):
            for j in range(i + 1, len(top_k_recs)):
                item_i, item_j = top_k_recs[i], top_k_recs[j]
                similarity = item_similarity_matrix[item_i, item_j]
                dissimilarity = 1 - similarity
                dissimilarities.append(dissimilarity)
        
        avg_dissimilarity = np.mean(dissimilarities)
        diversities.append(avg_dissimilarity)
    
    return np.mean(diversities) if diversities else 0.0


def novelty(
    recommendations: Dict[int, np.ndarray],
    item_popularity: np.ndarray,
    k: int = 10
) -> float:
    """
    Calculate novelty (recommending less popular items)
    
    Args:
        recommendations: Dict mapping user_id to recommended item array
        item_popularity: Popularity scores for each item
        k: Top-K items to consider
        
    Returns:
        Average novelty score
    """
    novelties = []
    
    for rec_items in recommendations.values():
        top_k_recs = rec_items[:k]
        
        # Novelty = -log(popularity)
        item_novelties = -np.log(item_popularity[top_k_recs] + 1e-10)
        avg_novelty = np.mean(item_novelties)
        novelties.append(avg_novelty)
    
    return np.mean(novelties) if novelties else 0.0


def evaluate_recommendations(
    recommendations: Dict[int, np.ndarray],
    ground_truth: Dict[int, set],
    k: int = 10,
    n_items: Optional[int] = None,
    item_similarity_matrix: Optional[np.ndarray] = None,
    item_popularity: Optional[np.ndarray] = None
) -> Dict[str, float]:
    """
    Comprehensive evaluation of recommendations
    
    Args:
        recommendations: Dict mapping user_id to recommended item array
        ground_truth: Dict mapping user_id to set of relevant items
        k: Top-K items to consider
        n_items: Total number of items (for coverage)
        item_similarity_matrix: For diversity calculation
        item_popularity: For novelty calculation
        
    Returns:
        Dictionary of metric names and values
        
    Example:
        >>> metrics = evaluate_recommendations(
        ...     recommendations=recs,
        ...     ground_truth=test_data,
        ...     k=10
        ... )
        >>> print(f"Precision@10: {metrics['precision@10']:.4f}")
    """
    metrics = {}
    
    # Ranking metrics
    metrics[f'precision@{k}'] = precision_at_k(recommendations, ground_truth, k)
    metrics[f'recall@{k}'] = recall_at_k(recommendations, ground_truth, k)
    metrics[f'f1@{k}'] = f1_score_at_k(recommendations, ground_truth, k)
    metrics[f'ndcg@{k}'] = ndcg_at_k(recommendations, ground_truth, k)
    metrics[f'map@{k}'] = map_at_k(recommendations, ground_truth, k)
    metrics[f'hit_rate@{k}'] = hit_rate_at_k(recommendations, ground_truth, k)
    
    # Coverage
    if n_items is not None:
        metrics['coverage'] = coverage(recommendations, n_items, k)
    
    # Diversity
    if item_similarity_matrix is not None:
        metrics['diversity'] = diversity(recommendations, item_similarity_matrix, k)
    
    # Novelty
    if item_popularity is not None:
        metrics['novelty'] = novelty(recommendations, item_popularity, k)
    
    return metrics


def print_metrics(metrics: Dict[str, float], title: str = "Evaluation Metrics"):
    """
    Pretty print evaluation metrics
    
    Args:
        metrics: Dictionary of metric names and values
        title: Title for the output
    """
    print(f"\n{'='*50}")
    print(f"{title:^50}")
    print(f"{'='*50}")
    
    for metric_name, value in sorted(metrics.items()):
        print(f"{metric_name:.<30} {value:>8.4f}")
    
    print(f"{'='*50}\n")
