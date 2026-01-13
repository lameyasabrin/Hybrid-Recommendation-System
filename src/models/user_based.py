"""
User-Based Collaborative Filtering Recommendation System

This module implements a user-based collaborative filtering recommender that
finds similar users based on interaction patterns and recommends items
that similar users have liked.

Key Features:
- Multiple similarity metrics (cosine, pearson, jaccard)
- Efficient sparse matrix support
- K-nearest neighbors approach
- Parallel computation

Author: Your Name
Date: January 2025
"""

import numpy as np
from typing import List, Tuple, Optional, Dict, Union
from scipy.sparse import csr_matrix, issparse
from sklearn.metrics.pairwise import cosine_similarity, pairwise_distances
from joblib import Parallel, delayed
import warnings


class UserBasedRecommender:
    """
    User-Based Collaborative Filtering Recommender System
    
    Finds similar users based on their interaction patterns and recommends
    items that similar users have liked but the target user hasn't seen yet.
    
    Attributes:
        interaction_matrix: User-item interaction matrix (N_users × N_items)
        k_neighbors: Number of similar users to consider
        similarity_metric: Metric for computing user similarity
        n_jobs: Number of parallel jobs
    
    Example:
        >>> import numpy as np
        >>> interactions = np.random.randint(0, 2, (1000, 5000))
        >>> recommender = UserBasedRecommender(interactions, k_neighbors=50)
        >>> recs = recommender.recommend(user_id=0, top_k=10)
    """
    
    def __init__(
        self,
        interaction_matrix: Union[np.ndarray, csr_matrix],
        k_neighbors: int = 50,
        similarity_metric: str = 'cosine',
        n_jobs: int = -1,
        min_common_items: int = 3,
        precompute_similarities: bool = False
    ):
        """
        Initialize User-Based Collaborative Filtering Recommender
        
        Args:
            interaction_matrix: User-item interactions (N_users × N_items)
                                Can be binary (0/1) or ratings (e.g., 1-5)
            k_neighbors: Number of similar users to consider (default: 50)
            similarity_metric: 'cosine', 'pearson', or 'jaccard' (default: 'cosine')
            n_jobs: Number of parallel jobs, -1 for all cores (default: -1)
            min_common_items: Minimum common items for similarity (default: 3)
            precompute_similarities: Precompute all similarities (default: False)
        
        Raises:
            ValueError: If similarity_metric is not supported
        """
        if similarity_metric not in ['cosine', 'pearson', 'jaccard']:
            raise ValueError(
                f"Similarity metric '{similarity_metric}' not supported. "
                f"Choose from: 'cosine', 'pearson', 'jaccard'"
            )
        
        # Convert to sparse matrix if dense
        if not issparse(interaction_matrix):
            if interaction_matrix.size > 1e7:  # > 10M elements
                warnings.warn(
                    "Large dense matrix detected. Converting to sparse format."
                )
            self.interaction_matrix = csr_matrix(interaction_matrix)
        else:
            self.interaction_matrix = interaction_matrix
        
        self.n_users, self.n_items = self.interaction_matrix.shape
        self.k_neighbors = min(k_neighbors, self.n_users - 1)
        self.similarity_metric = similarity_metric
        self.n_jobs = n_jobs
        self.min_common_items = min_common_items
        
        # User similarity matrix (computed on-demand or precomputed)
        self.similarity_matrix = None
        if precompute_similarities:
            print("Precomputing user similarities...")
            self._precompute_similarities()
        
        # Cache for user neighborhoods
        self._neighborhood_cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        
        print(f"✓ Initialized UserBasedRecommender")
        print(f"  Users: {self.n_users:,}")
        print(f"  Items: {self.n_items:,}")
        print(f"  K neighbors: {self.k_neighbors}")
        print(f"  Similarity metric: {similarity_metric}")
        print(f"  Sparsity: {self._compute_sparsity():.2%}")
    
    def _compute_sparsity(self) -> float:
        """Compute sparsity of interaction matrix"""
        total_elements = self.n_users * self.n_items
        non_zero = self.interaction_matrix.nnz
        return 1 - (non_zero / total_elements)
    
    def _precompute_similarities(self):
        """Precompute full user similarity matrix"""
        if self.similarity_metric == 'cosine':
            self.similarity_matrix = cosine_similarity(
                self.interaction_matrix,
                dense_output=False
            )
        elif self.similarity_metric == 'pearson':
            # Center the data
            row_means = np.array(
                self.interaction_matrix.mean(axis=1)
            ).flatten()
            centered = self.interaction_matrix.copy()
            centered.data -= np.repeat(row_means, np.diff(centered.indptr))
            self.similarity_matrix = cosine_similarity(
                centered,
                dense_output=False
            )
        elif self.similarity_metric == 'jaccard':
            # Binary jaccard
            binary_matrix = (self.interaction_matrix > 0).astype(float)
            intersection = binary_matrix @ binary_matrix.T
            row_sums = np.array(binary_matrix.sum(axis=1)).flatten()
            union = row_sums[:, None] + row_sums[None, :] - intersection
            self.similarity_matrix = intersection / (union + 1e-10)
        
        # Set diagonal to 0 (user shouldn't be similar to themselves)
        self.similarity_matrix.setdiag(0)
        print("✓ User similarities precomputed")
    
    def _compute_user_similarity(
        self,
        user_id: int
    ) -> np.ndarray:
        """
        Compute similarity between target user and all other users
        
        Args:
            user_id: Target user ID
            
        Returns:
            Similarity scores for all users
        """
        if self.similarity_matrix is not None:
            # Use precomputed similarities
            if issparse(self.similarity_matrix):
                return np.array(
                    self.similarity_matrix[user_id].toarray()
                ).flatten()
            else:
                return self.similarity_matrix[user_id]
        
        # Compute on-demand
        user_vector = self.interaction_matrix[user_id]
        
        if self.similarity_metric == 'cosine':
            similarities = cosine_similarity(
                user_vector,
                self.interaction_matrix
            ).flatten()
        
        elif self.similarity_metric == 'pearson':
            # Center both vectors
            user_mean = user_vector.mean()
            all_means = np.array(
                self.interaction_matrix.mean(axis=1)
            ).flatten()
            
            user_centered = user_vector.toarray().flatten() - user_mean
            all_centered = self.interaction_matrix.toarray() - all_means[:, None]
            
            similarities = cosine_similarity(
                user_centered.reshape(1, -1),
                all_centered
            ).flatten()
        
        elif self.similarity_metric == 'jaccard':
            # Binary jaccard similarity
            user_items = set(user_vector.nonzero()[1])
            similarities = np.zeros(self.n_users)
            
            for i in range(self.n_users):
                if i == user_id:
                    continue
                other_items = set(self.interaction_matrix[i].nonzero()[1])
                
                if len(user_items) == 0 or len(other_items) == 0:
                    similarities[i] = 0
                else:
                    intersection = len(user_items & other_items)
                    union = len(user_items | other_items)
                    similarities[i] = intersection / union if union > 0 else 0
        
        # Set self-similarity to 0
        similarities[user_id] = 0
        
        return similarities
    
    def find_similar_users(
        self,
        user_id: int,
        k: Optional[int] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Find K most similar users to a given user
        
        Args:
            user_id: Target user ID
            k: Number of similar users (default: self.k_neighbors)
            
        Returns:
            Tuple of (similar_user_ids, similarity_scores)
            
        Example:
            >>> similar_users, scores = recommender.find_similar_users(
            ...     user_id=0, k=10
            ... )
        """
        if user_id < 0 or user_id >= self.n_users:
            raise ValueError(f"User ID {user_id} out of range")
        
        # Check cache
        if user_id in self._neighborhood_cache:
            cached_users, cached_scores = self._neighborhood_cache[user_id]
            if k is None or k == self.k_neighbors:
                return cached_users, cached_scores
            elif k <= len(cached_users):
                return cached_users[:k], cached_scores[:k]
        
        k = k or self.k_neighbors
        
        # Compute similarities
        similarities = self._compute_user_similarity(user_id)
        
        # Get top-K
        k_actual = min(k, self.n_users - 1)
        top_indices = np.argpartition(similarities, -k_actual)[-k_actual:]
        top_indices = top_indices[np.argsort(similarities[top_indices])][::-1]
        top_scores = similarities[top_indices]
        
        # Cache if using default k
        if k == self.k_neighbors:
            self._neighborhood_cache[user_id] = (top_indices, top_scores)
        
        return top_indices, top_scores
    
    def recommend(
        self,
        user_id: int,
        top_k: int = 10,
        exclude_seen: bool = True,
        return_scores: bool = False
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """
        Generate top-K recommendations for a user
        
        Args:
            user_id: User ID
            top_k: Number of recommendations (default: 10)
            exclude_seen: Exclude items user has already interacted with (default: True)
            return_scores: Return prediction scores (default: False)
            
        Returns:
            Item IDs (and optionally scores) for top-K recommendations
            
        Example:
            >>> recs = recommender.recommend(user_id=0, top_k=10)
            >>> recs, scores = recommender.recommend(
            ...     user_id=0, top_k=10, return_scores=True
            ... )
        """
        if user_id < 0 or user_id >= self.n_users:
            raise ValueError(f"User ID {user_id} out of range")
        
        # Find similar users
        similar_users, similarity_scores = self.find_similar_users(user_id)
        
        # Filter users with low similarity
        valid_mask = similarity_scores > 0
        similar_users = similar_users[valid_mask]
        similarity_scores = similarity_scores[valid_mask]
        
        if len(similar_users) == 0:
            warnings.warn(f"No similar users found for user {user_id}")
            return np.array([]) if not return_scores else (np.array([]), np.array([]))
        
        # Get items liked by similar users (weighted by similarity)
        similar_users_interactions = self.interaction_matrix[similar_users]
        
        # Weighted sum of interactions
        weighted_scores = (
            similarity_scores[:, None] * similar_users_interactions.toarray()
        ).sum(axis=0)
        
        # Normalize by sum of similarities
        weighted_scores /= (similarity_scores.sum() + 1e-10)
        
        # Exclude items user has already seen
        if exclude_seen:
            user_items = self.interaction_matrix[user_id].nonzero()[1]
            weighted_scores[user_items] = -np.inf
        
        # Get top-K items
        top_k_actual = min(top_k, self.n_items)
        top_indices = np.argpartition(weighted_scores, -top_k_actual)[-top_k_actual:]
        top_indices = top_indices[np.argsort(weighted_scores[top_indices])][::-1]
        
        # Filter out -inf scores
        valid_mask = weighted_scores[top_indices] > -np.inf
        top_indices = top_indices[valid_mask]
        
        if return_scores:
            return top_indices, weighted_scores[top_indices]
        return top_indices
    
    def recommend_batch(
        self,
        user_ids: List[int],
        top_k: int = 10,
        exclude_seen: bool = True
    ) -> Dict[int, np.ndarray]:
        """
        Generate recommendations for multiple users in parallel
        
        Args:
            user_ids: List of user IDs
            top_k: Number of recommendations per user
            exclude_seen: Exclude seen items
            
        Returns:
            Dictionary mapping user_id to recommended item IDs
        """
        def process_user(uid):
            return uid, self.recommend(uid, top_k, exclude_seen)
        
        results = Parallel(n_jobs=self.n_jobs)(
            delayed(process_user)(uid) for uid in user_ids
        )
        
        return dict(results)
    
    def get_user_neighborhood(self, user_id: int) -> Dict[str, any]:
        """
        Get detailed information about a user's neighborhood
        
        Args:
            user_id: User ID
            
        Returns:
            Dictionary with neighborhood statistics
        """
        similar_users, scores = self.find_similar_users(user_id)
        
        # Get items each neighbor has interacted with
        neighbor_items = []
        for neighbor in similar_users:
            items = self.interaction_matrix[neighbor].nonzero()[1]
            neighbor_items.append(len(items))
        
        return {
            'user_id': user_id,
            'n_neighbors': len(similar_users),
            'avg_similarity': scores.mean(),
            'min_similarity': scores.min(),
            'max_similarity': scores.max(),
            'avg_neighbor_items': np.mean(neighbor_items),
            'neighbor_ids': similar_users,
            'similarity_scores': scores
        }
    
    def update_interactions(
        self,
        user_id: int,
        item_id: int,
        rating: float = 1.0
    ):
        """
        Update interaction matrix with new user-item interaction
        
        Args:
            user_id: User ID
            item_id: Item ID
            rating: Interaction rating (default: 1.0)
        """
        if user_id < 0 or user_id >= self.n_users:
            raise ValueError(f"User ID {user_id} out of range")
        if item_id < 0 or item_id >= self.n_items:
            raise ValueError(f"Item ID {item_id} out of range")
        
        self.interaction_matrix[user_id, item_id] = rating
        
        # Invalidate cache for this user
        if user_id in self._neighborhood_cache:
            del self._neighborhood_cache[user_id]
        
        # Invalidate precomputed similarities if they exist
        if self.similarity_matrix is not None:
            warnings.warn(
                "Interaction updated. Precomputed similarities may be outdated. "
                "Consider calling _precompute_similarities() again."
            )
    
    def get_user_stats(self, user_id: int) -> Dict[str, any]:
        """
        Get statistics for a specific user
        
        Args:
            user_id: User ID
            
        Returns:
            Dictionary with user statistics
        """
        user_items = self.interaction_matrix[user_id].nonzero()[1]
        user_ratings = self.interaction_matrix[user_id].data
        
        return {
            'user_id': user_id,
            'n_interactions': len(user_items),
            'avg_rating': user_ratings.mean() if len(user_ratings) > 0 else 0,
            'interacted_items': user_items
        }
    
    def save_model(self, filepath: str):
        """Save model to disk"""
        np.savez_compressed(
            filepath,
            interaction_matrix_data=self.interaction_matrix.data,
            interaction_matrix_indices=self.interaction_matrix.indices,
            interaction_matrix_indptr=self.interaction_matrix.indptr,
            interaction_matrix_shape=self.interaction_matrix.shape,
            k_neighbors=self.k_neighbors,
            similarity_metric=self.similarity_metric,
            n_jobs=self.n_jobs,
            min_common_items=self.min_common_items
        )
        print(f"✓ Model saved to {filepath}")
    
    @classmethod
    def load_model(cls, filepath: str) -> 'UserBasedRecommender':
        """Load model from disk"""
        data = np.load(filepath, allow_pickle=True)
        
        # Reconstruct sparse matrix
        interaction_matrix = csr_matrix(
            (data['interaction_matrix_data'],
             data['interaction_matrix_indices'],
             data['interaction_matrix_indptr']),
            shape=tuple(data['interaction_matrix_shape'])
        )
        
        recommender = cls(
            interaction_matrix=interaction_matrix,
            k_neighbors=int(data['k_neighbors']),
            similarity_metric=str(data['similarity_metric']),
            n_jobs=int(data['n_jobs']),
            min_common_items=int(data['min_common_items'])
        )
        
        print(f"✓ Model loaded from {filepath}")
        return recommender
    
    def __repr__(self) -> str:
        return (
            f"UserBasedRecommender("
            f"n_users={self.n_users}, "
            f"n_items={self.n_items}, "
            f"k_neighbors={self.k_neighbors}, "
            f"similarity={self.similarity_metric})"
        )
