"""
Content-Based Recommendation System

This module implements a content-based filtering recommender that uses
product and user embeddings to generate personalized recommendations.

Key Features:
- Memory-efficient batch processing
- Parallel computation across CPU cores
- Deterministic results with seed control
- Flexible embedding support (TF-IDF, SBERT, custom)

Author: Your Name
Date: January 2025
"""

import numpy as np
from typing import List, Tuple, Optional, Dict, Union
from joblib import Parallel, delayed
import warnings
from sklearn.metrics.pairwise import cosine_similarity


class ContentBasedRecommender:
    """
    Content-Based Filtering Recommender System
    
    Uses user and product embeddings to compute similarity scores and generate
    personalized recommendations based on content features.
    
    Attributes:
        user_embeddings (np.ndarray): User feature embeddings (N_users × D)
        product_embeddings (np.ndarray): Product feature embeddings (N_products × D)
        batch_size (int): Size of batches for similarity computation
        n_jobs (int): Number of parallel jobs (-1 for all cores)
        random_state (int): Random seed for reproducibility
    
    Example:
        >>> import numpy as np
        >>> user_emb = np.random.randn(1000, 128)
        >>> prod_emb = np.random.randn(5000, 128)
        >>> recommender = ContentBasedRecommender(user_emb, prod_emb)
        >>> recs = recommender.recommend(user_id=0, top_k=10)
    """
    
    def __init__(
        self,
        user_embeddings: np.ndarray,
        product_embeddings: np.ndarray,
        batch_size: int = 1000,
        n_jobs: int = -1,
        random_state: int = 42,
        normalize_embeddings: bool = True
    ):
        """
        Initialize the Content-Based Recommender
        
        Args:
            user_embeddings: User feature embeddings (N_users × D)
            product_embeddings: Product feature embeddings (N_products × D)
            batch_size: Batch size for processing (default: 1000)
            n_jobs: Number of parallel jobs, -1 for all cores (default: -1)
            random_state: Random seed for reproducibility (default: 42)
            normalize_embeddings: Whether to L2 normalize embeddings (default: True)
        
        Raises:
            ValueError: If embedding dimensions don't match
        """
        # Validate inputs
        if user_embeddings.shape[1] != product_embeddings.shape[1]:
            raise ValueError(
                f"Embedding dimensions must match. "
                f"User: {user_embeddings.shape[1]}, "
                f"Product: {product_embeddings.shape[1]}"
            )
        
        self.n_users = user_embeddings.shape[0]
        self.n_products = product_embeddings.shape[0]
        self.embedding_dim = user_embeddings.shape[1]
        
        # Normalize embeddings for faster cosine similarity
        if normalize_embeddings:
            self.user_embeddings = self._normalize_embeddings(user_embeddings)
            self.product_embeddings = self._normalize_embeddings(product_embeddings)
        else:
            self.user_embeddings = user_embeddings
            self.product_embeddings = product_embeddings
        
        self.batch_size = batch_size
        self.n_jobs = n_jobs
        self.random_state = random_state
        
        # Set random seed
        np.random.seed(random_state)
        
        # User interaction history (for excluding seen items)
        self.user_history: Dict[int, set] = {}
        
        print(f"✓ Initialized ContentBasedRecommender")
        print(f"  Users: {self.n_users:,}")
        print(f"  Products: {self.n_products:,}")
        print(f"  Embedding dimension: {self.embedding_dim}")
        print(f"  Batch size: {self.batch_size}")
        print(f"  Parallel jobs: {self.n_jobs}")
    
    @staticmethod
    def _normalize_embeddings(embeddings: np.ndarray) -> np.ndarray:
        """
        L2 normalize embeddings for cosine similarity
        
        Args:
            embeddings: Input embeddings
            
        Returns:
            Normalized embeddings
        """
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms[norms == 0] = 1  # Avoid division by zero
        return embeddings / norms
    
    def _compute_similarity_batch(
        self,
        user_batch_indices: np.ndarray
    ) -> np.ndarray:
        """
        Compute similarity scores for a batch of users
        
        Args:
            user_batch_indices: Indices of users in this batch
            
        Returns:
            Similarity matrix (batch_size × N_products)
        """
        user_batch = self.user_embeddings[user_batch_indices]
        # Since embeddings are normalized, dot product = cosine similarity
        similarities = user_batch @ self.product_embeddings.T
        return similarities
    
    def recommend(
        self,
        user_id: int,
        top_k: int = 10,
        exclude_seen: bool = True,
        return_scores: bool = False
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """
        Generate top-K recommendations for a single user
        
        Args:
            user_id: User ID (0-indexed)
            top_k: Number of recommendations to return (default: 10)
            exclude_seen: Whether to exclude previously seen items (default: True)
            return_scores: Whether to return similarity scores (default: False)
            
        Returns:
            Product IDs (and optionally scores) for top-K recommendations
            
        Example:
            >>> recs = recommender.recommend(user_id=0, top_k=5)
            >>> recs_with_scores = recommender.recommend(
            ...     user_id=0, top_k=5, return_scores=True
            ... )
        """
        if user_id < 0 or user_id >= self.n_users:
            raise ValueError(f"User ID {user_id} out of range [0, {self.n_users})")
        
        # Compute similarities for this user
        user_emb = self.user_embeddings[user_id:user_id+1]
        similarities = (user_emb @ self.product_embeddings.T).flatten()
        
        # Exclude seen items if requested
        if exclude_seen and user_id in self.user_history:
            seen_items = list(self.user_history[user_id])
            similarities[seen_items] = -np.inf
        
        # Get top-K indices
        top_k_actual = min(top_k, self.n_products)
        top_indices = np.argpartition(similarities, -top_k_actual)[-top_k_actual:]
        top_indices = top_indices[np.argsort(similarities[top_indices])][::-1]
        
        if return_scores:
            return top_indices, similarities[top_indices]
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
            top_k: Number of recommendations per user (default: 10)
            exclude_seen: Whether to exclude previously seen items (default: True)
            
        Returns:
            Dictionary mapping user_id to recommended product IDs
            
        Example:
            >>> recs = recommender.recommend_batch(
            ...     user_ids=[0, 1, 2, 3], top_k=10
            ... )
        """
        # Validate user IDs
        user_ids = np.array(user_ids)
        if np.any(user_ids < 0) or np.any(user_ids >= self.n_users):
            raise ValueError("Some user IDs are out of range")
        
        # Process in batches with parallel execution
        def process_batch(batch_ids):
            return {
                uid: self.recommend(uid, top_k, exclude_seen, return_scores=False)
                for uid in batch_ids
            }
        
        # Split into batches
        n_batches = int(np.ceil(len(user_ids) / self.batch_size))
        batches = np.array_split(user_ids, n_batches)
        
        # Parallel processing
        results = Parallel(n_jobs=self.n_jobs)(
            delayed(process_batch)(batch) for batch in batches
        )
        
        # Merge results
        recommendations = {}
        for batch_result in results:
            recommendations.update(batch_result)
        
        return recommendations
    
    def get_similar_items(
        self,
        item_id: int,
        top_k: int = 10,
        return_scores: bool = False
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """
        Find items similar to a given item
        
        Args:
            item_id: Product ID (0-indexed)
            top_k: Number of similar items to return (default: 10)
            return_scores: Whether to return similarity scores (default: False)
            
        Returns:
            Product IDs (and optionally scores) for most similar items
            
        Example:
            >>> similar = recommender.get_similar_items(item_id=100, top_k=5)
        """
        if item_id < 0 or item_id >= self.n_products:
            raise ValueError(f"Item ID {item_id} out of range [0, {self.n_products})")
        
        # Compute similarities
        item_emb = self.product_embeddings[item_id:item_id+1]
        similarities = (item_emb @ self.product_embeddings.T).flatten()
        
        # Exclude the item itself
        similarities[item_id] = -np.inf
        
        # Get top-K
        top_k_actual = min(top_k, self.n_products - 1)
        top_indices = np.argpartition(similarities, -top_k_actual)[-top_k_actual:]
        top_indices = top_indices[np.argsort(similarities[top_indices])][::-1]
        
        if return_scores:
            return top_indices, similarities[top_indices]
        return top_indices
    
    def update_user_history(
        self,
        user_id: int,
        item_ids: Union[int, List[int]]
    ):
        """
        Update user interaction history
        
        Args:
            user_id: User ID
            item_ids: Single item ID or list of item IDs
            
        Example:
            >>> recommender.update_user_history(user_id=0, item_ids=[1, 5, 10])
        """
        if isinstance(item_ids, int):
            item_ids = [item_ids]
        
        if user_id not in self.user_history:
            self.user_history[user_id] = set()
        
        self.user_history[user_id].update(item_ids)
    
    def get_user_profile(self, user_id: int) -> np.ndarray:
        """
        Get user embedding vector
        
        Args:
            user_id: User ID
            
        Returns:
            User embedding vector
        """
        if user_id < 0 or user_id >= self.n_users:
            raise ValueError(f"User ID {user_id} out of range")
        
        return self.user_embeddings[user_id]
    
    def add_new_user(
        self,
        user_embedding: np.ndarray,
        user_id: Optional[int] = None
    ) -> int:
        """
        Add a new user to the system
        
        Args:
            user_embedding: Embedding vector for the new user (D,)
            user_id: Optional user ID (default: auto-increment)
            
        Returns:
            Assigned user ID
        """
        if user_embedding.shape[0] != self.embedding_dim:
            raise ValueError(
                f"Embedding dimension mismatch. "
                f"Expected {self.embedding_dim}, got {user_embedding.shape[0]}"
            )
        
        # Normalize if needed
        user_embedding = self._normalize_embeddings(user_embedding.reshape(1, -1))
        
        # Append to embeddings
        self.user_embeddings = np.vstack([self.user_embeddings, user_embedding])
        
        if user_id is None:
            user_id = self.n_users
        
        self.n_users += 1
        return user_id
    
    def save_model(self, filepath: str):
        """
        Save model state to disk
        
        Args:
            filepath: Path to save the model
        """
        np.savez_compressed(
            filepath,
            user_embeddings=self.user_embeddings,
            product_embeddings=self.product_embeddings,
            n_users=self.n_users,
            n_products=self.n_products,
            embedding_dim=self.embedding_dim,
            batch_size=self.batch_size,
            n_jobs=self.n_jobs,
            random_state=self.random_state
        )
        print(f"✓ Model saved to {filepath}")
    
    @classmethod
    def load_model(cls, filepath: str) -> 'ContentBasedRecommender':
        """
        Load model from disk
        
        Args:
            filepath: Path to the saved model
            
        Returns:
            Loaded ContentBasedRecommender instance
        """
        data = np.load(filepath)
        
        recommender = cls(
            user_embeddings=data['user_embeddings'],
            product_embeddings=data['product_embeddings'],
            batch_size=int(data['batch_size']),
            n_jobs=int(data['n_jobs']),
            random_state=int(data['random_state']),
            normalize_embeddings=False  # Already normalized
        )
        
        print(f"✓ Model loaded from {filepath}")
        return recommender
    
    def __repr__(self) -> str:
        return (
            f"ContentBasedRecommender("
            f"n_users={self.n_users}, "
            f"n_products={self.n_products}, "
            f"embedding_dim={self.embedding_dim})"
        )
