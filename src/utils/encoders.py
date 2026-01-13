"""
Feature Encoders for Recommendation Systems

This module provides various encoders to convert raw features (text, numerical)
into dense embeddings for use in recommendation models.

Supported Encoders:
- TF-IDF: Text-based features
- Sentence Transformers: Semantic embeddings
- Numerical: Standardized numerical features
- Hybrid: Combined text and numerical features

Author: Your Name
Date: January 2025
"""

import numpy as np
from typing import List, Union, Optional
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
import warnings

try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False
    warnings.warn(
        "sentence-transformers not installed. "
        "Install with: pip install sentence-transformers"
    )


class TFIDFEncoder:
    """
    TF-IDF based text encoder
    
    Converts text features into sparse TF-IDF vectors, then optionally
    reduces dimensionality or converts to dense format.
    
    Example:
        >>> encoder = TFIDFEncoder(max_features=512)
        >>> texts = ["laptop gaming", "wireless mouse", ...]
        >>> embeddings = encoder.fit_transform(texts)
    """
    
    def __init__(
        self,
        max_features: int = 1000,
        ngram_range: tuple = (1, 2),
        min_df: int = 2,
        max_df: float = 0.95,
        use_idf: bool = True
    ):
        """
        Initialize TF-IDF encoder
        
        Args:
            max_features: Maximum number of features (default: 1000)
            ngram_range: N-gram range (default: (1, 2))
            min_df: Minimum document frequency (default: 2)
            max_df: Maximum document frequency (default: 0.95)
            use_idf: Use inverse document frequency (default: True)
        """
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            min_df=min_df,
            max_df=max_df,
            use_idf=use_idf,
            lowercase=True,
            strip_accents='unicode'
        )
        self.is_fitted = False
    
    def fit(self, texts: List[str]):
        """
        Fit the encoder on text data
        
        Args:
            texts: List of text strings
        """
        self.vectorizer.fit(texts)
        self.is_fitted = True
        print(f"✓ TF-IDF fitted with {len(self.vectorizer.vocabulary_)} features")
        return self
    
    def transform(self, texts: List[str]) -> np.ndarray:
        """
        Transform texts to TF-IDF embeddings
        
        Args:
            texts: List of text strings
            
        Returns:
            Dense embeddings matrix (N × D)
        """
        if not self.is_fitted:
            raise ValueError("Encoder must be fitted first. Call fit() or fit_transform()")
        
        sparse_matrix = self.vectorizer.transform(texts)
        return sparse_matrix.toarray()
    
    def fit_transform(self, texts: List[str]) -> np.ndarray:
        """
        Fit encoder and transform in one step
        
        Args:
            texts: List of text strings
            
        Returns:
            Dense embeddings matrix (N × D)
        """
        self.fit(texts)
        return self.transform(texts)
    
    def get_feature_names(self) -> List[str]:
        """Get feature names (vocabulary)"""
        if not self.is_fitted:
            raise ValueError("Encoder must be fitted first")
        return self.vectorizer.get_feature_names_out().tolist()


class SentenceTransformerEncoder:
    """
    Sentence Transformer based encoder
    
    Uses pre-trained language models to create semantic embeddings
    with better understanding of context and meaning.
    
    Example:
        >>> encoder = SentenceTransformerEncoder(model_name='all-MiniLM-L6-v2')
        >>> texts = ["laptop gaming", "wireless mouse"]
        >>> embeddings = encoder.encode(texts)
    """
    
    def __init__(
        self,
        model_name: str = 'all-MiniLM-L6-v2',
        device: Optional[str] = None,
        batch_size: int = 32
    ):
        """
        Initialize Sentence Transformer encoder
        
        Args:
            model_name: Name of the model (default: 'all-MiniLM-L6-v2')
            device: Device to use ('cuda', 'cpu', or None for auto)
            batch_size: Batch size for encoding (default: 32)
        
        Raises:
            ImportError: If sentence-transformers is not installed
        """
        if not SENTENCE_TRANSFORMERS_AVAILABLE:
            raise ImportError(
                "sentence-transformers is required. "
                "Install with: pip install sentence-transformers"
            )
        
        self.model_name = model_name
        self.batch_size = batch_size
        self.model = SentenceTransformer(model_name, device=device)
        self.embedding_dim = self.model.get_sentence_embedding_dimension()
        
        print(f"✓ Loaded SentenceTransformer: {model_name}")
        print(f"  Embedding dimension: {self.embedding_dim}")
    
    def encode(
        self,
        texts: List[str],
        show_progress: bool = True,
        normalize_embeddings: bool = True
    ) -> np.ndarray:
        """
        Encode texts to semantic embeddings
        
        Args:
            texts: List of text strings
            show_progress: Show progress bar (default: True)
            normalize_embeddings: L2 normalize embeddings (default: True)
            
        Returns:
            Dense embeddings matrix (N × D)
        """
        embeddings = self.model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=show_progress,
            normalize_embeddings=normalize_embeddings,
            convert_to_numpy=True
        )
        return embeddings
    
    # Alias for consistency with other encoders
    fit_transform = encode


class NumericalEncoder:
    """
    Numerical feature encoder
    
    Standardizes numerical features using z-score normalization.
    
    Example:
        >>> encoder = NumericalEncoder()
        >>> features = np.array([[1.0, 2.0], [3.0, 4.0]])
        >>> embeddings = encoder.fit_transform(features)
    """
    
    def __init__(self, with_mean: bool = True, with_std: bool = True):
        """
        Initialize numerical encoder
        
        Args:
            with_mean: Center data to mean=0 (default: True)
            with_std: Scale data to std=1 (default: True)
        """
        self.scaler = StandardScaler(with_mean=with_mean, with_std=with_std)
        self.is_fitted = False
    
    def fit(self, features: np.ndarray):
        """
        Fit the encoder on numerical features
        
        Args:
            features: Numerical features (N × D)
        """
        self.scaler.fit(features)
        self.is_fitted = True
        print(f"✓ Numerical encoder fitted on {features.shape[1]} features")
        return self
    
    def transform(self, features: np.ndarray) -> np.ndarray:
        """
        Transform numerical features
        
        Args:
            features: Numerical features (N × D)
            
        Returns:
            Standardized features (N × D)
        """
        if not self.is_fitted:
            raise ValueError("Encoder must be fitted first")
        
        return self.scaler.transform(features)
    
    def fit_transform(self, features: np.ndarray) -> np.ndarray:
        """
        Fit and transform in one step
        
        Args:
            features: Numerical features (N × D)
            
        Returns:
            Standardized features (N × D)
        """
        self.fit(features)
        return self.transform(features)


class HybridEncoder:
    """
    Hybrid encoder combining text and numerical features
    
    Concatenates text embeddings and numerical features into
    a single unified representation.
    
    Example:
        >>> encoder = HybridEncoder(
        ...     text_encoder='tfidf',
        ...     text_weight=0.7,
        ...     numerical_weight=0.3
        ... )
        >>> texts = ["laptop", "mouse"]
        >>> numerical = np.array([[1.0, 2.0], [3.0, 4.0]])
        >>> embeddings = encoder.fit_transform(texts, numerical)
    """
    
    def __init__(
        self,
        text_encoder: str = 'tfidf',
        text_weight: float = 0.5,
        numerical_weight: float = 0.5,
        **encoder_kwargs
    ):
        """
        Initialize hybrid encoder
        
        Args:
            text_encoder: 'tfidf' or 'sentence-transformer'
            text_weight: Weight for text features (default: 0.5)
            numerical_weight: Weight for numerical features (default: 0.5)
            **encoder_kwargs: Additional arguments for text encoder
        """
        if text_encoder == 'tfidf':
            self.text_encoder = TFIDFEncoder(**encoder_kwargs)
        elif text_encoder == 'sentence-transformer':
            self.text_encoder = SentenceTransformerEncoder(**encoder_kwargs)
        else:
            raise ValueError(f"Unknown text encoder: {text_encoder}")
        
        self.numerical_encoder = NumericalEncoder()
        self.text_weight = text_weight
        self.numerical_weight = numerical_weight
        self.is_fitted = False
    
    def fit_transform(
        self,
        texts: List[str],
        numerical_features: np.ndarray
    ) -> np.ndarray:
        """
        Fit and transform both text and numerical features
        
        Args:
            texts: List of text strings
            numerical_features: Numerical features (N × D)
            
        Returns:
            Combined embeddings (N × D_combined)
        """
        # Encode text
        if isinstance(self.text_encoder, TFIDFEncoder):
            text_embeddings = self.text_encoder.fit_transform(texts)
        else:
            text_embeddings = self.text_encoder.encode(texts)
        
        # Encode numerical
        numerical_embeddings = self.numerical_encoder.fit_transform(numerical_features)
        
        # Weight and concatenate
        text_embeddings = text_embeddings * self.text_weight
        numerical_embeddings = numerical_embeddings * self.numerical_weight
        
        combined = np.concatenate([text_embeddings, numerical_embeddings], axis=1)
        
        self.is_fitted = True
        print(f"✓ Hybrid encoder fitted")
        print(f"  Text dim: {text_embeddings.shape[1]}")
        print(f"  Numerical dim: {numerical_embeddings.shape[1]}")
        print(f"  Combined dim: {combined.shape[1]}")
        
        return combined


def create_user_embeddings_from_purchases(
    user_purchases: dict,
    product_embeddings: np.ndarray,
    aggregation: str = 'mean'
) -> np.ndarray:
    """
    Create user embeddings from their purchase history
    
    Args:
        user_purchases: Dict mapping user_id to list of product_ids
        product_embeddings: Product embeddings (N_products × D)
        aggregation: 'mean', 'sum', or 'max' (default: 'mean')
        
    Returns:
        User embeddings (N_users × D)
        
    Example:
        >>> purchases = {0: [1, 5, 10], 1: [2, 3], 2: [4]}
        >>> product_emb = np.random.randn(20, 128)
        >>> user_emb = create_user_embeddings_from_purchases(
        ...     purchases, product_emb
        ... )
    """
    n_users = len(user_purchases)
    embedding_dim = product_embeddings.shape[1]
    user_embeddings = np.zeros((n_users, embedding_dim))
    
    for user_id, product_ids in user_purchases.items():
        if len(product_ids) == 0:
            continue
        
        purchased_embeddings = product_embeddings[product_ids]
        
        if aggregation == 'mean':
            user_embeddings[user_id] = purchased_embeddings.mean(axis=0)
        elif aggregation == 'sum':
            user_embeddings[user_id] = purchased_embeddings.sum(axis=0)
        elif aggregation == 'max':
            user_embeddings[user_id] = purchased_embeddings.max(axis=0)
        else:
            raise ValueError(f"Unknown aggregation: {aggregation}")
    
    return user_embeddings
