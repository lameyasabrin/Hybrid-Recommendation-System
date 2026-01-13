"""
Recommendation System Package

A production-ready hybrid recommendation system implementing
content-based and user-based collaborative filtering.

Author: Your Name
License: MIT
"""

__version__ = "1.0.0"
__author__ = "Your Name"
__email__ = "your.email@example.com"

from src.models.content_based import ContentBasedRecommender
from src.models.user_based import UserBasedRecommender

__all__ = [
    "ContentBasedRecommender",
    "UserBasedRecommender",
]
