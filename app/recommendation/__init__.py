"""
个性化推荐模块
=============
包含协同过滤算法和情绪驱动的内容推荐引擎
"""

from app.recommendation.recommender import HybridRecommender, RecommendationResult
from app.recommendation.content_store import ContentStore, ContentItem

__all__ = [
    "HybridRecommender",
    "RecommendationResult",
    "ContentStore",
    "ContentItem"
]
