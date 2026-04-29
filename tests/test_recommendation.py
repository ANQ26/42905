"""
推荐系统测试
===========
测试推荐引擎和内容存储功能
"""
import pytest
from typing import List, Dict
from app.config import Settings
from app.recommendation.content_store import (
    ContentStore, 
    ContentItem, 
    ContentType,
    EmotionMatchType
)
from app.recommendation.recommender import (
    HybridRecommender,
    CollaborativeFiltering,
    UserProfile,
    RecommendationResult
)


class TestContentStore:
    """内容存储测试"""
    
    def test_initialization(self, content_store: ContentStore):
        """测试初始化"""
        assert content_store is not None
        assert len(content_store.get_all()) > 0
    
    def test_add_content(self, content_store: ContentStore):
        """测试添加内容"""
        initial_count = len(content_store.get_all())
        
        new_content = ContentItem(
            id="test_content_001",
            title="测试内容",
            content_type=ContentType.READING,
            description="这是一个测试内容",
            suitable_emotions=["happy", "neutral"],
            tags=["测试", "示例"]
        )
        
        content_id = content_store.add_content(new_content)
        
        assert content_id == "test_content_001"
        assert len(content_store.get_all()) == initial_count + 1
        
        retrieved = content_store.get_content("test_content_001")
        assert retrieved is not None
        assert retrieved.title == "测试内容"
    
    def test_remove_content(self, content_store: ContentStore):
        """测试删除内容"""
        test_content = ContentItem(
            id="to_remove_001",
            title="要删除的内容",
            content_type=ContentType.MUSIC,
            suitable_emotions=["happy"]
        )
        content_store.add_content(test_content)
        
        assert content_store.get_content("to_remove_001") is not None
        
        result = content_store.remove_content("to_remove_001")
        assert result is True
        
        assert content_store.get_content("to_remove_001") is None
    
    def test_get_by_type(self, content_store: ContentStore):
        """测试按类型获取内容"""
        for content_type in ContentType:
            items = content_store.get_by_type(content_type)
            for item in items:
                assert item.content_type == content_type
    
    def test_get_by_emotion(self, content_store: ContentStore):
        """测试按情绪获取内容"""
        for emotion in ["happy", "sad", "neutral"]:
            items = content_store.get_by_emotion(emotion)
            for item in items:
                suitability = item.is_suitable_for_emotion(emotion)
                assert suitability > 0
    
    def test_search(self, content_store: ContentStore):
        """测试搜索功能"""
        results = content_store.search("音乐")
        assert len(results) > 0
        
        for item in results:
            assert (
                "音乐" in item.title.lower() or
                "音乐" in item.description.lower() or
                any("音乐" in tag.lower() for tag in item.tags)
            )
    
    def test_statistics(self, content_store: ContentStore):
        """测试统计信息"""
        stats = content_store.get_statistics()
        
        assert "total" in stats
        assert "by_type" in stats
        assert "by_emotion" in stats
        assert "avg_rating" in stats
        
        assert stats["total"] == len(content_store.get_all())
    
    def test_content_item_suitability(self):
        """测试内容项适合度计算"""
        item = ContentItem(
            id="test_suitability",
            title="测试适合度",
            content_type=ContentType.MUSIC,
            suitable_emotions=["happy", "neutral"],
            unsuitable_emotions=["angry"],
            emotion_match_type=EmotionMatchType.MATCH
        )
        
        assert item.is_suitable_for_emotion("happy") == 1.0
        assert item.is_suitable_for_emotion("neutral") == 1.0
        assert item.is_suitable_for_emotion("angry") == 0.0
        assert item.is_suitable_for_emotion("sad") == 0.3


class TestCollaborativeFiltering:
    """协同过滤测试"""
    
    def test_initialization(self, test_settings: Settings):
        """测试初始化"""
        cf = CollaborativeFiltering(test_settings)
        assert cf is not None
    
    def test_add_interaction(self, test_settings: Settings):
        """测试添加交互"""
        cf = CollaborativeFiltering(test_settings)
        
        cf.add_interaction("user1", "item1", 5.0)
        cf.add_interaction("user1", "item2", 4.0)
        cf.add_interaction("user2", "item1", 3.0)
        
        assert "user1" in cf.user_item_matrix
        assert "user2" in cf.user_item_matrix
        assert cf.user_item_matrix["user1"]["item1"] == 5.0
    
    def test_cosine_similarity(self, test_settings: Settings):
        """测试余弦相似度计算"""
        cf = CollaborativeFiltering(test_settings)
        
        vec1 = {"item1": 5.0, "item2": 3.0}
        vec2 = {"item1": 4.0, "item2": 4.0}
        
        similarity = cf.compute_cosine_similarity(vec1, vec2)
        assert 0 <= similarity <= 1
    
    def test_empty_similarity(self, test_settings: Settings):
        """测试空向量相似度"""
        cf = CollaborativeFiltering(test_settings)
        
        similarity = cf.compute_cosine_similarity({}, {"item1": 1.0})
        assert similarity == 0.0


class TestHybridRecommender:
    """混合推荐引擎测试"""
    
    def test_initialization(self, recommender: HybridRecommender):
        """测试初始化"""
        assert recommender is not None
        assert recommender.content_store is not None
        assert recommender.collaborative is not None
    
    def test_get_or_create_profile(self, recommender: HybridRecommender, test_user_id: str):
        """测试获取或创建用户画像"""
        profile = recommender.get_or_create_profile(test_user_id)
        
        assert profile is not None
        assert profile.user_id == test_user_id
        assert test_user_id in recommender.user_profiles
    
    def test_record_emotion(self, recommender: HybridRecommender, test_user_id: str):
        """测试记录情绪"""
        emotion_result = {
            "dominant_emotion": "happy",
            "confidence": 0.85
        }
        
        recommender.record_user_emotion(test_user_id, emotion_result)
        
        profile = recommender.get_or_create_profile(test_user_id)
        assert len(profile.emotion_history) > 0
        assert profile.emotion_history[-1]["emotion"] == "happy"
    
    def test_record_interaction(self, recommender: HybridRecommender, test_user_id: str):
        """测试记录交互"""
        content = recommender.content_store.get_all()[0]
        
        recommender.record_user_interaction(
            user_id=test_user_id,
            content_id=content.id,
            interaction_type="like",
            rating=4.5
        )
        
        profile = recommender.get_or_create_profile(test_user_id)
        assert len(profile.interaction_history) > 0
        
        last_interaction = profile.interaction_history[-1]
        assert last_interaction["content_id"] == content.id
        assert last_interaction["interaction_type"] == "like"
    
    def test_recommend(self, recommender: HybridRecommender, test_user_id: str):
        """测试推荐功能"""
        emotion = {
            "dominant_emotion": "happy",
            "probabilities": {
                "happy": 0.8,
                "neutral": 0.15,
                "sad": 0.05
            }
        }
        
        recommendations = recommender.recommend(
            user_id=test_user_id,
            emotion=emotion,
            limit=5
        )
        
        assert len(recommendations) <= 5
        for rec in recommendations:
            assert isinstance(rec, RecommendationResult)
            assert rec.content is not None
            assert 0 <= rec.score <= 1
    
    def test_recommend_with_content_types(self, recommender: HybridRecommender, test_user_id: str):
        """测试按内容类型过滤推荐"""
        emotion = {
            "dominant_emotion": "neutral",
            "probabilities": {"neutral": 1.0}
        }
        
        recommendations = recommender.recommend(
            user_id=test_user_id,
            emotion=emotion,
            content_types=["music"],
            limit=3
        )
        
        for rec in recommendations:
            assert rec.content.content_type.value == "music"
    
    def test_emotion_match_score(self, recommender: HybridRecommender):
        """测试情绪匹配分数"""
        content = ContentItem(
            id="test_emotion_match",
            title="测试情绪匹配",
            content_type=ContentType.MUSIC,
            suitable_emotions=["happy"]
        )
        
        emotion_probs = {"happy": 0.9, "sad": 0.1}
        
        score = recommender._calculate_emotion_match_score(
            content,
            "happy",
            emotion_probs
        )
        
        assert 0 <= score <= 1
        assert score > 0.5


class TestUserProfile:
    """用户画像测试"""
    
    def test_initialization(self):
        """测试初始化"""
        profile = UserProfile(user_id="test_user")
        
        assert profile.user_id == "test_user"
        assert profile.preferences == {}
        assert profile.emotion_history == []
        assert profile.interaction_history == []
    
    def test_record_emotion(self):
        """测试记录情绪"""
        profile = UserProfile(user_id="test_user")
        
        profile.record_emotion("happy", 0.8)
        profile.record_emotion("sad", 0.6)
        
        assert len(profile.emotion_history) == 2
        assert profile.emotion_history[0]["emotion"] == "happy"
        assert profile.emotion_history[1]["emotion"] == "sad"
    
    def test_get_recent_emotions(self):
        """测试获取最近情绪"""
        profile = UserProfile(user_id="test_user")
        
        for i in range(10):
            profile.record_emotion(f"emotion_{i}", 0.5 + i * 0.05)
        
        recent = profile.get_recent_emotions(limit=3)
        assert len(recent) == 3
        assert recent[0]["emotion"] == "emotion_7"
        assert recent[-1]["emotion"] == "emotion_9"
    
    def test_get_dominant_recent_emotion(self):
        """测试获取主导情绪"""
        profile = UserProfile(user_id="test_user")
        
        profile.record_emotion("happy", 0.9)
        profile.record_emotion("happy", 0.8)
        profile.record_emotion("sad", 0.5)
        
        dominant = profile.get_dominant_recent_emotion()
        assert dominant == "happy"
    
    def test_empty_dominant_emotion(self):
        """测试空情绪历史的主导情绪"""
        profile = UserProfile(user_id="test_user")
        assert profile.get_dominant_recent_emotion() is None
