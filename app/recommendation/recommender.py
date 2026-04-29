"""
混合推荐引擎
===========
融合协同过滤和情绪驱动的个性化推荐
支持基于用户历史、情绪状态、内容相似度的多维度推荐
"""
import asyncio
from typing import List, Dict, Optional, Any, Tuple
from pathlib import Path
from dataclasses import dataclass, field
from datetime import datetime
from collections import defaultdict
import numpy as np
from loguru import logger

from app.config import Settings
from app.recommendation.content_store import (
    ContentStore, 
    ContentItem, 
    ContentType
)


@dataclass
class UserProfile:
    """用户画像数据类"""
    user_id: str
    preferences: Dict[str, float] = field(default_factory=dict)
    emotion_history: List[Dict[str, Any]] = field(default_factory=list)
    interaction_history: List[Dict[str, Any]] = field(default_factory=list)
    tags_affinity: Dict[str, float] = field(default_factory=dict)
    content_type_affinity: Dict[str, float] = field(default_factory=dict)
    
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    
    def record_emotion(self, emotion: str, confidence: float, timestamp: datetime = None):
        """记录用户情绪"""
        self.emotion_history.append({
            "emotion": emotion,
            "confidence": confidence,
            "timestamp": timestamp or datetime.now()
        })
        self.updated_at = datetime.now()
    
    def record_interaction(
        self, 
        content_id: str, 
        content_type: str,
        interaction_type: str,
        rating: float = None,
        tags: List[str] = None
    ):
        """记录用户与内容的交互"""
        self.interaction_history.append({
            "content_id": content_id,
            "content_type": content_type,
            "interaction_type": interaction_type,
            "rating": rating,
            "timestamp": datetime.now()
        })
        
        if content_type in self.content_type_affinity:
            self.content_type_affinity[content_type] += 0.1
        else:
            self.content_type_affinity[content_type] = 1.0
        
        if tags:
            for tag in tags:
                if tag in self.tags_affinity:
                    self.tags_affinity[tag] += 0.1
                else:
                    self.tags_affinity[tag] = 1.0
        
        self.updated_at = datetime.now()
    
    def get_recent_emotions(self, limit: int = 5) -> List[Dict[str, Any]]:
        """获取最近的情绪记录"""
        return self.emotion_history[-limit:]
    
    def get_dominant_recent_emotion(self) -> Optional[str]:
        """获取最近的主导情绪"""
        recent = self.get_recent_emotions()
        if not recent:
            return None
        
        emotion_counts = defaultdict(float)
        for record in recent:
            emotion_counts[record["emotion"]] += record["confidence"]
        
        return max(emotion_counts.keys(), key=emotion_counts.get) if emotion_counts else None


@dataclass
class RecommendationResult:
    """推荐结果数据类"""
    content: ContentItem
    score: float
    reasons: List[str]
    emotion_match_score: float
    user_preference_score: float
    collaborative_score: float
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        return {
            "content": self.content.to_dict(),
            "score": float(self.score),
            "reasons": self.reasons,
            "emotion_match_score": float(self.emotion_match_score),
            "user_preference_score": float(self.user_preference_score),
            "collaborative_score": float(self.collaborative_score)
        }


class CollaborativeFiltering:
    """
    协同过滤推荐器
    
    实现基于内存的协同过滤算法:
    - 用户-用户协同过滤
    - 物品-物品协同过滤
    """
    
    def __init__(self, settings: Settings):
        """
        初始化协同过滤模块
        
        Args:
            settings: 系统配置
        """
        self.settings = settings
        self.user_item_matrix: Dict[str, Dict[str, float]] = defaultdict(dict)
        self.user_similarity: Dict[str, Dict[str, float]] = defaultdict(dict)
        self.item_similarity: Dict[str, Dict[str, float]] = defaultdict(dict)
        
    def add_interaction(
        self, 
        user_id: str, 
        content_id: str, 
        rating: float = 1.0
    ):
        """
        添加用户-物品交互
        
        Args:
            user_id: 用户ID
            content_id: 内容ID
            rating: 评分（默认为1.0表示隐式反馈）
        """
        self.user_item_matrix[user_id][content_id] = rating
    
    def compute_cosine_similarity(
        self, 
        vec1: Dict[str, float], 
        vec2: Dict[str, float]
    ) -> float:
        """
        计算余弦相似度
        
        Args:
            vec1: 向量1
            vec2: 向量2
            
        Returns:
            余弦相似度
        """
        common_keys = set(vec1.keys()) & set(vec2.keys())
        if not common_keys:
            return 0.0
        
        dot_product = sum(vec1[k] * vec2[k] for k in common_keys)
        norm1 = np.sqrt(sum(v ** 2 for v in vec1.values()))
        norm2 = np.sqrt(sum(v ** 2 for v in vec2.values()))
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return dot_product / (norm1 * norm2)
    
    def compute_user_similarities(self):
        """计算用户之间的相似度"""
        user_ids = list(self.user_item_matrix.keys())
        
        for i, user1 in enumerate(user_ids):
            for j, user2 in enumerate(user_ids[i+1:], i+1):
                sim = self.compute_cosine_similarity(
                    self.user_item_matrix[user1],
                    self.user_item_matrix[user2]
                )
                self.user_similarity[user1][user2] = sim
                self.user_similarity[user2][user1] = sim
    
    def compute_item_similarities(self):
        """计算物品之间的相似度"""
        item_users = defaultdict(dict)
        
        for user_id, items in self.user_item_matrix.items():
            for content_id, rating in items.items():
                item_users[content_id][user_id] = rating
        
        item_ids = list(item_users.keys())
        
        for i, item1 in enumerate(item_ids):
            for j, item2 in enumerate(item_ids[i+1:], i+1):
                sim = self.compute_cosine_similarity(
                    item_users[item1],
                    item_users[item2]
                )
                self.item_similarity[item1][item2] = sim
                self.item_similarity[item2][item1] = sim
    
    def predict_user_based(
        self, 
        user_id: str, 
        content_id: str,
        n_neighbors: int = 10
    ) -> float:
        """
        基于用户的协同过滤预测
        
        Args:
            user_id: 用户ID
            content_id: 内容ID
            n_neighbors: 邻居数量
            
        Returns:
            预测评分
        """
        if user_id not in self.user_item_matrix:
            return 0.0
        
        similarities = [
            (other_user, sim) 
            for other_user, sim in self.user_similarity.get(user_id, {}).items()
            if content_id in self.user_item_matrix.get(other_user, {})
        ]
        
        similarities.sort(key=lambda x: x[1], reverse=True)
        neighbors = similarities[:n_neighbors]
        
        if not neighbors:
            return 0.0
        
        numerator = sum(
            sim * self.user_item_matrix[other_user][content_id]
            for other_user, sim in neighbors
        )
        denominator = sum(abs(sim) for _, sim in neighbors)
        
        return numerator / denominator if denominator > 0 else 0.0
    
    def predict_item_based(
        self, 
        user_id: str, 
        content_id: str,
        n_neighbors: int = 10
    ) -> float:
        """
        基于物品的协同过滤预测
        
        Args:
            user_id: 用户ID
            content_id: 内容ID
            n_neighbors: 邻居数量
            
        Returns:
            预测评分
        """
        if user_id not in self.user_item_matrix:
            return 0.0
        
        user_items = self.user_item_matrix[user_id]
        
        similarities = [
            (other_item, sim, user_items[other_item])
            for other_item, sim in self.item_similarity.get(content_id, {}).items()
            if other_item in user_items
        ]
        
        similarities.sort(key=lambda x: x[1], reverse=True)
        neighbors = similarities[:n_neighbors]
        
        if not neighbors:
            return 0.0
        
        numerator = sum(
            sim * rating
            for _, sim, rating in neighbors
        )
        denominator = sum(abs(sim) for _, sim, _ in neighbors)
        
        return numerator / denominator if denominator > 0 else 0.0
    
    def get_recommendations(
        self, 
        user_id: str,
        exclude_items: List[str] = None,
        limit: int = 10
    ) -> Dict[str, float]:
        """
        获取协同过滤推荐
        
        Args:
            user_id: 用户ID
            exclude_items: 要排除的物品ID列表
            limit: 推荐数量
            
        Returns:
            内容ID到预测评分的映射
        """
        exclude = set(exclude_items) if exclude_items else set()
        
        candidates = set()
        for other_user, sim in self.user_similarity.get(user_id, {}).items():
            if sim > 0.1:
                candidates.update(self.user_item_matrix.get(other_user, {}).keys())
        
        candidates = candidates - exclude
        
        scores = {}
        for content_id in candidates:
            user_based = self.predict_user_based(user_id, content_id)
            item_based = self.predict_item_based(user_id, content_id)
            scores[content_id] = 0.6 * user_based + 0.4 * item_based
        
        sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return dict(sorted_scores[:limit])


class HybridRecommender:
    """
    混合推荐引擎
    
    融合:
    1. 情绪驱动推荐: 根据当前情绪状态推荐匹配内容
    2. 用户偏好推荐: 根据用户历史偏好推荐
    3. 协同过滤推荐: 根据相似用户的行为推荐
    
    三种推荐方法按权重融合产生最终推荐
    """
    
    def __init__(self, settings: Settings):
        """
        初始化混合推荐引擎
        
        Args:
            settings: 系统配置
        """
        self.settings = settings
        self.content_store: Optional[ContentStore] = None
        self.collaborative: Optional[CollaborativeFiltering] = None
        self.user_profiles: Dict[str, UserProfile] = {}
        
        self.emotion_weights = {
            "happy": {"music": 0.35, "video": 0.30, "reading": 0.20, "therapy": 0.15},
            "sad": {"music": 0.25, "video": 0.25, "reading": 0.25, "therapy": 0.25},
            "angry": {"music": 0.20, "video": 0.20, "reading": 0.30, "therapy": 0.30},
            "fearful": {"music": 0.20, "video": 0.20, "reading": 0.30, "therapy": 0.30},
            "surprised": {"music": 0.30, "video": 0.40, "reading": 0.20, "therapy": 0.10},
            "disgusted": {"music": 0.25, "video": 0.25, "reading": 0.25, "therapy": 0.25},
            "neutral": {"music": 0.30, "video": 0.30, "reading": 0.25, "therapy": 0.15}
        }
        
        self.recommendation_weights = {
            "emotion": 0.40,
            "preference": 0.35,
            "collaborative": 0.25
        }
    
    def initialize(self):
        """初始化推荐引擎"""
        logger.info("正在初始化混合推荐引擎...")
        
        self.content_store = ContentStore(self.settings)
        self.content_store.initialize()
        
        self.collaborative = CollaborativeFiltering(self.settings)
        
        self._load_user_profiles()
        
        stats = self.content_store.get_statistics()
        logger.info(f"内容库统计: 总计 {stats['total']} 个内容项")
        logger.info(f"按类型分布: {stats['by_type']}")
        
        logger.success("混合推荐引擎初始化完成")
    
    def _load_user_profiles(self):
        """加载用户画像数据"""
        profile_file = self.settings.data_dir / "user_profiles.json"
        if profile_file.exists():
            try:
                import json
                with open(profile_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                
                for user_id, profile_data in data.items():
                    profile = UserProfile(
                        user_id=user_id,
                        preferences=profile_data.get("preferences", {}),
                        emotion_history=profile_data.get("emotion_history", []),
                        interaction_history=profile_data.get("interaction_history", []),
                        tags_affinity=profile_data.get("tags_affinity", {}),
                        content_type_affinity=profile_data.get("content_type_affinity", {})
                    )
                    self.user_profiles[user_id] = profile
                
                logger.info(f"加载了 {len(self.user_profiles)} 个用户画像")
            except Exception as e:
                logger.error(f"加载用户画像失败: {e}")
    
    def get_or_create_profile(self, user_id: str) -> UserProfile:
        """
        获取或创建用户画像
        
        Args:
            user_id: 用户ID
            
        Returns:
            用户画像
        """
        if user_id not in self.user_profiles:
            self.user_profiles[user_id] = UserProfile(user_id=user_id)
        return self.user_profiles[user_id]
    
    def record_user_emotion(self, user_id: str, emotion_result: dict):
        """
        记录用户情绪
        
        Args:
            user_id: 用户ID
            emotion_result: 情绪识别结果
        """
        profile = self.get_or_create_profile(user_id)
        profile.record_emotion(
            emotion=emotion_result.get("dominant_emotion", "neutral"),
            confidence=emotion_result.get("confidence", 0.5)
        )
    
    def record_user_interaction(
        self,
        user_id: str,
        content_id: str,
        interaction_type: str = "view",
        rating: float = None
    ):
        """
        记录用户与内容的交互
        
        Args:
            user_id: 用户ID
            content_id: 内容ID
            interaction_type: 交互类型
            rating: 评分（可选）
        """
        content = self.content_store.get_content(content_id) if self.content_store else None
        
        if content:
            profile = self.get_or_create_profile(user_id)
            profile.record_interaction(
                content_id=content_id,
                content_type=content.content_type.value,
                interaction_type=interaction_type,
                rating=rating,
                tags=content.tags
            )
            
            if self.collaborative:
                interaction_rating = rating if rating else 1.0
                if interaction_type == "like":
                    interaction_rating = 3.0
                elif interaction_type == "favorite":
                    interaction_rating = 5.0
                elif interaction_type == "dislike":
                    interaction_rating = -1.0
                
                self.collaborative.add_interaction(
                    user_id=user_id,
                    content_id=content_id,
                    rating=interaction_rating
                )
    
    def _calculate_emotion_match_score(
        self,
        content: ContentItem,
        emotion: str,
        emotion_probabilities: Dict[str, float]
    ) -> float:
        """
        计算内容与情绪的匹配得分
        
        Args:
            content: 内容项
            emotion: 主导情绪
            emotion_probabilities: 所有情绪的概率分布
            
        Returns:
            匹配得分 (0.0 - 1.0)
        """
        base_score = content.is_suitable_for_emotion(emotion)
        
        weighted_score = 0.0
        for emo, prob in emotion_probabilities.items():
            suitability = content.is_suitable_for_emotion(emo)
            weighted_score += suitability * prob
        
        final_score = base_score * 0.6 + weighted_score * 0.4
        
        return min(1.0, max(0.0, final_score))
    
    def _calculate_preference_score(
        self,
        content: ContentItem,
        user_profile: UserProfile
    ) -> float:
        """
        计算用户偏好得分
        
        Args:
            content: 内容项
            user_profile: 用户画像
            
        Returns:
            偏好得分 (0.0 - 1.0)
        """
        score = 0.5
        
        type_affinity = user_profile.content_type_affinity.get(
            content.content_type.value, 0.0
        )
        total_type = sum(user_profile.content_type_affinity.values())
        if total_type > 0:
            type_score = type_affinity / total_type
            score += type_score * 0.3
        
        if user_profile.tags_affinity:
            tag_matches = 0
            total_affinity = 0
            for tag in content.tags:
                if tag in user_profile.tags_affinity:
                    tag_matches += 1
                    total_affinity += user_profile.tags_affinity[tag]
            
            if tag_matches > 0:
                total_tags = sum(user_profile.tags_affinity.values())
                tag_score = total_affinity / total_tags if total_tags > 0 else 0.5
                score += tag_score * 0.2
        
        recent_emotions = user_profile.get_recent_emotions(3)
        for record in recent_emotions:
            suitability = content.is_suitable_for_emotion(record["emotion"])
            score += suitability * 0.1 * record["confidence"]
        
        return min(1.0, max(0.0, score))
    
    def _calculate_collaborative_score(
        self,
        content_id: str,
        user_id: str
    ) -> float:
        """
        计算协同过滤得分
        
        Args:
            content_id: 内容ID
            user_id: 用户ID
            
        Returns:
            协同过滤得分 (0.0 - 1.0)
        """
        if not self.collaborative:
            return 0.0
        
        try:
            user_based = self.collaborative.predict_user_based(user_id, content_id)
            item_based = self.collaborative.predict_item_based(user_id, content_id)
            
            score = 0.6 * user_based + 0.4 * item_based
            
            return min(1.0, max(0.0, score / 5.0))
            
        except Exception:
            return 0.0
    
    def recommend(
        self,
        user_id: str,
        emotion: dict,
        content_types: List[str] = None,
        limit: int = 10
    ) -> List[RecommendationResult]:
        """
        生成个性化推荐
        
        Args:
            user_id: 用户ID
            emotion: 情绪识别结果（来自多模态融合）
            content_types: 内容类型列表（可选）
            limit: 推荐数量
            
        Returns:
            推荐结果列表
        """
        if not self.content_store:
            return []
        
        dominant_emotion = emotion.get("dominant_emotion", "neutral")
        emotion_probabilities = emotion.get("probabilities", {})
        
        type_filters = []
        if content_types:
            for ct in content_types:
                try:
                    type_filters.append(ContentType(ct))
                except ValueError:
                    pass
        
        candidates = self.content_store.get_by_emotion(
            dominant_emotion,
            content_types=type_filters if type_filters else None
        )
        
        if not candidates:
            candidates = self.content_store.get_all()
        
        user_profile = self.get_or_create_profile(user_id)
        
        interacted_ids = set(
            item["content_id"] 
            for item in user_profile.interaction_history
        )
        
        candidates = [c for c in candidates if c.id not in interacted_ids]
        
        scored_candidates = []
        
        for content in candidates:
            emotion_score = self._calculate_emotion_match_score(
                content, dominant_emotion, emotion_probabilities
            )
            
            preference_score = self._calculate_preference_score(content, user_profile)
            
            collaborative_score = self._calculate_collaborative_score(content.id, user_id)
            
            weights = self.recommendation_weights
            total_score = (
                weights["emotion"] * emotion_score +
                weights["preference"] * preference_score +
                weights["collaborative"] * collaborative_score
            )
            
            reasons = []
            if emotion_score > 0.7:
                reasons.append(f"符合您当前的{self.settings.emotion_cn[dominant_emotion]}情绪状态")
            if preference_score > 0.6:
                reasons.append("根据您的历史偏好推荐")
            if collaborative_score > 0.5:
                reasons.append("与您兴趣相似的用户也喜欢")
            
            if not reasons:
                reasons.append("为您精心挑选的内容")
            
            scored_candidates.append(
                (content, total_score, emotion_score, preference_score, collaborative_score, reasons)
            )
        
        scored_candidates.sort(key=lambda x: x[1], reverse=True)
        
        results = []
        for content, total_score, emotion_score, preference_score, collaborative_score, reasons in scored_candidates[:limit]:
            results.append(RecommendationResult(
                content=content,
                score=total_score,
                reasons=reasons,
                emotion_match_score=emotion_score,
                user_preference_score=preference_score,
                collaborative_score=collaborative_score
            ))
        
        return results
    
    def update_similarities(self):
        """更新相似度矩阵"""
        if self.collaborative:
            logger.info("正在更新协同过滤相似度矩阵...")
            self.collaborative.compute_user_similarities()
            self.collaborative.compute_item_similarities()
            logger.info("相似度矩阵更新完成")
    
    def save_profiles(self):
        """保存用户画像"""
        profile_file = self.settings.data_dir / "user_profiles.json"
        
        try:
            import json
            data = {}
            for user_id, profile in self.user_profiles.items():
                data[user_id] = {
                    "user_id": profile.user_id,
                    "preferences": profile.preferences,
                    "emotion_history": profile.emotion_history,
                    "interaction_history": profile.interaction_history,
                    "tags_affinity": profile.tags_affinity,
                    "content_type_affinity": profile.content_type_affinity,
                    "created_at": profile.created_at.isoformat(),
                    "updated_at": profile.updated_at.isoformat()
                }
            
            with open(profile_file, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            
            logger.info(f"用户画像已保存到: {profile_file}")
        except Exception as e:
            logger.error(f"保存用户画像失败: {e}")
