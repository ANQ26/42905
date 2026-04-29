"""
内容存储模块
===========
管理推荐内容库，包括音乐、短视频、阅读内容和心理舒缓方案
"""
from typing import List, Dict, Optional, Any
from pathlib import Path
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
import json
import uuid
from loguru import logger

from app.config import Settings


class ContentType(str, Enum):
    """内容类型枚举"""
    MUSIC = "music"
    VIDEO = "video"
    READING = "reading"
    THERAPY = "therapy"


class EmotionMatchType(str, Enum):
    """情绪匹配类型"""
    MATCH = "match"
    CONTRAST = "contrast"
    NEUTRAL = "neutral"


@dataclass
class ContentItem:
    """内容项数据类"""
    id: str
    title: str
    content_type: ContentType
    description: str = ""
    
    suitable_emotions: List[str] = field(default_factory=list)
    unsuitable_emotions: List[str] = field(default_factory=list)
    emotion_match_type: EmotionMatchType = EmotionMatchType.MATCH
    
    tags: List[str] = field(default_factory=list)
    category: Optional[str] = None
    author: Optional[str] = None
    duration: Optional[int] = None
    
    rating: float = 5.0
    popularity: int = 0
    
    url: Optional[str] = None
    thumbnail_url: Optional[str] = None
    local_path: Optional[str] = None
    
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    
    def is_suitable_for_emotion(self, emotion: str) -> float:
        """
        计算内容对特定情绪的适合程度
        
        Args:
            emotion: 情绪类别
            
        Returns:
            适合度分数 (0.0 - 1.0)
        """
        if emotion in self.unsuitable_emotions:
            return 0.0
        
        if not self.suitable_emotions:
            if self.emotion_match_type == EmotionMatchType.NEUTRAL:
                return 0.5
            return 0.3
        
        if emotion in self.suitable_emotions:
            if self.emotion_match_type == EmotionMatchType.MATCH:
                return 1.0
            elif self.emotion_match_type == EmotionMatchType.CONTRAST:
                return 0.8
        
        return 0.3
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        return {
            "id": self.id,
            "title": self.title,
            "content_type": self.content_type.value,
            "description": self.description,
            "suitable_emotions": self.suitable_emotions,
            "unsuitable_emotions": self.unsuitable_emotions,
            "emotion_match_type": self.emotion_match_type.value,
            "tags": self.tags,
            "category": self.category,
            "author": self.author,
            "duration": self.duration,
            "rating": self.rating,
            "popularity": self.popularity,
            "url": self.url,
            "thumbnail_url": self.thumbnail_url,
            "local_path": self.local_path,
            "metadata": self.metadata,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat()
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ContentItem":
        """从字典创建内容项"""
        return cls(
            id=data.get("id", str(uuid.uuid4())),
            title=data["title"],
            content_type=ContentType(data.get("content_type", "reading")),
            description=data.get("description", ""),
            suitable_emotions=data.get("suitable_emotions", []),
            unsuitable_emotions=data.get("unsuitable_emotions", []),
            emotion_match_type=EmotionMatchType(data.get("emotion_match_type", "match")),
            tags=data.get("tags", []),
            category=data.get("category"),
            author=data.get("author"),
            duration=data.get("duration"),
            rating=data.get("rating", 5.0),
            popularity=data.get("popularity", 0),
            url=data.get("url"),
            thumbnail_url=data.get("thumbnail_url"),
            local_path=data.get("local_path"),
            metadata=data.get("metadata", {}),
            created_at=datetime.fromisoformat(data["created_at"]) if data.get("created_at") else datetime.now(),
            updated_at=datetime.fromisoformat(data["updated_at"]) if data.get("updated_at") else datetime.now()
        )


class ContentStore:
    """
    内容存储管理器
    
    管理推荐内容库，支持:
    - 内容项的增删改查
    - 按类型和情绪筛选
    - 内容持久化存储
    """
    
    def __init__(self, settings: Settings):
        """
        初始化内容存储
        
        Args:
            settings: 系统配置
        """
        self.settings = settings
        self._contents: Dict[str, ContentItem] = {}
        self._by_type: Dict[ContentType, List[str]] = {
            ct: [] for ct in ContentType
        }
        self._by_emotion: Dict[str, List[str]] = {
            e: [] for e in settings.emotion_classes
        }
        
    def initialize(self):
        """初始化内容存储，加载示例数据"""
        logger.info("正在初始化内容存储...")
        
        self._load_sample_data()
        
        content_file = self.settings.data_dir / "content_store.json"
        if content_file.exists():
            self._load_from_file(content_file)
        
        logger.info(f"内容存储初始化完成，共 {len(self._contents)} 个内容项")
    
    def _load_sample_data(self):
        """加载示例内容数据"""
        sample_music = [
            {
                "title": "快乐进行曲 - 莫扎特",
                "content_type": "music",
                "description": "轻快愉悦的古典音乐，适合提升心情",
                "suitable_emotions": ["happy", "neutral"],
                "unsuitable_emotions": ["angry"],
                "emotion_match_type": "match",
                "tags": ["古典", "轻快", "钢琴"],
                "category": "古典音乐",
                "author": "莫扎特",
                "duration": 180,
                "rating": 4.8,
                "popularity": 150
            },
            {
                "title": "平静海浪 - 自然之声",
                "content_type": "music",
                "description": "舒缓的海浪声，适合放松和冥想",
                "suitable_emotions": ["sad", "angry", "fearful"],
                "unsuitable_emotions": [],
                "emotion_match_type": "contrast",
                "tags": ["自然", "放松", "冥想"],
                "category": "环境音乐",
                "author": "自然之声",
                "duration": 600,
                "rating": 4.9,
                "popularity": 200
            },
            {
                "title": "爵士咖啡馆",
                "content_type": "music",
                "description": "优雅的爵士音乐，营造轻松氛围",
                "suitable_emotions": ["neutral", "sad"],
                "unsuitable_emotions": [],
                "emotion_match_type": "neutral",
                "tags": ["爵士", "优雅", "咖啡馆"],
                "category": "爵士",
                "author": "Various",
                "duration": 240,
                "rating": 4.7,
                "popularity": 120
            }
        ]
        
        sample_video = [
            {
                "title": "猫咪搞笑集锦",
                "content_type": "video",
                "description": "可爱猫咪的搞笑日常",
                "suitable_emotions": ["sad", "angry", "neutral"],
                "unsuitable_emotions": [],
                "emotion_match_type": "contrast",
                "tags": ["搞笑", "萌宠", "猫咪"],
                "category": "萌宠",
                "author": "萌宠频道",
                "duration": 180,
                "rating": 4.8,
                "popularity": 500
            },
            {
                "title": "壮丽自然风光",
                "content_type": "video",
                "description": "世界各地的自然美景",
                "suitable_emotions": ["neutral", "sad", "fearful"],
                "unsuitable_emotions": [],
                "emotion_match_type": "neutral",
                "tags": ["风景", "自然", "旅行"],
                "category": "自然",
                "author": "自然纪录片",
                "duration": 600,
                "rating": 4.9,
                "popularity": 300
            },
            {
                "title": "趣味科学实验",
                "content_type": "video",
                "description": "有趣的科学小实验",
                "suitable_emotions": ["neutral", "surprised"],
                "unsuitable_emotions": [],
                "emotion_match_type": "match",
                "tags": ["科学", "实验", "教育"],
                "category": "教育",
                "author": "科学频道",
                "duration": 300,
                "rating": 4.7,
                "popularity": 250
            }
        ]
        
        sample_reading = [
            {
                "title": "小王子",
                "content_type": "reading",
                "description": "经典童话，关于爱与责任",
                "suitable_emotions": ["sad", "neutral"],
                "unsuitable_emotions": [],
                "emotion_match_type": "neutral",
                "tags": ["童话", "经典", "哲理"],
                "category": "文学",
                "author": "安托万·德·圣-埃克苏佩里",
                "rating": 4.9,
                "popularity": 1000
            },
            {
                "title": "心灵鸡汤精选",
                "content_type": "reading",
                "description": "温暖励志的短文集",
                "suitable_emotions": ["sad", "angry", "fearful"],
                "unsuitable_emotions": [],
                "emotion_match_type": "contrast",
                "tags": ["励志", "温暖", "短篇"],
                "category": "励志",
                "author": "Various",
                "rating": 4.6,
                "popularity": 800
            },
            {
                "title": "侦探悬疑短篇",
                "content_type": "reading",
                "description": "精彩的悬疑推理故事",
                "suitable_emotions": ["neutral", "surprised", "fearful"],
                "unsuitable_emotions": [],
                "emotion_match_type": "match",
                "tags": ["悬疑", "推理", "短篇"],
                "category": "悬疑",
                "author": "Various",
                "rating": 4.7,
                "popularity": 600
            }
        ]
        
        sample_therapy = [
            {
                "title": "深呼吸冥想引导",
                "content_type": "therapy",
                "description": "简单的深呼吸冥想练习，帮助快速放松",
                "suitable_emotions": ["angry", "fearful", "anxious", "stress"],
                "unsuitable_emotions": [],
                "emotion_match_type": "contrast",
                "tags": ["冥想", "深呼吸", "放松"],
                "category": "冥想",
                "duration": 300,
                "rating": 4.9,
                "popularity": 400,
                "metadata": {
                    "steps": [
                        "找一个安静舒适的地方坐下",
                        "闭上眼睛，慢慢呼吸",
                        "吸气时数4秒，屏息数4秒，呼气数4秒",
                        "重复此循环5-10分钟"
                    ]
                }
            },
            {
                "title": "情绪日记练习",
                "content_type": "therapy",
                "description": "通过记录情绪来理解和管理自己的感受",
                "suitable_emotions": ["sad", "angry", "confused"],
                "unsuitable_emotions": [],
                "emotion_match_type": "neutral",
                "tags": ["日记", "自我反思", "情绪管理"],
                "category": "认知行为疗法",
                "rating": 4.8,
                "popularity": 300,
                "metadata": {
                    "prompts": [
                        "今天让我感觉最强烈的情绪是什么？",
                        "是什么触发了这种情绪？",
                        "如果可以重来，我会如何应对？",
                        "今天我学到了什么关于自己的事？"
                    ]
                }
            },
            {
                "title": "渐进式肌肉放松",
                "content_type": "therapy",
                "description": "通过紧张和放松肌肉来缓解身体压力",
                "suitable_emotions": ["fearful", "stress", "anxious"],
                "unsuitable_emotions": [],
                "emotion_match_type": "contrast",
                "tags": ["肌肉放松", "身体扫描", "减压"],
                "category": "放松疗法",
                "duration": 600,
                "rating": 4.7,
                "popularity": 250,
                "metadata": {
                    "body_parts": [
                        "双手和手臂",
                        "肩膀和颈部",
                        "面部肌肉",
                        "胸部和腹部",
                        "背部和腰部",
                        "腿部和脚部"
                    ]
                }
            },
            {
                "title": "感恩清单练习",
                "content_type": "therapy",
                "description": "培养感恩心态，提升幸福感",
                "suitable_emotions": ["sad", "angry", "neutral"],
                "unsuitable_emotions": [],
                "emotion_match_type": "contrast",
                "tags": ["感恩", "积极心理学", "幸福"],
                "category": "积极心理学",
                "rating": 4.9,
                "popularity": 350,
                "metadata": {
                    "daily_prompt": "写下今天让你感恩的三件事：",
                    "examples": [
                        "阳光明媚的好天气",
                        "朋友的关心问候",
                        "一顿美味的饭菜",
                        "完成了一项重要任务"
                    ]
                }
            }
        ]
        
        all_samples = sample_music + sample_video + sample_reading + sample_therapy
        
        for sample in all_samples:
            item = ContentItem(
                id=str(uuid.uuid4()),
                title=sample["title"],
                content_type=ContentType(sample["content_type"]),
                description=sample.get("description", ""),
                suitable_emotions=sample.get("suitable_emotions", []),
                unsuitable_emotions=sample.get("unsuitable_emotions", []),
                emotion_match_type=EmotionMatchType(sample.get("emotion_match_type", "neutral")),
                tags=sample.get("tags", []),
                category=sample.get("category"),
                author=sample.get("author"),
                duration=sample.get("duration"),
                rating=sample.get("rating", 5.0),
                popularity=sample.get("popularity", 0),
                metadata=sample.get("metadata", {})
            )
            self.add_content(item)
    
    def add_content(self, item: ContentItem) -> str:
        """
        添加内容项
        
        Args:
            item: 内容项
            
        Returns:
            内容ID
        """
        self._contents[item.id] = item
        
        if item.id not in self._by_type[item.content_type]:
            self._by_type[item.content_type].append(item.id)
        
        for emotion in item.suitable_emotions:
            if emotion in self._by_emotion and item.id not in self._by_emotion[emotion]:
                self._by_emotion[emotion].append(item.id)
        
        return item.id
    
    def remove_content(self, content_id: str) -> bool:
        """
        移除内容项
        
        Args:
            content_id: 内容ID
            
        Returns:
            是否成功移除
        """
        if content_id not in self._contents:
            return False
        
        item = self._contents[content_id]
        
        if content_id in self._by_type[item.content_type]:
            self._by_type[item.content_type].remove(content_id)
        
        for emotion in item.suitable_emotions:
            if emotion in self._by_emotion and content_id in self._by_emotion[emotion]:
                self._by_emotion[emotion].remove(content_id)
        
        del self._contents[content_id]
        return True
    
    def get_content(self, content_id: str) -> Optional[ContentItem]:
        """
        获取内容项
        
        Args:
            content_id: 内容ID
            
        Returns:
            内容项（如果存在）
        """
        return self._contents.get(content_id)
    
    def get_by_type(self, content_type: ContentType) -> List[ContentItem]:
        """
        按类型获取内容
        
        Args:
            content_type: 内容类型
            
        Returns:
            该类型的所有内容项
        """
        ids = self._by_type.get(content_type, [])
        return [self._contents[id] for id in ids if id in self._contents]
    
    def get_by_emotion(
        self, 
        emotion: str,
        content_types: List[ContentType] = None
    ) -> List[ContentItem]:
        """
        按情绪获取适合的内容
        
        Args:
            emotion: 情绪类别
            content_types: 限制的内容类型（可选）
            
        Returns:
            适合该情绪的内容项列表
        """
        candidates = []
        
        for item in self._contents.values():
            if content_types and item.content_type not in content_types:
                continue
            
            suitability = item.is_suitable_for_emotion(emotion)
            if suitability > 0:
                candidates.append((item, suitability))
        
        candidates.sort(key=lambda x: (x[1], x[0].rating, x[0].popularity), reverse=True)
        
        return [item for item, _ in candidates]
    
    def search(self, query: str, content_types: List[ContentType] = None) -> List[ContentItem]:
        """
        搜索内容
        
        Args:
            query: 搜索关键词
            content_types: 限制的内容类型（可选）
            
        Returns:
            匹配的内容项列表
        """
        query_lower = query.lower()
        results = []
        
        for item in self._contents.values():
            if content_types and item.content_type not in content_types:
                continue
            
            if (
                query_lower in item.title.lower() or
                query_lower in item.description.lower() or
                any(query_lower in tag.lower() for tag in item.tags)
            ):
                results.append(item)
        
        results.sort(key=lambda x: (x.rating, x.popularity), reverse=True)
        return results
    
    def get_all(self) -> List[ContentItem]:
        """获取所有内容项"""
        return list(self._contents.values())
    
    def get_statistics(self) -> Dict[str, Any]:
        """获取内容统计信息"""
        stats = {
            "total": len(self._contents),
            "by_type": {
                ct.value: len(self._by_type[ct]) 
                for ct in ContentType
            },
            "by_emotion": {
                emotion: len(self._by_emotion.get(emotion, []))
                for emotion in self.settings.emotion_classes
            },
            "avg_rating": sum(item.rating for item in self._contents.values()) / len(self._contents) 
                         if self._contents else 0.0
        }
        return stats
    
    def _load_from_file(self, file_path: Path):
        """从文件加载内容"""
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            
            for item_data in data.get("contents", []):
                item = ContentItem.from_dict(item_data)
                self.add_content(item)
            
            logger.info(f"从文件加载了 {len(data.get('contents', []))} 个内容项")
        except Exception as e:
            logger.error(f"加载内容文件失败: {e}")
    
    def save_to_file(self, file_path: Path = None):
        """保存内容到文件"""
        if file_path is None:
            file_path = self.settings.data_dir / "content_store.json"
        
        try:
            data = {
                "contents": [item.to_dict() for item in self._contents.values()],
                "saved_at": datetime.now().isoformat()
            }
            
            with open(file_path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            
            logger.info(f"内容已保存到: {file_path}")
        except Exception as e:
            logger.error(f"保存内容文件失败: {e}")
