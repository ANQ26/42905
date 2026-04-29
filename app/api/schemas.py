"""
API数据模型
===========
定义请求和响应的数据结构
"""
from typing import List, Dict, Optional, Any
from datetime import datetime
from enum import Enum
from pydantic import BaseModel, Field


class EmotionType(str, Enum):
    """情绪类型枚举"""
    HAPPY = "happy"
    SAD = "sad"
    ANGRY = "angry"
    FEARFUL = "fearful"
    SURPRISED = "surprised"
    DISGUSTED = "disgusted"
    NEUTRAL = "neutral"


class ContentType(str, Enum):
    """内容类型枚举"""
    MUSIC = "music"
    VIDEO = "video"
    READING = "reading"
    THERAPY = "therapy"


class TextEmotionRequest(BaseModel):
    """文本情绪识别请求"""
    text: str = Field(..., description="要分析的文本内容", min_length=1, max_length=5000)
    user_id: Optional[str] = Field(None, description="用户ID（可选）")


class FaceEmotionRequest(BaseModel):
    """面部表情识别请求"""
    image_source: str = Field(..., description="图像来源类型: 'file' 或 'base64'")
    image_data: Optional[str] = Field(None, description="Base64编码的图像数据")
    user_id: Optional[str] = Field(None, description="用户ID（可选）")


class VoiceEmotionRequest(BaseModel):
    """语音情绪识别请求"""
    audio_source: str = Field(..., description="音频来源类型: 'file' 或 'base64'")
    audio_data: Optional[str] = Field(None, description="Base64编码的音频数据")
    user_id: Optional[str] = Field(None, description="用户ID（可选）")


class MultimodalEmotionRequest(BaseModel):
    """多模态情绪识别请求"""
    text: Optional[str] = Field(None, description="文本内容")
    user_id: Optional[str] = Field(None, description="用户ID（可选）")


class ModalityResultResponse(BaseModel):
    """单一模态识别结果响应"""
    modality: str = Field(..., description="模态类型: text/face/voice")
    available: bool = Field(..., description="该模态是否可用")
    emotion: Optional[str] = Field(None, description="识别到的情绪")
    emotion_cn: Optional[str] = Field(None, description="情绪中文描述")
    confidence: Optional[float] = Field(None, description="置信度")
    probabilities: Dict[str, float] = Field(default_factory=dict, description="各情绪概率分布")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="附加元数据")


class EmotionResponse(BaseModel):
    """情绪识别响应"""
    success: bool = Field(..., description="是否成功")
    timestamp: datetime = Field(..., description="处理时间戳")
    
    dominant_emotion: str = Field(..., description="主导情绪")
    dominant_emotion_cn: str = Field(..., description="主导情绪中文")
    confidence: float = Field(..., description="置信度")
    probabilities: Dict[str, float] = Field(default_factory=dict, description="所有情绪概率分布")
    
    modalities: Dict[str, ModalityResultResponse] = Field(default_factory=dict, description="各模态详细结果")
    fusion_method: str = Field(..., description="融合方法")
    fusion_weights: Dict[str, float] = Field(default_factory=dict, description="融合权重")
    available_modalities: List[str] = Field(default_factory=list, description="可用模态列表")
    
    message: Optional[str] = Field(None, description="提示消息")


class RecommendationRequest(BaseModel):
    """推荐请求"""
    user_id: str = Field(..., description="用户ID")
    emotion: Optional[str] = Field(None, description="情绪类型")
    emotion_result: Optional[Dict[str, Any]] = Field(None, description="完整的情绪识别结果")
    content_types: Optional[List[ContentType]] = Field(None, description="内容类型过滤")
    limit: int = Field(10, description="推荐数量", ge=1, le=50)


class ContentResponse(BaseModel):
    """内容项响应"""
    id: str = Field(..., description="内容ID")
    title: str = Field(..., description="标题")
    content_type: str = Field(..., description="内容类型")
    description: str = Field(default="", description="描述")
    
    suitable_emotions: List[str] = Field(default_factory=list, description="适合的情绪")
    emotion_match_type: str = Field(default="match", description="情绪匹配类型")
    
    tags: List[str] = Field(default_factory=list, description="标签")
    category: Optional[str] = Field(None, description="分类")
    author: Optional[str] = Field(None, description="作者")
    duration: Optional[int] = Field(None, description="时长（秒）")
    
    rating: float = Field(5.0, description="评分")
    popularity: int = Field(0, description="人气")
    
    url: Optional[str] = Field(None, description="URL链接")
    thumbnail_url: Optional[str] = Field(None, description="缩略图URL")
    
    metadata: Dict[str, Any] = Field(default_factory=dict, description="元数据")


class RecommendationResponse(BaseModel):
    """推荐响应"""
    success: bool = Field(..., description="是否成功")
    user_id: str = Field(..., description="用户ID")
    used_emotion: str = Field(..., description="使用的情绪")
    recommendations: List[Dict[str, Any]] = Field(default_factory=list, description="推荐列表")
    count: int = Field(..., description="推荐数量")
    message: Optional[str] = Field(None, description="提示消息")


class InteractionRequest(BaseModel):
    """用户交互请求"""
    user_id: str = Field(..., description="用户ID")
    content_id: str = Field(..., description="内容ID")
    interaction_type: str = Field(..., description="交互类型: view/like/favorite/dislike")
    rating: Optional[float] = Field(None, description="评分（1-5）", ge=1, le=5)


class InteractionResponse(BaseModel):
    """用户交互响应"""
    success: bool = Field(..., description="是否成功")
    message: str = Field(..., description="消息")


class UserProfileResponse(BaseModel):
    """用户画像响应"""
    user_id: str = Field(..., description="用户ID")
    content_type_affinity: Dict[str, float] = Field(default_factory=dict, description="内容类型偏好")
    tags_affinity: Dict[str, float] = Field(default_factory=dict, description="标签偏好")
    recent_emotions: List[Dict[str, Any]] = Field(default_factory=list, description="最近情绪记录")
    interaction_count: int = Field(0, description="交互次数")
    created_at: datetime = Field(..., description="创建时间")


class SystemStatusResponse(BaseModel):
    """系统状态响应"""
    app_name: str = Field(..., description="应用名称")
    version: str = Field(..., description="版本号")
    status: str = Field(..., description="状态: running/error")
    
    models_loaded: Dict[str, bool] = Field(default_factory=dict, description="模型加载状态")
    content_stats: Dict[str, Any] = Field(default_factory=dict, description="内容统计")
    
    uptime_seconds: float = Field(0.0, description="运行时间（秒）")
    timestamp: datetime = Field(..., description="当前时间")


class ErrorResponse(BaseModel):
    """错误响应"""
    success: bool = Field(default=False, description="是否成功")
    error: str = Field(..., description="错误类型")
    message: str = Field(..., description="错误消息")
    timestamp: datetime = Field(default_factory=datetime.now, description="时间戳")
