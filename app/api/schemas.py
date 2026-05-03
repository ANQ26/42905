"""
API数据模型
===========
定义请求和响应的数据结构
"""
from typing import List, Dict, Optional, Any, Union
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


class EncryptRequest(BaseModel):
    """加密请求"""
    data: str = Field(..., description="要加密的数据")
    user_id: Optional[str] = Field(None, description="用户ID（可选）")


class EncryptResponse(BaseModel):
    """加密响应"""
    success: bool = Field(..., description="是否成功")
    encrypted_data: str = Field(..., description="加密后的数据")
    encryption_available: bool = Field(..., description="加密功能是否可用")
    timestamp: datetime = Field(default_factory=datetime.now, description="时间戳")


class DecryptRequest(BaseModel):
    """解密请求"""
    encrypted_data: str = Field(..., description="加密的数据")
    user_id: Optional[str] = Field(None, description="用户ID（可选）")


class DecryptResponse(BaseModel):
    """解密响应"""
    success: bool = Field(..., description="是否成功")
    decrypted_data: str = Field(..., description="解密后的数据")
    timestamp: datetime = Field(default_factory=datetime.now, description="时间戳")


class AnonymizeRequest(BaseModel):
    """匿名化请求"""
    user_id: str = Field(..., description="原始用户ID")
    enable_hashing: bool = Field(True, description="是否启用哈希匿名化")


class AnonymizeResponse(BaseModel):
    """匿名化响应"""
    success: bool = Field(..., description="是否成功")
    original_user_id: str = Field(..., description="原始用户ID")
    anonymized_user_id: str = Field(..., description="匿名化后的用户ID")
    anonymization_enabled: bool = Field(..., description="匿名化是否启用")
    timestamp: datetime = Field(default_factory=datetime.now, description="时间戳")


class DataCleanupRequest(BaseModel):
    """数据清理请求"""
    dry_run: bool = Field(True, description="试运行模式，只检查不删除")
    storage_type: str = Field("all", description="存储类型: all/dict/sqlite/file")


class DataCleanupResponse(BaseModel):
    """数据清理响应"""
    success: bool = Field(..., description="是否成功")
    total_count: int = Field(..., description="总数据数量")
    expired_count: int = Field(..., description="过期数据数量")
    cleaned_count: int = Field(..., description="实际清理数量")
    dry_run: bool = Field(..., description="是否为试运行")
    deleted_keys: List[str] = Field(default_factory=list, description="删除的键列表（前10个）")
    timestamp: datetime = Field(default_factory=datetime.now, description="时间戳")


class DataExportRequest(BaseModel):
    """数据导出请求"""
    user_id: str = Field(..., description="用户ID")
    include_emotion_history: bool = Field(True, description="是否包含情绪历史")
    include_interaction_history: bool = Field(True, description="是否包含交互历史")
    max_emotion_history: int = Field(100, description="最大情绪历史数量")
    max_interaction_history: int = Field(200, description="最大交互历史数量")


class DataExportResponse(BaseModel):
    """数据导出响应"""
    success: bool = Field(..., description="是否成功")
    user_id: str = Field(..., description="用户ID")
    export_timestamp: datetime = Field(..., description="导出时间戳")
    profile: Dict[str, Any] = Field(default_factory=dict, description="用户画像数据")
    emotion_history: List[Dict[str, Any]] = Field(default_factory=list, description="情绪历史")
    interaction_history: List[Dict[str, Any]] = Field(default_factory=list, description="交互历史")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="元数据")
    message: str = Field(..., description="结果消息")


class AccountDeletionRequest(BaseModel):
    """账号注销请求"""
    user_id: str = Field(..., description="用户ID")
    confirm_deletion: bool = Field(..., description="确认删除")
    reason: Optional[str] = Field(None, description="注销原因")


class AccountDeletionResponse(BaseModel):
    """账号注销响应"""
    success: bool = Field(..., description="是否成功")
    user_id: str = Field(..., description="用户ID")
    deleted_from: List[str] = Field(default_factory=list, description="删除的位置列表")
    errors: List[str] = Field(default_factory=list, description="错误列表")
    message: str = Field(..., description="结果消息")
    timestamp: datetime = Field(default_factory=datetime.now, description="时间戳")


class PrivacyEventQuery(BaseModel):
    """隐私事件查询"""
    event_type: Optional[str] = Field(None, description="事件类型过滤")
    start_time: Optional[datetime] = Field(None, description="开始时间")
    end_time: Optional[datetime] = Field(None, description="结束时间")
    limit: int = Field(100, description="返回数量限制", ge=1, le=1000)
    offset: int = Field(0, description="偏移量", ge=0)


class PrivacyEventResponse(BaseModel):
    """隐私事件响应"""
    id: str = Field(..., description="事件ID")
    timestamp: datetime = Field(..., description="时间戳")
    event_type: str = Field(..., description="事件类型")
    description: str = Field(..., description="描述")
    affected_items: List[str] = Field(default_factory=list, description="受影响的项目")


class PrivacyLogResponse(BaseModel):
    """隐私日志响应"""
    success: bool = Field(..., description="是否成功")
    total_events: int = Field(..., description="总事件数")
    events: List[PrivacyEventResponse] = Field(default_factory=list, description="事件列表")
    query_params: Dict[str, Any] = Field(default_factory=dict, description="查询参数")


class PrivacyStatsResponse(BaseModel):
    """隐私统计响应"""
    success: bool = Field(..., description="是否成功")
    policy: Dict[str, Any] = Field(default_factory=dict, description="隐私策略")
    crypto: Dict[str, Any] = Field(default_factory=dict, description="加密状态")
    events: Dict[str, Any] = Field(default_factory=dict, description="事件统计")
    timestamp: datetime = Field(default_factory=datetime.now, description="时间戳")


class FLModelType(str, Enum):
    """联邦学习模型类型"""
    TEXT_EMOTION = "text_emotion"
    FACE_EMOTION = "face_emotion"
    VOICE_EMOTION = "voice_emotion"
    RECOMMENDATION = "recommendation"
    FUSION = "fusion"


class FLTrainRequest(BaseModel):
    """联邦学习训练请求"""
    model_type: FLModelType = Field(FLModelType.RECOMMENDATION, description="模型类型")
    num_samples: int = Field(100, description="训练样本数量", ge=10)
    local_epochs: int = Field(3, description="本地训练轮数", ge=1)
    batch_size: int = Field(32, description="批次大小", ge=8)
    learning_rate: float = Field(0.01, description="学习率", ge=0.0001)
    enable_dp: bool = Field(True, description="是否启用差分隐私")
    use_synthetic_data: bool = Field(True, description="是否使用合成数据")


class FLTrainResponse(BaseModel):
    """联邦学习训练响应"""
    success: bool = Field(..., description="是否成功")
    client_id: str = Field(..., description="客户端ID")
    model_type: str = Field(..., description="模型类型")
    round_num: int = Field(..., description="轮数")
    num_samples: int = Field(..., description="样本数量")
    metrics: Dict[str, float] = Field(default_factory=dict, description="训练指标")
    dp_applied: bool = Field(..., description="是否应用了差分隐私")
    timestamp: datetime = Field(default_factory=datetime.now, description="时间戳")


class FLStatsResponse(BaseModel):
    """联邦学习统计响应"""
    success: bool = Field(..., description="是否成功")
    client_id: str = Field(..., description="客户端ID")
    current_round: int = Field(..., description="当前轮数")
    config: Dict[str, Any] = Field(default_factory=dict, description="配置")
    local_models: Dict[str, bool] = Field(default_factory=dict, description="本地模型状态")
    global_models: Dict[str, bool] = Field(default_factory=dict, description="全局模型状态")
    pending_updates: Dict[str, int] = Field(default_factory=dict, description="待处理更新")
    model_save_dir: str = Field(..., description="模型保存目录")


class OfflineMode(str, Enum):
    """离线模式"""
    AUTO = "auto"
    FORCE_ONLINE = "force_online"
    FORCE_OFFLINE = "force_offline"


class NetworkStatus(str, Enum):
    """网络状态"""
    ONLINE = "online"
    OFFLINE = "offline"
    UNKNOWN = "unknown"


class OfflineConfigRequest(BaseModel):
    """离线配置请求"""
    mode: OfflineMode = Field(OfflineMode.AUTO, description="离线模式")
    enable_local_cache: bool = Field(True, description="是否启用本地缓存")
    cache_max_size_mb: int = Field(500, description="缓存最大大小(MB)", ge=10)
    sync_on_reconnect: bool = Field(True, description="重连时同步")


class OfflineStatusResponse(BaseModel):
    """离线状态响应"""
    success: bool = Field(..., description="是否成功")
    mode: str = Field(..., description="当前模式")
    network_status: str = Field(..., description="网络状态")
    is_online: bool = Field(..., description="是否在线")
    is_offline: bool = Field(..., description="是否离线")
    offline_features: List[str] = Field(default_factory=list, description="离线可用功能")
    pending_sync_operations: int = Field(..., description="待同步操作数量")
    cache: Dict[str, Any] = Field(default_factory=dict, description="缓存状态")
    config: Dict[str, Any] = Field(default_factory=dict, description="配置信息")


class CacheOperationRequest(BaseModel):
    """缓存操作请求"""
    key: str = Field(..., description="缓存键")
    data: Optional[Any] = Field(None, description="缓存数据（仅用于设置）")
    ttl_seconds: Optional[int] = Field(None, description="过期时间（秒）")


class CacheResponse(BaseModel):
    """缓存响应"""
    success: bool = Field(..., description="是否成功")
    key: str = Field(..., description="缓存键")
    data: Optional[Any] = Field(None, description="缓存数据")
    exists: bool = Field(..., description="是否存在")
    timestamp: datetime = Field(default_factory=datetime.now, description="时间戳")
