"""
系统配置模块
============
管理系统的各种配置参数和设置
"""
import os
from pathlib import Path
from typing import List, Optional
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """系统配置类"""
    
    # 应用基本设置
    app_name: str = "智能多模态情绪感知与个性化推荐系统"
    app_version: str = "1.0.0"
    debug: bool = Field(default_factory=lambda: os.getenv("DEBUG", "false").lower() == "true")
    
    # 数据存储路径
    data_dir: Path = Field(default_factory=lambda: Path(__file__).parent.parent / "data")
    model_dir: Path = Field(default_factory=lambda: Path(__file__).parent.parent / "models")
    upload_dir: Path = Field(default_factory=lambda: Path(__file__).parent.parent / "uploads")
    
    # 服务器配置
    server_host: str = "0.0.0.0"
    server_port: int = 8000
    
    # 情绪类别定义
    emotion_classes: List[str] = [
        "happy", "sad", "angry", "fearful", 
        "surprised", "disgusted", "neutral"
    ]
    emotion_cn: dict = {
        "happy": "开心",
        "sad": "悲伤",
        "angry": "愤怒",
        "fearful": "恐惧",
        "surprised": "惊讶",
        "disgusted": "厌恶",
        "neutral": "中性"
    }
    
    # 文本情绪识别配置
    text_model_name: str = "distilbert-base-uncased-finetuned-sst-2-english"
    text_max_length: int = 128
    text_threshold: float = 0.5
    
    # 面部表情识别配置
    face_model_name: str = "haarcascade_frontalface_default.xml"
    face_image_size: tuple = (48, 48)
    face_grayscale: bool = True
    
    # 语音情绪识别配置
    voice_sample_rate: int = 22050
    voice_duration: float = 3.0  # 秒
    voice_n_mfcc: int = 40
    voice_n_mels: int = 128
    
    # 多模态融合配置
    fusion_weights: dict = {
        "text": 0.35,
        "face": 0.35,
        "voice": 0.30
    }
    fusion_method: str = "weighted_average"  # weighted_average, majority_vote, stacking
    
    # 推荐系统配置
    recommendation_types: List[str] = ["music", "video", "reading", "therapy"]
    recommendation_limit: int = 10
    collaborative_filtering_enabled: bool = True
    
    # 模型优化配置
    use_onnx: bool = False  # 是否使用ONNX加速
    use_gpu: bool = Field(default_factory=lambda: os.getenv("USE_GPU", "true").lower() == "true")
    precision: str = "fp32"  # fp32, fp16, int8
    
    # 隐私保护配置
    privacy_enabled: bool = True
    data_retention_days: int = 30
    enable_encryption: bool = True
    anonymize_user_data: bool = False
    log_privacy_events: bool = True
    allow_data_export: bool = True
    allow_data_deletion: bool = True
    
    # 隐私事件日志配置
    event_log_max_entries: int = 10000
    event_log_rotation_days: int = 7
    
    # 联邦学习配置
    fl_enabled: bool = True
    fl_num_rounds: int = 10
    fl_local_epochs: int = 3
    fl_batch_size: int = 32
    fl_learning_rate: float = 0.01
    fl_enable_dp: bool = True
    fl_dp_epsilon: float = 1.0
    fl_dp_noise_multiplier: float = 0.1
    
    # 离线部署配置
    offline_enabled: bool = True
    offline_mode: str = "auto"
    enable_local_cache: bool = True
    cache_max_size_mb: int = 500
    sync_on_reconnect: bool = True
    network_check_interval: int = 30
    
    # 日志配置
    log_level: str = "INFO"
    log_format: str = "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>"
    
    # 缓存配置
    cache_ttl: int = 300  # 秒
    max_cache_size: int = 1000
    
    @field_validator('data_dir', 'model_dir', 'upload_dir', mode='before')
    @classmethod
    def ensure_dir(cls, v):
        """确保目录存在"""
        path = Path(v) if isinstance(v, str) else v
        path.mkdir(parents=True, exist_ok=True)
        return path
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"


class DevelopmentSettings(Settings):
    """开发环境配置"""
    debug: bool = True
    log_level: str = "DEBUG"


class ProductionSettings(Settings):
    """生产环境配置"""
    debug: bool = False
    log_level: str = "WARNING"
    use_onnx: bool = True
    precision: str = "fp16"


def get_settings() -> Settings:
    """获取当前环境配置"""
    env = os.getenv("ENVIRONMENT", "development").lower()
    
    if env == "production":
        return ProductionSettings()
    else:
        return DevelopmentSettings()
