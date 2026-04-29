"""
多模态情绪识别模块
=================
包含文本、面部表情、语音三种模态的情绪识别功能
"""

from app.multimodal.text_emotion import TextEmotionRecognizer
from app.multimodal.face_emotion import FaceEmotionRecognizer
from app.multimodal.voice_emotion import VoiceEmotionRecognizer
from app.multimodal.fusion_engine import MultimodalFusionEngine

__all__ = [
    "TextEmotionRecognizer",
    "FaceEmotionRecognizer", 
    "VoiceEmotionRecognizer",
    "MultimodalFusionEngine"
]
