"""
文本情绪识别模块
===============
使用NLP和迁移学习技术实现文本情绪识别
支持多语言，使用预训练模型进行微调
"""
import asyncio
from typing import List, Dict, Optional, Tuple
from pathlib import Path
from dataclasses import dataclass
from loguru import logger

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence
from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification,
    pipeline,
    TextClassificationPipeline
)

from app.config import Settings


@dataclass
class TextEmotionResult:
    """文本情绪识别结果"""
    text: str
    emotion: str
    emotion_cn: str
    confidence: float
    probabilities: Dict[str, float]
    processed_length: int
    model_used: str


class TextEmotionRecognizer:
    """
    文本情绪识别器
    
    使用迁移学习技术，基于预训练的BERT/Transformer模型
    支持中英文多语言文本情绪识别
    """
    
    EMOTION_MAPPING = {
        "positive": "happy",
        "negative": "sad",
        "neutral": "neutral",
        "joy": "happy",
        "sadness": "sad",
        "anger": "angry",
        "fear": "fearful",
        "surprise": "surprised",
        "disgust": "disgusted",
        "love": "happy",
        "admiration": "happy",
        "approval": "happy",
        "caring": "happy",
        "excitement": "happy",
        "gratitude": "happy",
        "desire": "happy",
        "optimism": "happy",
        "pride": "happy",
        "relief": "happy",
        "remorse": "sad",
        "embarrassment": "sad",
        "grief": "sad",
        "disappointment": "sad",
        "annoyance": "angry",
        "confusion": "fearful",
        "curiosity": "neutral",
        "realization": "neutral",
        "nervousness": "fearful"
    }
    
    def __init__(self, settings: Settings):
        """
        初始化文本情绪识别器
        
        Args:
            settings: 系统配置
        """
        self.settings = settings
        self.device = self._get_device()
        self.tokenizer: Optional[AutoTokenizer] = None
        self.model: Optional[AutoModelForSequenceClassification] = None
        self.pipeline: Optional[TextClassificationPipeline] = None
        self.model_name = settings.text_model_name
        self.max_length = settings.text_max_length
        self._is_loaded = False
        
    def _get_device(self) -> torch.device:
        """获取计算设备"""
        if self.settings.use_gpu and torch.cuda.is_available():
            logger.info("使用GPU进行文本情绪识别")
            return torch.device("cuda")
        else:
            logger.info("使用CPU进行文本情绪识别")
            return torch.device("cpu")
    
    def load_model(self):
        """
        加载预训练模型
        
        使用迁移学习，加载HuggingFace预训练模型
        """
        if self._is_loaded:
            logger.debug("模型已加载，跳过加载步骤")
            return
        
        logger.info(f"正在加载文本情绪识别模型: {self.model_name}")
        
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                local_files_only=False  # 允许从HuggingFace下载
            )
            
            self.model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name,
                local_files_only=False
            )
            
            self.model = self.model.to(self.device)
            self.model.eval()
            
            self.pipeline = pipeline(
                "text-classification",
                model=self.model,
                tokenizer=self.tokenizer,
                device=self.device.index if self.device.type == "cuda" else -1,
                return_all_scores=True
            )
            
            self._is_loaded = True
            logger.success(f"文本情绪识别模型加载完成")
            
        except Exception as e:
            logger.error(f"加载模型失败: {e}")
            logger.warning("将使用简化的规则引擎作为备选方案")
            self._is_loaded = False
            self.tokenizer = None
            self.model = None
            self.pipeline = None
    
    def _map_emotion(self, label: str) -> str:
        """
        将模型输出的标签映射到标准情绪类别
        
        Args:
            label: 模型输出的标签
            
        Returns:
            标准情绪类别
        """
        label_lower = label.lower().replace("label_", "")
        
        if label_lower in self.settings.emotion_classes:
            return label_lower
        
        if label_lower in self.EMOTION_MAPPING:
            return self.EMOTION_MAPPING[label_lower]
        
        if "positive" in label_lower or "joy" in label_lower or "happy" in label_lower:
            return "happy"
        elif "negative" in label_lower or "sad" in label_lower:
            return "sad"
        elif "angry" in label_lower:
            return "angry"
        elif "fear" in label_lower:
            return "fearful"
        elif "surprise" in label_lower:
            return "surprised"
        elif "disgust" in label_lower:
            return "disgusted"
        
        return "neutral"
    
    def _simple_rule_based(self, text: str) -> Dict[str, float]:
        """
        简单的基于规则的情绪识别（备选方案）
        
        Args:
            text: 输入文本
            
        Returns:
            情绪概率字典
        """
        text_lower = text.lower()
        
        positive_words = ["开心", "快乐", "高兴", "兴奋", "喜欢", "爱", "好", "棒", 
                         "excellent", "great", "happy", "love", "wonderful", "amazing",
                         "joy", "excited", "pleased", "satisfied", "delighted"]
        negative_words = ["伤心", "难过", "悲伤", "痛苦", "讨厌", "恨", "坏", "差",
                          "sad", "unhappy", "hate", "terrible", "awful", "bad",
                          "depressed", "miserable", "gloomy", "melancholy"]
        angry_words = ["生气", "愤怒", "恼火", "发火",
                       "angry", "furious", "annoyed", "irritated", "enraged"]
        fear_words = ["害怕", "恐惧", "担心", "焦虑",
                      "fear", "afraid", "scared", "worried", "anxious", "terrified"]
        
        scores = {emotion: 0.0 for emotion in self.settings.emotion_classes}
        scores["neutral"] = 0.5
        
        for word in positive_words:
            if word in text_lower:
                scores["happy"] += 0.15
                scores["neutral"] -= 0.05
        
        for word in negative_words:
            if word in text_lower:
                scores["sad"] += 0.15
                scores["neutral"] -= 0.05
        
        for word in angry_words:
            if word in text_lower:
                scores["angry"] += 0.2
                scores["neutral"] -= 0.05
        
        for word in fear_words:
            if word in text_lower:
                scores["fearful"] += 0.2
                scores["neutral"] -= 0.05
        
        total = sum(scores.values())
        if total > 0:
            scores = {k: v / total for k, v in scores.items()}
        
        return scores
    
    def predict(self, text: str) -> TextEmotionResult:
        """
        预测文本情绪
        
        Args:
            text: 输入文本
            
        Returns:
            情绪识别结果
        """
        if not text or not text.strip():
            return TextEmotionResult(
                text="",
                emotion="neutral",
                emotion_cn=self.settings.emotion_cn["neutral"],
                confidence=0.5,
                probabilities={e: 1/7 if e == "neutral" else 0 for e in self.settings.emotion_classes},
                processed_length=0,
                model_used="none"
            )
        
        processed_text = text.strip()
        text_length = len(processed_text)
        
        if self._is_loaded and self.pipeline is not None:
            try:
                results = self.pipeline(processed_text)
                
                probabilities = {emotion: 0.0 for emotion in self.settings.emotion_classes}
                
                if isinstance(results, list):
                    for result in results[0] if isinstance(results[0], list) else results:
                        mapped_emotion = self._map_emotion(result["label"])
                        probabilities[mapped_emotion] += result["score"]
                
                total = sum(probabilities.values())
                if total > 0:
                    probabilities = {k: v / total for k, v in probabilities.items()}
                
                dominant_emotion = max(probabilities, key=probabilities.get)
                confidence = probabilities[dominant_emotion]
                
                return TextEmotionResult(
                    text=processed_text,
                    emotion=dominant_emotion,
                    emotion_cn=self.settings.emotion_cn[dominant_emotion],
                    confidence=float(confidence),
                    probabilities={k: float(v) for k, v in probabilities.items()},
                    processed_length=text_length,
                    model_used=self.model_name
                )
                
            except Exception as e:
                logger.warning(f"模型预测失败，使用规则引擎: {e}")
        
        probabilities = self._simple_rule_based(processed_text)
        dominant_emotion = max(probabilities, key=probabilities.get)
        confidence = probabilities[dominant_emotion]
        
        return TextEmotionResult(
            text=processed_text,
            emotion=dominant_emotion,
            emotion_cn=self.settings.emotion_cn[dominant_emotion],
            confidence=float(confidence),
            probabilities={k: float(v) for k, v in probabilities.items()},
            processed_length=text_length,
            model_used="rule_based"
        )
    
    async def predict_async(self, text: str) -> TextEmotionResult:
        """
        异步预测文本情绪
        
        Args:
            text: 输入文本
            
        Returns:
            情绪识别结果
        """
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.predict, text)
    
    def batch_predict(self, texts: List[str]) -> List[TextEmotionResult]:
        """
        批量预测文本情绪
        
        Args:
            texts: 文本列表
            
        Returns:
            情绪识别结果列表
        """
        return [self.predict(text) for text in texts]
