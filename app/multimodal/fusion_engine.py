"""
多模态融合引擎
=============
整合文本、面部表情、语音三种模态的情绪预测结果
支持多种融合策略：加权平均、多数投票、堆叠集成
"""
import asyncio
from typing import List, Dict, Optional, Tuple, Any
from pathlib import Path
from dataclasses import dataclass, field
from datetime import datetime
from loguru import logger

import numpy as np

from app.config import Settings
from app.multimodal.text_emotion import TextEmotionRecognizer, TextEmotionResult
from app.multimodal.face_emotion import FaceEmotionRecognizer, FaceEmotionResult
from app.multimodal.voice_emotion import VoiceEmotionRecognizer, VoiceEmotionResult


@dataclass
class ModalityResult:
    """单一模态的识别结果"""
    modality: str
    available: bool
    emotion: Optional[str] = None
    emotion_cn: Optional[str] = None
    confidence: Optional[float] = None
    probabilities: Dict[str, float] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class FusionResult:
    """多模态融合后的最终结果"""
    timestamp: datetime
    dominant_emotion: str
    dominant_emotion_cn: str
    confidence: float
    probabilities: Dict[str, float]
    modalities: Dict[str, ModalityResult]
    fusion_method: str
    fusion_weights: Dict[str, float]
    available_modalities: List[str]
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        return {
            "timestamp": self.timestamp.isoformat(),
            "dominant_emotion": self.dominant_emotion,
            "dominant_emotion_cn": self.dominant_emotion_cn,
            "confidence": self.confidence,
            "probabilities": self.probabilities,
            "modalities": {
                name: {
                    "modality": res.modality,
                    "available": res.available,
                    "emotion": res.emotion,
                    "emotion_cn": res.emotion_cn,
                    "confidence": res.confidence,
                    "probabilities": res.probabilities,
                    "metadata": res.metadata
                }
                for name, res in self.modalities.items()
            },
            "fusion_method": self.fusion_method,
            "fusion_weights": self.fusion_weights,
            "available_modalities": self.available_modalities
        }


class MultimodalFusionEngine:
    """
    多模态融合引擎
    
    支持多种融合策略:
    1. 加权平均 (weighted_average): 根据配置权重加权各模态的概率
    2. 多数投票 (majority_vote): 各模态投票选择主导情绪
    3. 动态权重 (dynamic_weight): 根据各模态的置信度动态调整权重
    4. 堆叠集成 (stacking): 使用元分类器进行融合
    """
    
    def __init__(self, settings: Settings):
        """
        初始化多模态融合引擎
        
        Args:
            settings: 系统配置
        """
        self.settings = settings
        self.text_recognizer: Optional[TextEmotionRecognizer] = None
        self.face_recognizer: Optional[FaceEmotionRecognizer] = None
        self.voice_recognizer: Optional[VoiceEmotionRecognizer] = None
        self.fusion_method = settings.fusion_method
        self.base_weights = settings.fusion_weights.copy()
        self._is_initialized = False
        
    async def load_models(self):
        """
        异步加载所有模态的识别模型
        """
        logger.info("正在初始化多模态融合引擎...")
        
        logger.info("正在加载文本情绪识别器...")
        self.text_recognizer = TextEmotionRecognizer(self.settings)
        self.text_recognizer.load_model()
        
        logger.info("正在加载面部表情识别器...")
        self.face_recognizer = FaceEmotionRecognizer(self.settings)
        self.face_recognizer.load_model()
        
        logger.info("正在加载语音情绪识别器...")
        self.voice_recognizer = VoiceEmotionRecognizer(self.settings)
        self.voice_recognizer.load_model()
        
        self._is_initialized = True
        logger.success("多模态融合引擎初始化完成")
    
    def _normalize_probabilities(
        self, 
        probabilities: Dict[str, float]
    ) -> Dict[str, float]:
        """
        标准化概率分布，确保所有情绪类别都有值
        
        Args:
            probabilities: 原始概率字典
            
        Returns:
            标准化后的概率字典
        """
        normalized = {}
        for emotion in self.settings.emotion_classes:
            normalized[emotion] = probabilities.get(emotion, 0.0)
        
        total = sum(normalized.values())
        if total > 0:
            normalized = {k: v / total for k, v in normalized.items()}
        else:
            base = 1.0 / len(self.settings.emotion_classes)
            normalized = {k: base for k in normalized}
        
        return normalized
    
    async def _analyze_text(
        self, 
        text: Optional[str]
    ) -> ModalityResult:
        """
        分析文本模态
        
        Args:
            text: 输入文本
            
        Returns:
            文本模态结果
        """
        if text is None or text.strip() == "":
            return ModalityResult(
                modality="text",
                available=False,
                probabilities={e: 0.0 for e in self.settings.emotion_classes}
            )
        
        try:
            result = await self.text_recognizer.predict_async(text)
            
            return ModalityResult(
                modality="text",
                available=True,
                emotion=result.emotion,
                emotion_cn=result.emotion_cn,
                confidence=result.confidence,
                probabilities=self._normalize_probabilities(result.probabilities),
                metadata={
                    "processed_length": result.processed_length,
                    "model_used": result.model_used
                }
            )
        except Exception as e:
            logger.error(f"文本情绪识别失败: {e}")
            return ModalityResult(
                modality="text",
                available=False,
                probabilities={e: 0.0 for e in self.settings.emotion_classes}
            )
    
    async def _analyze_face(
        self, 
        image_path: Optional[Path]
    ) -> ModalityResult:
        """
        分析面部表情模态
        
        Args:
            image_path: 图像文件路径
            
        Returns:
            面部表情模态结果
        """
        if image_path is None or not image_path.exists():
            return ModalityResult(
                modality="face",
                available=False,
                probabilities={e: 0.0 for e in self.settings.emotion_classes}
            )
        
        try:
            result = await self.face_recognizer.predict_async(image_path)
            
            return ModalityResult(
                modality="face",
                available=True,
                emotion=result.emotion,
                emotion_cn=result.emotion_cn,
                confidence=result.confidence,
                probabilities=self._normalize_probabilities(result.probabilities),
                metadata={
                    "face_detected": result.face_detected,
                    "face_count": result.face_count,
                    "bounding_box": result.bounding_box,
                    "model_used": result.model_used
                }
            )
        except Exception as e:
            logger.error(f"面部表情识别失败: {e}")
            return ModalityResult(
                modality="face",
                available=False,
                probabilities={e: 0.0 for e in self.settings.emotion_classes}
            )
    
    async def _analyze_voice(
        self, 
        audio_path: Optional[Path]
    ) -> ModalityResult:
        """
        分析语音模态
        
        Args:
            audio_path: 音频文件路径
            
        Returns:
            语音模态结果
        """
        if audio_path is None or not audio_path.exists():
            return ModalityResult(
                modality="voice",
                available=False,
                probabilities={e: 0.0 for e in self.settings.emotion_classes}
            )
        
        try:
            result = await self.voice_recognizer.predict_async(audio_path)
            
            return ModalityResult(
                modality="voice",
                available=True,
                emotion=result.emotion,
                emotion_cn=result.emotion_cn,
                confidence=result.confidence,
                probabilities=self._normalize_probabilities(result.probabilities),
                metadata={
                    "duration": result.duration,
                    "sample_rate": result.sample_rate,
                    "audio_features": result.audio_features,
                    "model_used": result.model_used
                }
            )
        except Exception as e:
            logger.error(f"语音情绪识别失败: {e}")
            return ModalityResult(
                modality="voice",
                available=False,
                probabilities={e: 0.0 for e in self.settings.emotion_classes}
            )
    
    def _weighted_average_fusion(
        self,
        modality_results: Dict[str, ModalityResult],
        weights: Dict[str, float]
    ) -> Tuple[Dict[str, float], Dict[str, float]]:
        """
        加权平均融合策略
        
        Args:
            modality_results: 各模态的识别结果
            weights: 各模态的权重
            
        Returns:
            (融合后的概率分布, 实际使用的权重)
        """
        available_modalities = [
            name for name, res in modality_results.items() 
            if res.available
        ]
        
        if not available_modalities:
            base = 1.0 / len(self.settings.emotion_classes)
            return (
                {e: base for e in self.settings.emotion_classes},
                {}
            )
        
        total_weight = sum(weights.get(name, 0) for name in available_modalities)
        if total_weight <= 0:
            total_weight = len(available_modalities)
            actual_weights = {name: 1.0 / total_weight for name in available_modalities}
        else:
            actual_weights = {
                name: weights.get(name, 0) / total_weight 
                for name in available_modalities
            }
        
        fused_probs = {e: 0.0 for e in self.settings.emotion_classes}
        
        for name in available_modalities:
            res = modality_results[name]
            weight = actual_weights[name]
            
            for emotion in self.settings.emotion_classes:
                fused_probs[emotion] += res.probabilities.get(emotion, 0) * weight
        
        return fused_probs, actual_weights
    
    def _majority_vote_fusion(
        self,
        modality_results: Dict[str, ModalityResult]
    ) -> Tuple[Dict[str, float], Dict[str, float]]:
        """
        多数投票融合策略
        
        Args:
            modality_results: 各模态的识别结果
            
        Returns:
            (融合后的概率分布, 投票权重)
        """
        available_modalities = [
            name for name, res in modality_results.items() 
            if res.available and res.emotion is not None
        ]
        
        if not available_modalities:
            base = 1.0 / len(self.settings.emotion_classes)
            return (
                {e: base for e in self.settings.emotion_classes},
                {}
            )
        
        votes = {e: 0 for e in self.settings.emotion_classes}
        confidences = {}
        
        for name in available_modalities:
            res = modality_results[name]
            if res.emotion in votes:
                vote_weight = res.confidence if res.confidence else 1.0
                votes[res.emotion] += vote_weight
                confidences[name] = vote_weight
        
        total_votes = sum(votes.values())
        if total_votes > 0:
            probabilities = {k: v / total_votes for k, v in votes.items()}
        else:
            base = 1.0 / len(self.settings.emotion_classes)
            probabilities = {k: base for k in votes}
        
        total_conf = sum(confidences.values()) if confidences else len(available_modalities)
        vote_weights = {
            name: conf / total_conf 
            for name, conf in confidences.items()
        }
        
        return probabilities, vote_weights
    
    def _dynamic_weight_fusion(
        self,
        modality_results: Dict[str, ModalityResult]
    ) -> Tuple[Dict[str, float], Dict[str, float]]:
        """
        动态权重融合策略
        
        根据各模态的置信度动态调整权重
        
        Args:
            modality_results: 各模态的识别结果
            
        Returns:
            (融合后的概率分布, 动态权重)
        """
        available_modalities = [
            name for name, res in modality_results.items() 
            if res.available
        ]
        
        if not available_modalities:
            base = 1.0 / len(self.settings.emotion_classes)
            return (
                {e: base for e in self.settings.emotion_classes},
                {}
            )
        
        dynamic_weights = {}
        for name in available_modalities:
            res = modality_results[name]
            base_weight = self.base_weights.get(name, 0.25)
            confidence = res.confidence if res.confidence else 0.5
            dynamic_weights[name] = base_weight * confidence
        
        return self._weighted_average_fusion(modality_results, dynamic_weights)
    
    def _fuse_probabilities(
        self,
        modality_results: Dict[str, ModalityResult]
    ) -> Tuple[Dict[str, float], Dict[str, float], str]:
        """
        根据配置的融合策略进行概率融合
        
        Args:
            modality_results: 各模态的识别结果
            
        Returns:
            (融合后的概率分布, 使用的权重, 融合方法)
        """
        method = self.fusion_method
        
        if method == "majority_vote":
            probs, weights = self._majority_vote_fusion(modality_results)
            return probs, weights, "majority_vote"
        
        elif method == "dynamic_weight":
            probs, weights = self._dynamic_weight_fusion(modality_results)
            return probs, weights, "dynamic_weight"
        
        else:
            probs, weights = self._weighted_average_fusion(
                modality_results, 
                self.base_weights
            )
            return probs, weights, "weighted_average"
    
    async def predict(
        self,
        text: Optional[str] = None,
        image_path: Optional[Path] = None,
        audio_path: Optional[Path] = None
    ) -> FusionResult:
        """
        多模态情绪预测
        
        并行分析所有可用的模态，然后融合结果
        
        Args:
            text: 文本输入
            image_path: 面部表情图像路径
            audio_path: 语音片段路径
            
        Returns:
            融合后的情绪识别结果
        """
        if not self._is_initialized:
            await self.load_models()
        
        logger.info("开始多模态情绪分析...")
        
        tasks = []
        if text is not None:
            tasks.append(self._analyze_text(text))
        else:
            tasks.append(asyncio.sleep(0, result=ModalityResult(
                modality="text",
                available=False,
                probabilities={e: 0.0 for e in self.settings.emotion_classes}
            )))
        
        if image_path is not None:
            tasks.append(self._analyze_face(image_path))
        else:
            tasks.append(asyncio.sleep(0, result=ModalityResult(
                modality="face",
                available=False,
                probabilities={e: 0.0 for e in self.settings.emotion_classes}
            )))
        
        if audio_path is not None:
            tasks.append(self._analyze_voice(audio_path))
        else:
            tasks.append(asyncio.sleep(0, result=ModalityResult(
                modality="voice",
                available=False,
                probabilities={e: 0.0 for e in self.settings.emotion_classes}
            )))
        
        text_result, face_result, voice_result = await asyncio.gather(*tasks)
        
        modality_results = {
            "text": text_result,
            "face": face_result,
            "voice": voice_result
        }
        
        available_modalities = [
            name for name, res in modality_results.items() 
            if res.available
        ]
        logger.info(f"可用模态: {available_modalities}")
        
        fused_probs, used_weights, actual_method = self._fuse_probabilities(modality_results)
        
        dominant_emotion = max(fused_probs, key=fused_probs.get)
        confidence = fused_probs[dominant_emotion]
        
        result = FusionResult(
            timestamp=datetime.now(),
            dominant_emotion=dominant_emotion,
            dominant_emotion_cn=self.settings.emotion_cn[dominant_emotion],
            confidence=float(confidence),
            probabilities={k: float(v) for k, v in fused_probs.items()},
            modalities=modality_results,
            fusion_method=actual_method,
            fusion_weights=used_weights,
            available_modalities=available_modalities
        )
        
        logger.info(
            f"多模态融合结果: 主导情绪={result.dominant_emotion_cn}, "
            f"置信度={result.confidence:.4f}, "
            f"融合方法={result.fusion_method}"
        )
        
        return result
