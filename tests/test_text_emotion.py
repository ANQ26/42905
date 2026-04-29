"""
文本情绪识别测试
===============
测试文本情绪识别功能
"""
import pytest
from typing import Dict
from app.config import Settings
from app.multimodal.text_emotion import TextEmotionRecognizer, TextEmotionResult


class TestTextEmotionRecognizer:
    """文本情绪识别器测试"""
    
    def test_initialization(self, text_recognizer: TextEmotionRecognizer):
        """测试初始化"""
        assert text_recognizer is not None
        assert text_recognizer.settings is not None
    
    def test_empty_text(self, text_recognizer: TextEmotionRecognizer):
        """测试空文本"""
        result = text_recognizer.predict("")
        assert result.emotion == "neutral"
        assert result.processed_length == 0
    
    def test_whitespace_text(self, text_recognizer: TextEmotionRecognizer):
        """测试空白文本"""
        result = text_recognizer.predict("   ")
        assert result.emotion == "neutral"
        assert result.processed_length == 0
    
    def test_positive_text(self, text_recognizer: TextEmotionRecognizer):
        """测试积极文本"""
        result = text_recognizer.predict("今天天气真好，心情非常愉快！")
        assert result.emotion in ["happy", "neutral"]
        assert result.confidence >= 0.0
        assert result.processed_length > 0
    
    def test_negative_text(self, text_recognizer: TextEmotionRecognizer):
        """测试消极文本"""
        result = text_recognizer.predict("今天发生了很糟糕的事情，我感到非常难过。")
        assert result.emotion in ["sad", "neutral", "angry"]
        assert result.confidence >= 0.0
    
    def test_angry_text(self, text_recognizer: TextEmotionRecognizer):
        """测试愤怒文本"""
        result = text_recognizer.predict("这件事让我非常生气，简直无法忍受！")
        assert result.emotion in ["angry", "neutral", "sad"]
        assert result.confidence >= 0.0
    
    def test_probabilities_sum(self, text_recognizer: TextEmotionRecognizer):
        """测试概率之和"""
        result = text_recognizer.predict("这是一条测试文本")
        total = sum(result.probabilities.values())
        assert abs(total - 1.0) < 0.001 or total == 0
    
    def test_emotion_cn_mapping(self, text_recognizer: TextEmotionRecognizer, test_settings: Settings):
        """测试情绪中文映射"""
        result = text_recognizer.predict("测试文本")
        assert result.emotion_cn == test_settings.emotion_cn.get(result.emotion, result.emotion)
    
    def test_batch_predict(self, text_recognizer: TextEmotionRecognizer):
        """测试批量预测"""
        texts = [
            "我今天很开心",
            "我今天很难过",
            "今天天气一般"
        ]
        
        results = text_recognizer.batch_predict(texts)
        assert len(results) == 3
        for result in results:
            assert isinstance(result, TextEmotionResult)
    
    @pytest.mark.asyncio
    async def test_async_predict(self, text_recognizer: TextEmotionRecognizer):
        """测试异步预测"""
        result = await text_recognizer.predict_async("这是一条测试文本")
        assert isinstance(result, TextEmotionResult)
        assert result.text == "这是一条测试文本"


class TestEmotionMapping:
    """情绪映射测试"""
    
    def test_emotion_mapping_positive(self, text_recognizer: TextEmotionRecognizer):
        """测试积极情绪映射"""
        assert text_recognizer._map_emotion("positive") == "happy"
        assert text_recognizer._map_emotion("joy") == "happy"
        assert text_recognizer._map_emotion("happy") == "happy"
    
    def test_emotion_mapping_negative(self, text_recognizer: TextEmotionRecognizer):
        """测试消极情绪映射"""
        assert text_recognizer._map_emotion("negative") == "sad"
        assert text_recognizer._map_emotion("sadness") == "sad"
        assert text_recognizer._map_emotion("sad") == "sad"
    
    def test_emotion_mapping_anger(self, text_recognizer: TextEmotionRecognizer):
        """测试愤怒情绪映射"""
        assert text_recognizer._map_emotion("anger") == "angry"
        assert text_recognizer._map_emotion("angry") == "angry"
    
    def test_emotion_mapping_fear(self, text_recognizer: TextEmotionRecognizer):
        """测试恐惧情绪映射"""
        assert text_recognizer._map_emotion("fear") == "fearful"
        assert text_recognizer._map_emotion("fearful") == "fearful"
    
    def test_emotion_mapping_unknown(self, text_recognizer: TextEmotionRecognizer):
        """测试未知情绪映射"""
        assert text_recognizer._map_emotion("unknown") == "neutral"
        assert text_recognizer._map_emotion("") == "neutral"
