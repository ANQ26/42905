"""
测试配置
=======
pytest fixtures和配置
"""
import pytest
import sys
from pathlib import Path
from datetime import datetime

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from app.config import Settings, get_settings
from app.multimodal.text_emotion import TextEmotionRecognizer
from app.multimodal.face_emotion import FaceEmotionRecognizer
from app.multimodal.voice_emotion import VoiceEmotionRecognizer
from app.multimodal.fusion_engine import MultimodalFusionEngine
from app.recommendation.recommender import HybridRecommender
from app.recommendation.content_store import ContentStore


@pytest.fixture
def test_settings() -> Settings:
    """测试配置"""
    settings = Settings()
    settings.debug = True
    settings.data_retention_days = 7
    return settings


@pytest.fixture
def text_recognizer(test_settings: Settings) -> TextEmotionRecognizer:
    """文本情绪识别器fixture"""
    recognizer = TextEmotionRecognizer(test_settings)
    recognizer.load_model()
    return recognizer


@pytest.fixture
def face_recognizer(test_settings: Settings) -> FaceEmotionRecognizer:
    """面部表情识别器fixture"""
    recognizer = FaceEmotionRecognizer(test_settings)
    recognizer.load_model()
    return recognizer


@pytest.fixture
def voice_recognizer(test_settings: Settings) -> VoiceEmotionRecognizer:
    """语音情绪识别器fixture"""
    recognizer = VoiceEmotionRecognizer(test_settings)
    recognizer.load_model()
    return recognizer


@pytest.fixture
def fusion_engine(test_settings: Settings) -> MultimodalFusionEngine:
    """多模态融合引擎fixture"""
    engine = MultimodalFusionEngine(test_settings)
    import asyncio
    asyncio.run(engine.load_models())
    return engine


@pytest.fixture
def content_store(test_settings: Settings) -> ContentStore:
    """内容存储fixture"""
    store = ContentStore(test_settings)
    store.initialize()
    return store


@pytest.fixture
def recommender(test_settings: Settings) -> HybridRecommender:
    """推荐引擎fixture"""
    rec = HybridRecommender(test_settings)
    rec.initialize()
    return rec


@pytest.fixture
def test_user_id() -> str:
    """测试用户ID"""
    return f"test_user_{datetime.now().strftime('%Y%m%d%H%M%S')}"
