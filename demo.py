"""
系统演示脚本
===========
展示智能多模态情绪感知与个性化推荐系统的完整功能
"""
import asyncio
import sys
from pathlib import Path
from datetime import datetime
from typing import Optional

project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from loguru import logger

from app.config import Settings
from main import EmotionRecommendationSystem


class SystemDemo:
    """系统演示类"""
    
    def __init__(self):
        self.settings = Settings()
        self.system: Optional[EmotionRecommendationSystem] = None
        self.demo_user_id = f"demo_user_{datetime.now().strftime('%Y%m%d%H%M%S')}"
        
    async def setup(self):
        """初始化系统"""
        logger.info("=" * 60)
        logger.info("智能多模态情绪感知与个性化推荐系统 - 演示模式")
        logger.info("=" * 60)
        
        logger.info("\n[步骤 1] 初始化系统...")
        self.system = EmotionRecommendationSystem(self.settings)
        await self.system.initialize()
        
        logger.success("系统初始化完成！\n")
        
    async def demo_text_emotion(self):
        """演示文本情绪识别"""
        logger.info("-" * 60)
        logger.info("[演示 1] 文本情绪识别")
        logger.info("-" * 60)
        
        test_texts = [
            ("今天天气真好，心情非常愉快！", "积极文本"),
            ("这件事让我非常生气，简直无法忍受！", "愤怒文本"),
            ("今天发生了很糟糕的事情，我感到非常难过。", "悲伤文本"),
            ("明天有一个重要的面试，我有点紧张。", "焦虑文本"),
            ("今天是普通的一天，没有特别的事情发生。", "中性文本")
        ]
        
        for text, description in test_texts:
            logger.info(f"\n测试 [{description}]: \"{text}\"")
            
            result = await self.system.recognize_emotion(
                text=text,
                user_id=self.demo_user_id
            )
            
            logger.info(f"  识别结果: {result.dominant_emotion_cn}")
            logger.info(f"  置信度: {result.confidence:.2%}")
            logger.info(f"  可用模态: {result.available_modalities}")
            
            for emotion, prob in result.probabilities.items():
                cn = self.settings.emotion_cn.get(emotion, emotion)
                if prob > 0.01:
                    logger.info(f"    - {cn}: {prob:.2%}")
        
        logger.info("\n" + "-" * 60)
        
    async def demo_face_emotion(self):
        """演示面部表情识别"""
        logger.info("\n" + "-" * 60)
        logger.info("[演示 2] 面部表情识别")
        logger.info("-" * 60)
        
        logger.info("\n面部表情识别功能说明:")
        logger.info("  - 支持上传面部图像进行表情识别")
        logger.info("  - 使用CNN模型进行特征提取和分类")
        logger.info("  - 支持检测图像中的人脸数量")
        logger.info("  - 可识别的表情: 开心、悲伤、愤怒、恐惧、惊讶、厌恶、中性")
        
        logger.info("\n使用方法:")
        logger.info("  1. 通过API端点 POST /api/v1/emotion/face 上传图像")
        logger.info("  2. 或使用系统方法: system.recognize_emotion(image_path=path)")
        
        logger.info("\n示例响应格式:")
        logger.info("""
        {
            "dominant_emotion": "happy",
            "dominant_emotion_cn": "开心",
            "confidence": 0.85,
            "face_detected": true,
            "face_count": 1
        }
        """)
        
        logger.info("\n" + "-" * 60)
        
    async def demo_voice_emotion(self):
        """演示语音情绪识别"""
        logger.info("\n" + "-" * 60)
        logger.info("[演示 3] 语音情绪识别")
        logger.info("-" * 60)
        
        logger.info("\n语音情绪识别功能说明:")
        logger.info("  - 使用LSTM网络捕获时序依赖")
        logger.info("  - 提取MFCC、梅尔频谱等音频特征")
        logger.info("  - 支持多种音频格式 (wav, mp3, flac等)")
        logger.info("  - 分析语速、音调、音量等声学特征")
        
        logger.info("\n特征提取内容:")
        logger.info("  1. MFCC (梅尔频率倒谱系数) - 语音识别核心特征")
        logger.info("  2. 过零率 (ZCR) - 反映信号频率特性")
        logger.info("  3. 频谱质心 - 反映声音明亮程度")
        logger.info("  4. 均方根能量 (RMS) - 反映音量大小")
        logger.info("  5. 梅尔频谱图 - 时频表示")
        
        logger.info("\n使用方法:")
        logger.info("  1. 通过API端点 POST /api/v1/emotion/voice 上传音频")
        logger.info("  2. 或使用系统方法: system.recognize_emotion(audio_path=path)")
        
        logger.info("\n" + "-" * 60)
        
    async def demo_multimodal_fusion(self):
        """演示多模态融合"""
        logger.info("\n" + "-" * 60)
        logger.info("[演示 4] 多模态融合")
        logger.info("-" * 60)
        
        logger.info("\n融合策略说明:")
        logger.info("  1. 加权平均 (weighted_average)")
        logger.info("     - 文本: 35%, 面部: 35%, 语音: 30%")
        logger.info("     - 各模态概率乘以权重后求和")
        
        logger.info("\n  2. 多数投票 (majority_vote)")
        logger.info("     - 各模态投票选择主导情绪")
        logger.info("     - 考虑各模态的置信度作为投票权重")
        
        logger.info("\n  3. 动态权重 (dynamic_weight)")
        logger.info("     - 根据各模态的置信度动态调整权重")
        logger.info("     - 置信度高的模态获得更高权重")
        
        logger.info("\n示例: 多模态融合")
        logger.info("""
        输入:
          - 文本: "我今天很高兴！" (预测: happy, 置信度: 90%)
          - 面部: 笑脸图像 (预测: happy, 置信度: 85%)
          - 语音: 欢快的声音 (预测: happy, 置信度: 80%)
        
        融合结果:
          - 主导情绪: 开心 (happy)
          - 置信度: 95% (融合后)
          - 融合方法: 加权平均
        """)
        
        test_text = "今天真是美好的一天，阳光明媚，心情格外愉快！"
        logger.info(f"\n实际测试 (仅文本模态): \"{test_text}\"")
        
        result = await self.system.recognize_emotion(
            text=test_text,
            user_id=self.demo_user_id
        )
        
        logger.info(f"  融合结果: {result.dominant_emotion_cn}")
        logger.info(f"  置信度: {result.confidence:.2%}")
        logger.info(f"  融合方法: {result.fusion_method}")
        
        logger.info("\n" + "-" * 60)
        
    async def demo_recommendation(self):
        """演示个性化推荐"""
        logger.info("\n" + "-" * 60)
        logger.info("[演示 5] 个性化推荐")
        logger.info("-" * 60)
        
        logger.info("\n推荐引擎架构:")
        logger.info("  1. 情绪驱动推荐 (40%)")
        logger.info("     - 根据当前情绪状态匹配内容")
        logger.info("     - 支持情绪匹配和情绪对比两种策略")
        
        logger.info("\n  2. 用户偏好推荐 (35%)")
        logger.info("     - 基于用户历史交互")
        logger.info("     - 分析内容类型和标签偏好")
        
        logger.info("\n  3. 协同过滤推荐 (25%)")
        logger.info("     - 用户-用户协同过滤")
        logger.info("     - 物品-物品协同过滤")
        
        test_emotions = [
            ("happy", "开心", "推荐欢快的音乐、搞笑视频"),
            ("sad", "悲伤", "推荐舒缓音乐、温暖励志内容"),
            ("angry", "愤怒", "推荐冥想引导、放松音乐"),
            ("fearful", "恐惧", "推荐平静音乐、安心阅读内容"),
            ("neutral", "中性", "推荐多样化内容")
        ]
        
        for emotion, emotion_cn, description in test_emotions:
            logger.info(f"\n测试情绪: {emotion_cn} ({emotion})")
            logger.info(f"  说明: {description}")
            
            emotion_result = {
                "dominant_emotion": emotion,
                "probabilities": {
                    emotion: 0.7,
                    "neutral": 0.2,
                    "happy": 0.05,
                    "sad": 0.05
                }
            }
            
            recommendations = await self.system.get_recommendations(
                user_id=self.demo_user_id,
                emotion_result=emotion_result,
                limit=3
            )
            
            logger.info(f"  推荐内容 ({len(recommendations)} 个):")
            for i, rec in enumerate(recommendations, 1):
                logger.info(f"\n    [{i}] {rec.content.title}")
                logger.info(f"        类型: {rec.content.content_type.value}")
                logger.info(f"        综合得分: {rec.score:.2%}")
                logger.info(f"        情绪匹配: {rec.emotion_match_score:.2%}")
                logger.info(f"        用户偏好: {rec.user_preference_score:.2%}")
                logger.info(f"        推荐理由: {', '.join(rec.reasons)}")
        
        logger.info("\n" + "-" * 60)
        
    async def demo_api_endpoints(self):
        """演示API端点"""
        logger.info("\n" + "-" * 60)
        logger.info("[演示 6] API端点说明")
        logger.info("-" * 60)
        
        logger.info("\n情绪识别端点:")
        logger.info("  POST /api/v1/emotion/text      - 文本情绪识别")
        logger.info("  POST /api/v1/emotion/face      - 面部表情识别")
        logger.info("  POST /api/v1/emotion/voice     - 语音情绪识别")
        logger.info("  POST /api/v1/emotion/multimodal- 多模态融合识别")
        
        logger.info("\n推荐端点:")
        logger.info("  POST /api/v1/recommendations   - 获取个性化推荐")
        logger.info("  POST /api/v1/interactions      - 记录用户交互")
        
        logger.info("\n用户管理端点:")
        logger.info("  GET  /api/v1/users/{id}/profile - 获取用户画像")
        
        logger.info("\n系统管理端点:")
        logger.info("  GET  /health                    - 健康检查")
        logger.info("  GET  /api/v1/status             - 系统状态")
        
        logger.info("\nAPI文档:")
        logger.info("  GET  /docs                      - Swagger UI 交互式文档")
        logger.info("  GET  /redoc                     - ReDoc 文档")
        
        logger.info("\n启动服务器命令:")
        logger.info("  python main.py start-server")
        logger.info("  或: uvicorn app.api.server:app --reload")
        
        logger.info("\n" + "-" * 60)
        
    async def demo_privacy_features(self):
        """演示隐私保护功能"""
        logger.info("\n" + "-" * 60)
        logger.info("[演示 7] 隐私保护功能")
        logger.info("-" * 60)
        
        logger.info("\n隐私保护特性:")
        logger.info("  1. 本地部署")
        logger.info("     - 所有数据处理在本地完成")
        logger.info("     - 无需上传敏感数据到云端")
        logger.info("     - 完全保护用户隐私")
        
        logger.info("\n  2. 数据加密")
        logger.info("     - 敏感数据加密存储")
        logger.info("     - 使用Fernet对称加密")
        logger.info("     - 密钥本地管理")
        
        logger.info("\n  3. 数据保留策略")
        logger.info("     - 可配置数据保留天数")
        logger.info("     - 定期清理过期数据")
        logger.info("     - 默认保留30天")
        
        logger.info("\n  4. 用户数据控制")
        logger.info("     - 支持数据导出")
        logger.info("     - 支持数据删除")
        logger.info("     - 用户完全掌控自己的数据")
        
        logger.info("\n  5. 匿名化选项")
        logger.info("     - 支持用户ID匿名化")
        logger.info("     - 敏感数据哈希处理")
        logger.info("     - 保护用户身份隐私")
        
        logger.info("\n隐私管理器使用示例:")
        logger.info("""
        from app.utils.privacy import PrivacyManager
        
        privacy = PrivacyManager(settings)
        
        # 加密数据
        encrypted = privacy.encrypt("敏感数据")
        
        # 解密数据
        decrypted = privacy.decrypt(encrypted)
        
        # 匿名化用户ID
        anonymous_id = privacy.anonymize_user_id("user123")
        
        # 检查数据保留
        should_keep = privacy.should_retain_data(created_at)
        """)
        
        logger.info("\n" + "-" * 60)
        
    async def run_full_demo(self):
        """运行完整演示"""
        try:
            await self.setup()
            
            await self.demo_text_emotion()
            await self.demo_face_emotion()
            await self.demo_voice_emotion()
            await self.demo_multimodal_fusion()
            await self.demo_recommendation()
            await self.demo_api_endpoints()
            await self.demo_privacy_features()
            
            logger.info("\n" + "=" * 60)
            logger.success("演示完成！")
            logger.info("=" * 60)
            
            logger.info("\n下一步操作建议:")
            logger.info("  1. 安装依赖: pip install -r requirements.txt")
            logger.info("  2. 启动服务器: python main.py start-server")
            logger.info("  3. 访问API文档: http://localhost:8000/docs")
            logger.info("  4. 运行测试: pytest tests/ -v")
            
        except Exception as e:
            logger.error(f"演示过程中发生错误: {e}")
            import traceback
            traceback.print_exc()


def main():
    """主函数"""
    demo = SystemDemo()
    asyncio.run(demo.run_full_demo())


if __name__ == "__main__":
    main()
