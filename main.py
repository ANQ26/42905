"""
智能多模态情绪感知与个性化推荐系统
=====================================
融合 CNN、LSTM 与迁移学习技术的多模态情绪识别系统
实现文本、面部表情、语音的情绪识别，并提供个性化推荐

隐私安全增强功能:
- 数据加密脱敏
- 用户匿名化处理
- 数据自动过期清理
- 个人数据一键导出
- 账号数据注销
- 隐私操作日志审计
- 轻量化联邦学习本地训练
- 本地离线部署
"""
import asyncio
from pathlib import Path
from typing import Optional
from loguru import logger

from app.config import Settings
from app.multimodal.fusion_engine import MultimodalFusionEngine
from app.recommendation.recommender import HybridRecommender
from app.api.server import create_app
from app.utils.privacy import PrivacyManager
from app.utils.federated_learning import FederatedLearningManager, FLConfig
from app.utils.offline_deployment import OfflineDeploymentManager, OfflineConfig


class EmotionRecommendationSystem:
    """智能多模态情绪感知与个性化推荐系统主类"""
    
    def __init__(self, settings: Optional[Settings] = None):
        """
        初始化系统
        
        Args:
            settings: 系统配置参数
        """
        self.settings = settings or Settings()
        self.fusion_engine: Optional[MultimodalFusionEngine] = None
        self.recommender: Optional[HybridRecommender] = None
        self.app = None
        
        self.privacy_manager: Optional[PrivacyManager] = None
        self.fl_manager: Optional[FederatedLearningManager] = None
        self.offline_manager: Optional[OfflineDeploymentManager] = None
        
    async def initialize(self):
        """异步初始化所有模块"""
        logger.info("正在初始化智能多模态情绪感知与个性化推荐系统...")
        logger.info("=" * 60)
        logger.info("隐私安全增强功能已启用:")
        logger.info("  ✓ 数据加密脱敏")
        logger.info("  ✓ 用户匿名化处理")
        logger.info("  ✓ 数据自动过期清理")
        logger.info("  ✓ 个人数据一键导出")
        logger.info("  ✓ 账号数据注销")
        logger.info("  ✓ 隐私操作日志审计")
        logger.info("  ✓ 轻量化联邦学习本地训练")
        logger.info("  ✓ 本地离线部署")
        logger.info("=" * 60)
        
        logger.info("正在初始化隐私管理器...")
        self.privacy_manager = PrivacyManager(self.settings)
        logger.info("隐私管理器初始化完成")
        
        logger.info("正在初始化联邦学习管理器...")
        fl_config = FLConfig(
            enable_dp=self.settings.privacy_enabled,
            enable_encryption=self.settings.enable_encryption
        )
        self.fl_manager = FederatedLearningManager(self.settings, fl_config)
        logger.info("联邦学习管理器初始化完成")
        
        logger.info("正在初始化离线部署管理器...")
        offline_config = OfflineConfig(
            data_dir=str(self.settings.data_dir)
        )
        self.offline_manager = OfflineDeploymentManager(offline_config)
        self.offline_manager.initialize()
        self.offline_manager.register_offline_feature("emotion_recognition")
        self.offline_manager.register_offline_feature("recommendation")
        self.offline_manager.register_offline_feature("local_training")
        logger.info("离线部署管理器初始化完成")
        
        logger.info("正在加载多模态情绪识别引擎...")
        self.fusion_engine = MultimodalFusionEngine(self.settings)
        await self.fusion_engine.load_models()
        logger.info("多模态情绪识别引擎加载完成")
        
        logger.info("正在初始化个性化推荐引擎...")
        self.recommender = HybridRecommender(self.settings)
        self.recommender.initialize()
        logger.info("个性化推荐引擎初始化完成")
        
        logger.info("正在创建API服务...")
        self.app = create_app(self)
        logger.info("API服务创建完成")
        
        logger.success("系统初始化完成！隐私安全增强功能已全部启用")
        
    async def recognize_emotion(
        self,
        text: Optional[str] = None,
        image_path: Optional[Path] = None,
        audio_path: Optional[Path] = None,
        user_id: Optional[str] = None
    ):
        """
        多模态情绪识别
        
        Args:
            text: 文本输入
            image_path: 面部表情图像路径
            audio_path: 语音片段路径
            user_id: 用户ID
            
        Returns:
            情绪识别结果
        """
        if self.fusion_engine is None:
            raise RuntimeError("系统尚未初始化，请先调用 initialize()")
        
        result = await self.fusion_engine.predict(
            text=text,
            image_path=image_path,
            audio_path=audio_path
        )
        
        if user_id:
            self.recommender.record_user_emotion(user_id, result)
            
        return result
    
    async def get_recommendations(
        self,
        user_id: str,
        emotion_result: dict,
        content_types: list = None,
        limit: int = 10
    ):
        """
        获取个性化推荐
        
        Args:
            user_id: 用户ID
            emotion_result: 情绪识别结果
            content_types: 内容类型列表 (可选)
            limit: 推荐数量
            
        Returns:
            推荐内容列表
        """
        if self.recommender is None:
            raise RuntimeError("系统尚未初始化，请先调用 initialize()")
        
        recommendations = self.recommender.recommend(
            user_id=user_id,
            emotion=emotion_result,
            content_types=content_types or ['music', 'video', 'reading', 'therapy'],
            limit=limit
        )
        
        return recommendations
    
    def run_server(self, host: str = None, port: int = None):
        """
        启动Web服务器
        
        Args:
            host: 监听地址
            port: 监听端口
        """
        import uvicorn
        
        if self.app is None:
            raise RuntimeError("系统尚未初始化，请先调用 initialize()")
        
        host = host or self.settings.server_host
        port = port or self.settings.server_port
        
        logger.info(f"启动Web服务器在 {host}:{port}")
        uvicorn.run(
            self.app,
            host=host,
            port=port,
            log_level="info"
        )


async def main():
    """主函数：系统演示"""
    logger.info("=" * 60)
    logger.info("智能多模态情绪感知与个性化推荐系统")
    logger.info("融合 CNN、LSTM 与迁移学习技术")
    logger.info("支持文本、面部表情、语音多模态情绪识别")
    logger.info("提供个性化内容推荐服务")
    logger.info("=" * 60)
    
    system = EmotionRecommendationSystem()
    await system.initialize()
    
    logger.info("\n系统演示模式...")
    logger.info("请使用以下方式访问系统:")
    logger.info("1. Web API: 启动服务器后访问 /docs 查看API文档")
    logger.info("2. 交互式命令: 可通过命令行进行情绪识别和推荐")
    
    return system


if __name__ == "__main__":
    import typer
    
    app = typer.Typer(
        name="emotion-rec-system",
        help="智能多模态情绪感知与个性化推荐系统"
    )
    
    @app.command()
    def start_server(
        host: str = typer.Option("0.0.0.0", help="监听地址"),
        port: int = typer.Option(8000, help="监听端口")
    ):
        """启动Web服务器"""
        async def run():
            system = EmotionRecommendationSystem()
            await system.initialize()
            system.run_server(host=host, port=port)
        
        asyncio.run(run())
    
    @app.command()
    def demo():
        """运行系统演示"""
        asyncio.run(main())
    
    app()
