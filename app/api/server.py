"""
FastAPI服务器
=============
定义API路由和服务端点
"""
import uuid
import base64
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Optional, List, Dict, Any
from contextlib import asynccontextmanager

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Depends, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from loguru import logger

from app.config import Settings, get_settings
from main import EmotionRecommendationSystem
from app.api.schemas import (
    TextEmotionRequest,
    MultimodalEmotionRequest,
    RecommendationRequest,
    InteractionRequest,
    EmotionResponse,
    RecommendationResponse,
    InteractionResponse,
    UserProfileResponse,
    SystemStatusResponse,
    ErrorResponse,
    ModalityResultResponse,
    ContentType
)


_system_instance: Optional[EmotionRecommendationSystem] = None
_start_time: Optional[datetime] = None


def get_system() -> EmotionRecommendationSystem:
    """获取系统实例"""
    if _system_instance is None:
        raise RuntimeError("系统未初始化")
    return _system_instance


def get_settings_instance() -> Settings:
    """获取配置实例"""
    return get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理"""
    global _system_instance, _start_time
    
    logger.info("正在启动应用...")
    
    settings = get_settings()
    _system_instance = EmotionRecommendationSystem(settings)
    
    await _system_instance.initialize()
    
    _start_time = datetime.now()
    
    logger.success("应用启动完成")
    
    yield
    
    logger.info("正在关闭应用...")
    
    if _system_instance and _system_instance.recommender:
        _system_instance.recommender.save_profiles()
    
    logger.info("应用已关闭")


def create_app(system: EmotionRecommendationSystem = None) -> FastAPI:
    """
    创建FastAPI应用
    
    Args:
        system: 系统实例（可选，如果不提供则在lifespan中创建）
        
    Returns:
        FastAPI应用实例
    """
    global _system_instance
    
    if system:
        _system_instance = system
    
    app = FastAPI(
        title="智能多模态情绪感知与个性化推荐系统",
        description="融合CNN、LSTM与迁移学习技术的多模态情绪识别系统，支持文本、面部表情、语音的情绪识别，并提供个性化推荐",
        version="1.0.0",
        lifespan=lifespan if not system else None,
        docs_url="/docs",
        redoc_url="/redoc"
    )
    
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    
    @app.get("/", response_class=HTMLResponse)
    async def root():
        """根路径 - 返回系统信息页面"""
        settings = get_settings_instance()
        return f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>{settings.app_name}</title>
            <style>
                body {{ font-family: Arial, sans-serif; max-width: 800px; margin: 40px auto; padding: 20px; }}
                h1 {{ color: #2c3e50; }}
                .info {{ background: #ecf0f1; padding: 20px; border-radius: 10px; }}
                .api-links {{ margin-top: 20px; }}
                .api-links a {{ display: block; margin: 10px 0; color: #3498db; }}
            </style>
        </head>
        <body>
            <h1>{settings.app_name}</h1>
            <div class="info">
                <p><strong>版本:</strong> {settings.app_version}</p>
                <p><strong>描述:</strong> 智能多模态情绪感知与个性化推荐系统，融合CNN、LSTM与迁移学习技术</p>
                <p><strong>支持模态:</strong> 文本、面部表情、语音</p>
                <p><strong>推荐内容:</strong> 音乐、短视频、阅读、心理舒缓方案</p>
            </div>
            <div class="api-links">
                <h3>API文档</h3>
                <a href="/docs">交互式API文档 (Swagger UI)</a>
                <a href="/redoc">API文档 (ReDoc)</a>
                <h3>健康检查</h3>
                <a href="/health">系统状态</a>
                <a href="/api/v1/status">详细状态</a>
            </div>
        </body>
        </html>
        """
    
    @app.get("/health")
    async def health_check():
        """健康检查端点"""
        return {
            "status": "healthy",
            "timestamp": datetime.now().isoformat()
        }
    
    @app.get("/api/v1/status", response_model=SystemStatusResponse)
    async def get_system_status(
        system: EmotionRecommendationSystem = Depends(get_system),
        settings: Settings = Depends(get_settings_instance)
    ):
        """获取系统状态"""
        models_loaded = {
            "text": system.fusion_engine.text_recognizer._is_loaded if system.fusion_engine else False,
            "face": system.fusion_engine.face_recognizer._is_loaded if system.fusion_engine else False,
            "voice": system.fusion_engine.voice_recognizer._is_loaded if system.fusion_engine else False
        }
        
        content_stats = (
            system.recommender.content_store.get_statistics() 
            if system.recommender and system.recommender.content_store 
            else {}
        )
        
        uptime = 0.0
        if _start_time:
            uptime = (datetime.now() - _start_time).total_seconds()
        
        return SystemStatusResponse(
            app_name=settings.app_name,
            version=settings.app_version,
            status="running",
            models_loaded=models_loaded,
            content_stats=content_stats,
            uptime_seconds=uptime,
            timestamp=datetime.now()
        )
    
    @app.post(
        "/api/v1/emotion/text",
        response_model=EmotionResponse,
        responses={400: {"model": ErrorResponse}}
    )
    async def analyze_text_emotion(
        request: TextEmotionRequest,
        system: EmotionRecommendationSystem = Depends(get_system)
    ):
        """
        分析文本情绪
        
        输入文本内容，返回情绪识别结果
        """
        try:
            result = await system.fusion_engine.predict(
                text=request.text
            )
            
            if request.user_id:
                system.recommender.record_user_emotion(request.user_id, result.to_dict())
            
            modality_results = {}
            for name, res in result.modalities.items():
                modality_results[name] = ModalityResultResponse(
                    modality=res.modality,
                    available=res.available,
                    emotion=res.emotion,
                    emotion_cn=res.emotion_cn,
                    confidence=res.confidence,
                    probabilities=res.probabilities,
                    metadata=res.metadata
                )
            
            return EmotionResponse(
                success=True,
                timestamp=result.timestamp,
                dominant_emotion=result.dominant_emotion,
                dominant_emotion_cn=result.dominant_emotion_cn,
                confidence=result.confidence,
                probabilities=result.probabilities,
                modalities=modality_results,
                fusion_method=result.fusion_method,
                fusion_weights=result.fusion_weights,
                available_modalities=result.available_modalities,
                message="文本情绪分析完成"
            )
            
        except Exception as e:
            logger.error(f"文本情绪分析失败: {e}")
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(e)
            )
    
    @app.post(
        "/api/v1/emotion/face",
        response_model=EmotionResponse,
        responses={400: {"model": ErrorResponse}}
    )
    async def analyze_face_emotion(
        image: UploadFile = File(..., description="面部图像文件"),
        user_id: Optional[str] = Form(None, description="用户ID"),
        system: EmotionRecommendationSystem = Depends(get_system),
        settings: Settings = Depends(get_settings_instance)
    ):
        """
        分析面部表情情绪
        
        上传面部图像，返回表情识别结果
        """
        try:
            suffix = Path(image.filename).suffix or ".jpg"
            temp_file = tempfile.NamedTemporaryFile(
                suffix=suffix, 
                delete=False,
                dir=settings.upload_dir
            )
            
            content = await image.read()
            temp_file.write(content)
            temp_file.close()
            
            temp_path = Path(temp_file.name)
            
            try:
                result = await system.fusion_engine.predict(
                    image_path=temp_path
                )
                
                if user_id:
                    system.recommender.record_user_emotion(user_id, result.to_dict())
                
                modality_results = {}
                for name, res in result.modalities.items():
                    modality_results[name] = ModalityResultResponse(
                        modality=res.modality,
                        available=res.available,
                        emotion=res.emotion,
                        emotion_cn=res.emotion_cn,
                        confidence=res.confidence,
                        probabilities=res.probabilities,
                        metadata=res.metadata
                    )
                
                return EmotionResponse(
                    success=True,
                    timestamp=result.timestamp,
                    dominant_emotion=result.dominant_emotion,
                    dominant_emotion_cn=result.dominant_emotion_cn,
                    confidence=result.confidence,
                    probabilities=result.probabilities,
                    modalities=modality_results,
                    fusion_method=result.fusion_method,
                    fusion_weights=result.fusion_weights,
                    available_modalities=result.available_modalities,
                    message="面部表情分析完成"
                )
                
            finally:
                if temp_path.exists():
                    temp_path.unlink()
                    
        except Exception as e:
            logger.error(f"面部表情分析失败: {e}")
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(e)
            )
    
    @app.post(
        "/api/v1/emotion/voice",
        response_model=EmotionResponse,
        responses={400: {"model": ErrorResponse}}
    )
    async def analyze_voice_emotion(
        audio: UploadFile = File(..., description="语音音频文件"),
        user_id: Optional[str] = Form(None, description="用户ID"),
        system: EmotionRecommendationSystem = Depends(get_system),
        settings: Settings = Depends(get_settings_instance)
    ):
        """
        分析语音情绪
        
        上传语音音频，返回情绪识别结果
        """
        try:
            suffix = Path(audio.filename).suffix or ".wav"
            temp_file = tempfile.NamedTemporaryFile(
                suffix=suffix, 
                delete=False,
                dir=settings.upload_dir
            )
            
            content = await audio.read()
            temp_file.write(content)
            temp_file.close()
            
            temp_path = Path(temp_file.name)
            
            try:
                result = await system.fusion_engine.predict(
                    audio_path=temp_path
                )
                
                if user_id:
                    system.recommender.record_user_emotion(user_id, result.to_dict())
                
                modality_results = {}
                for name, res in result.modalities.items():
                    modality_results[name] = ModalityResultResponse(
                        modality=res.modality,
                        available=res.available,
                        emotion=res.emotion,
                        emotion_cn=res.emotion_cn,
                        confidence=res.confidence,
                        probabilities=res.probabilities,
                        metadata=res.metadata
                    )
                
                return EmotionResponse(
                    success=True,
                    timestamp=result.timestamp,
                    dominant_emotion=result.dominant_emotion,
                    dominant_emotion_cn=result.dominant_emotion_cn,
                    confidence=result.confidence,
                    probabilities=result.probabilities,
                    modalities=modality_results,
                    fusion_method=result.fusion_method,
                    fusion_weights=result.fusion_weights,
                    available_modalities=result.available_modalities,
                    message="语音情绪分析完成"
                )
                
            finally:
                if temp_path.exists():
                    temp_path.unlink()
                    
        except Exception as e:
            logger.error(f"语音情绪分析失败: {e}")
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(e)
            )
    
    @app.post(
        "/api/v1/emotion/multimodal",
        response_model=EmotionResponse,
        responses={400: {"model": ErrorResponse}}
    )
    async def analyze_multimodal_emotion(
        text: Optional[str] = Form(None, description="文本内容"),
        image: Optional[UploadFile] = File(None, description="面部图像"),
        audio: Optional[UploadFile] = File(None, description="语音音频"),
        user_id: Optional[str] = Form(None, description="用户ID"),
        system: EmotionRecommendationSystem = Depends(get_system),
        settings: Settings = Depends(get_settings_instance)
    ):
        """
        多模态情绪分析
        
        同时提供文本、图像、音频中的一种或多种，返回融合后的情绪识别结果
        """
        temp_files = []
        
        try:
            image_path = None
            if image:
                suffix = Path(image.filename).suffix or ".jpg"
                temp_file = tempfile.NamedTemporaryFile(
                    suffix=suffix, 
                    delete=False,
                    dir=settings.upload_dir
                )
                content = await image.read()
                temp_file.write(content)
                temp_file.close()
                image_path = Path(temp_file.name)
                temp_files.append(image_path)
            
            audio_path = None
            if audio:
                suffix = Path(audio.filename).suffix or ".wav"
                temp_file = tempfile.NamedTemporaryFile(
                    suffix=suffix, 
                    delete=False,
                    dir=settings.upload_dir
                )
                content = await audio.read()
                temp_file.write(content)
                temp_file.close()
                audio_path = Path(temp_file.name)
                temp_files.append(audio_path)
            
            if not text and not image_path and not audio_path:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="至少需要提供一种模态数据（文本、图像或音频）"
                )
            
            result = await system.fusion_engine.predict(
                text=text,
                image_path=image_path,
                audio_path=audio_path
            )
            
            if user_id:
                system.recommender.record_user_emotion(user_id, result.to_dict())
            
            modality_results = {}
            for name, res in result.modalities.items():
                modality_results[name] = ModalityResultResponse(
                    modality=res.modality,
                    available=res.available,
                    emotion=res.emotion,
                    emotion_cn=res.emotion_cn,
                    confidence=res.confidence,
                    probabilities=res.probabilities,
                    metadata=res.metadata
                )
            
            return EmotionResponse(
                success=True,
                timestamp=result.timestamp,
                dominant_emotion=result.dominant_emotion,
                dominant_emotion_cn=result.dominant_emotion_cn,
                confidence=result.confidence,
                probabilities=result.probabilities,
                modalities=modality_results,
                fusion_method=result.fusion_method,
                fusion_weights=result.fusion_weights,
                available_modalities=result.available_modalities,
                message="多模态情绪分析完成"
            )
            
        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"多模态情绪分析失败: {e}")
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(e)
            )
        finally:
            for temp_path in temp_files:
                if temp_path and temp_path.exists():
                    try:
                        temp_path.unlink()
                    except:
                        pass
    
    @app.post(
        "/api/v1/recommendations",
        response_model=RecommendationResponse,
        responses={400: {"model": ErrorResponse}}
    )
    async def get_recommendations(
        request: RecommendationRequest,
        system: EmotionRecommendationSystem = Depends(get_system)
    ):
        """
        获取个性化推荐
        
        根据用户ID和情绪状态，返回个性化的内容推荐
        """
        try:
            emotion_result = request.emotion_result
            if not emotion_result and request.emotion:
                emotion_result = {
                    "dominant_emotion": request.emotion,
                    "probabilities": {request.emotion: 1.0}
                }
            
            if not emotion_result:
                emotion_result = {
                    "dominant_emotion": "neutral",
                    "probabilities": {"neutral": 1.0}
                }
            
            content_types = None
            if request.content_types:
                content_types = [ct.value for ct in request.content_types]
            
            recommendations = system.recommender.recommend(
                user_id=request.user_id,
                emotion=emotion_result,
                content_types=content_types,
                limit=request.limit
            )
            
            recommendations_data = [
                rec.to_dict() for rec in recommendations
            ]
            
            used_emotion = emotion_result.get("dominant_emotion", "neutral")
            
            return RecommendationResponse(
                success=True,
                user_id=request.user_id,
                used_emotion=used_emotion,
                recommendations=recommendations_data,
                count=len(recommendations_data),
                message=f"基于{system.settings.emotion_cn.get(used_emotion, '中性')}情绪的推荐"
            )
            
        except Exception as e:
            logger.error(f"获取推荐失败: {e}")
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(e)
            )
    
    @app.post(
        "/api/v1/interactions",
        response_model=InteractionResponse,
        responses={400: {"model": ErrorResponse}}
    )
    async def record_interaction(
        request: InteractionRequest,
        system: EmotionRecommendationSystem = Depends(get_system)
    ):
        """
        记录用户交互
        
        记录用户对内容的浏览、喜欢、收藏等交互行为
        """
        try:
            system.recommender.record_user_interaction(
                user_id=request.user_id,
                content_id=request.content_id,
                interaction_type=request.interaction_type,
                rating=request.rating
            )
            
            return InteractionResponse(
                success=True,
                message=f"已记录用户 {request.user_id} 对内容 {request.content_id} 的 {request.interaction_type} 交互"
            )
            
        except Exception as e:
            logger.error(f"记录交互失败: {e}")
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(e)
            )
    
    @app.get(
        "/api/v1/users/{user_id}/profile",
        response_model=UserProfileResponse,
        responses={404: {"model": ErrorResponse}}
    )
    async def get_user_profile(
        user_id: str,
        system: EmotionRecommendationSystem = Depends(get_system)
    ):
        """
        获取用户画像
        
        返回用户的偏好、历史情绪记录等信息
        """
        try:
            profile = system.recommender.get_or_create_profile(user_id)
            
            return UserProfileResponse(
                user_id=profile.user_id,
                content_type_affinity=profile.content_type_affinity,
                tags_affinity=profile.tags_affinity,
                recent_emotions=profile.get_recent_emotions(10),
                interaction_count=len(profile.interaction_history),
                created_at=profile.created_at
            )
            
        except Exception as e:
            logger.error(f"获取用户画像失败: {e}")
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=str(e)
            )
    
    @app.exception_handler(Exception)
    async def global_exception_handler(request, exc):
        """全局异常处理器"""
        logger.error(f"未处理的异常: {exc}")
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "success": False,
                "error": "internal_server_error",
                "message": str(exc),
                "timestamp": datetime.now().isoformat()
            }
        )
    
    return app
