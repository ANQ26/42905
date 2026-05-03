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
    ContentType,
    EncryptRequest,
    EncryptResponse,
    DecryptRequest,
    DecryptResponse,
    AnonymizeRequest,
    AnonymizeResponse,
    DataCleanupRequest,
    DataCleanupResponse,
    DataExportRequest,
    DataExportResponse,
    AccountDeletionRequest,
    AccountDeletionResponse,
    PrivacyEventQuery,
    PrivacyLogResponse,
    PrivacyStatsResponse,
    FLTrainRequest,
    FLTrainResponse,
    FLStatsResponse,
    OfflineConfigRequest,
    OfflineStatusResponse,
    CacheOperationRequest,
    CacheResponse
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
    
    @app.post(
        "/api/v1/privacy/encrypt",
        response_model=EncryptResponse,
        responses={400: {"model": ErrorResponse}}
    )
    async def encrypt_data(
        request: EncryptRequest,
        system: EmotionRecommendationSystem = Depends(get_system)
    ):
        """
        加密敏感数据
        
        使用Fernet对称加密算法加密数据
        """
        try:
            if not system.privacy_manager:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="隐私管理器未初始化"
                )
            
            encrypted_data = system.privacy_manager.encrypt(request.data)
            
            return EncryptResponse(
                success=True,
                encrypted_data=encrypted_data,
                encryption_available=system.privacy_manager.is_encryption_available()
            )
            
        except Exception as e:
            logger.error(f"加密失败: {e}")
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(e)
            )
    
    @app.post(
        "/api/v1/privacy/decrypt",
        response_model=DecryptResponse,
        responses={400: {"model": ErrorResponse}}
    )
    async def decrypt_data(
        request: DecryptRequest,
        system: EmotionRecommendationSystem = Depends(get_system)
    ):
        """
        解密数据
        
        解密已加密的数据
        """
        try:
            if not system.privacy_manager:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="隐私管理器未初始化"
                )
            
            decrypted_data = system.privacy_manager.decrypt(request.encrypted_data)
            
            return DecryptResponse(
                success=True,
                decrypted_data=decrypted_data
            )
            
        except Exception as e:
            logger.error(f"解密失败: {e}")
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(e)
            )
    
    @app.post(
        "/api/v1/privacy/anonymize",
        response_model=AnonymizeResponse,
        responses={400: {"model": ErrorResponse}}
    )
    async def anonymize_user(
        request: AnonymizeRequest,
        system: EmotionRecommendationSystem = Depends(get_system)
    ):
        """
        匿名化用户ID
        
        使用固定盐值的SHA256哈希进行用户匿名化处理
        """
        try:
            if not system.privacy_manager:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="隐私管理器未初始化"
                )
            
            if request.enable_hashing:
                system.privacy_manager.policy.anonymize_user_data = True
            
            anonymized_id = system.privacy_manager.anonymize_user_id(request.user_id)
            
            return AnonymizeResponse(
                success=True,
                original_user_id=request.user_id,
                anonymized_user_id=anonymized_id,
                anonymization_enabled=system.privacy_manager.policy.anonymize_user_data
            )
            
        except Exception as e:
            logger.error(f"匿名化失败: {e}")
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(e)
            )
    
    @app.post(
        "/api/v1/privacy/cleanup",
        response_model=DataCleanupResponse,
        responses={400: {"model": ErrorResponse}}
    )
    async def cleanup_expired_data(
        request: DataCleanupRequest,
        system: EmotionRecommendationSystem = Depends(get_system)
    ):
        """
        清理过期数据
        
        根据数据保留策略清理过期的用户数据
        """
        try:
            if not system.privacy_manager:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="隐私管理器未初始化"
                )
            
            result = system.privacy_manager.clean_expired_data(
                data_store=system.recommender.user_profiles,
                dry_run=request.dry_run
            )
            
            return DataCleanupResponse(
                success=True,
                total_count=result["total_count"],
                expired_count=result["expired_count"],
                cleaned_count=result["cleaned_count"],
                dry_run=result["dry_run"],
                deleted_keys=result.get("deleted_keys", [])[:10]
            )
            
        except Exception as e:
            logger.error(f"数据清理失败: {e}")
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(e)
            )
    
    @app.post(
        "/api/v1/privacy/export",
        response_model=DataExportResponse,
        responses={400: {"model": ErrorResponse}}
    )
    async def export_user_data(
        request: DataExportRequest,
        system: EmotionRecommendationSystem = Depends(get_system)
    ):
        """
        导出用户个人数据
        
        一键导出用户的所有个人数据，包括画像、情绪历史、交互历史等
        """
        try:
            if not system.privacy_manager:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="隐私管理器未初始化"
                )
            
            profile = system.recommender.get_or_create_profile(request.user_id)
            
            export_data = system.privacy_manager.export_user_data(
                user_id=request.user_id,
                user_profile=profile,
                interaction_history=profile.interaction_history,
                max_emotion_history=request.max_emotion_history if request.include_emotion_history else 0,
                max_interaction_history=request.max_interaction_history if request.include_interaction_history else 0
            )
            
            return DataExportResponse(
                success=True,
                user_id=export_data.get("user_id", request.user_id),
                export_timestamp=datetime.fromisoformat(export_data.get("export_timestamp", datetime.now().isoformat())),
                profile=export_data.get("profile", {}),
                emotion_history=export_data.get("emotion_history", []),
                interaction_history=export_data.get("interaction_history", []),
                metadata=export_data.get("metadata", {}),
                message="用户数据导出成功"
            )
            
        except Exception as e:
            logger.error(f"数据导出失败: {e}")
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(e)
            )
    
    @app.post(
        "/api/v1/privacy/delete-account",
        response_model=AccountDeletionResponse,
        responses={400: {"model": ErrorResponse}}
    )
    async def delete_account(
        request: AccountDeletionRequest,
        system: EmotionRecommendationSystem = Depends(get_system)
    ):
        """
        注销账号并删除所有数据
        
        永久删除用户的所有数据，包括画像、历史记录等
        """
        try:
            if not request.confirm_deletion:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="请确认删除操作"
                )
            
            if not system.privacy_manager:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="隐私管理器未初始化"
                )
            
            def delete_interactions(user_id: str):
                if system.recommender and system.recommender.collaborative:
                    if user_id in system.recommender.collaborative.user_item_matrix:
                        del system.recommender.collaborative.user_item_matrix[user_id]
            
            result = system.privacy_manager.delete_user_data(
                user_id=request.user_id,
                user_profiles=system.recommender.user_profiles,
                interactions_callback=delete_interactions
            )
            
            return AccountDeletionResponse(
                success=result["success"],
                user_id=request.user_id,
                deleted_from=result["deleted_from"],
                errors=result["errors"],
                message=result["message"]
            )
            
        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"账号注销失败: {e}")
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(e)
            )
    
    @app.post(
        "/api/v1/privacy/logs/query",
        response_model=PrivacyLogResponse,
        responses={400: {"model": ErrorResponse}}
    )
    async def query_privacy_logs(
        request: PrivacyEventQuery,
        system: EmotionRecommendationSystem = Depends(get_system)
    ):
        """
        查询隐私操作日志
        
        审计所有隐私相关操作的日志记录
        """
        try:
            if not system.privacy_manager:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="隐私管理器未初始化"
                )
            
            events = system.privacy_manager._event_log
            
            if request.event_type:
                events = [e for e in events if e.get("event_type") == request.event_type]
            
            if request.start_time:
                events = [e for e in events if datetime.fromisoformat(e["timestamp"]) >= request.start_time]
            
            if request.end_time:
                events = [e for e in events if datetime.fromisoformat(e["timestamp"]) <= request.end_time]
            
            total_events = len(events)
            paginated_events = events[request.offset:request.offset + request.limit]
            
            event_responses = []
            for event in paginated_events:
                event_responses.append({
                    "id": event.get("id", ""),
                    "timestamp": datetime.fromisoformat(event.get("timestamp", datetime.now().isoformat())),
                    "event_type": event.get("event_type", ""),
                    "description": event.get("description", ""),
                    "affected_items": event.get("affected_items", [])
                })
            
            return PrivacyLogResponse(
                success=True,
                total_events=total_events,
                events=event_responses,
                query_params={
                    "event_type": request.event_type,
                    "start_time": request.start_time.isoformat() if request.start_time else None,
                    "end_time": request.end_time.isoformat() if request.end_time else None,
                    "limit": request.limit,
                    "offset": request.offset
                }
            )
            
        except Exception as e:
            logger.error(f"查询隐私日志失败: {e}")
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(e)
            )
    
    @app.get(
        "/api/v1/privacy/stats",
        response_model=PrivacyStatsResponse,
        responses={400: {"model": ErrorResponse}}
    )
    async def get_privacy_stats(
        system: EmotionRecommendationSystem = Depends(get_system)
    ):
        """
        获取隐私统计信息
        
        返回隐私策略、加密状态、事件统计等信息
        """
        try:
            if not system.privacy_manager:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="隐私管理器未初始化"
                )
            
            stats = system.privacy_manager.get_privacy_stats()
            
            return PrivacyStatsResponse(
                success=True,
                policy=stats["policy"],
                crypto=stats["crypto"],
                events=stats["events"]
            )
            
        except Exception as e:
            logger.error(f"获取隐私统计失败: {e}")
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(e)
            )
    
    @app.post(
        "/api/v1/federated/train",
        response_model=FLTrainResponse,
        responses={400: {"model": ErrorResponse}}
    )
    async def train_local_model(
        request: FLTrainRequest,
        system: EmotionRecommendationSystem = Depends(get_system)
    ):
        """
        本地联邦学习训练
        
        在本地进行模型训练，支持差分隐私保护
        """
        try:
            if not system.fl_manager:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="联邦学习管理器未初始化"
                )
            
            from app.utils.federated_learning import ModelType
            
            model_type = ModelType(request.model_type.value)
            
            if request.use_synthetic_data:
                X_train, y_train = system.fl_manager.generate_synthetic_data(
                    num_samples=request.num_samples,
                    model_type=model_type
                )
            else:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="目前仅支持合成数据训练"
                )
            
            system.fl_manager.config.enable_dp = request.enable_dp
            system.fl_manager.config.local_epochs = request.local_epochs
            system.fl_manager.config.batch_size = request.batch_size
            system.fl_manager.config.learning_rate = request.learning_rate
            
            update = system.fl_manager.train_local_model(
                model_type=model_type,
                X_train=X_train,
                y_train=y_train
            )
            
            return FLTrainResponse(
                success=True,
                client_id=update.client_id,
                model_type=update.model_type.value,
                round_num=update.round_num,
                num_samples=update.num_samples,
                metrics=update.metrics,
                dp_applied=update.dp_applied
            )
            
        except Exception as e:
            logger.error(f"本地训练失败: {e}")
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(e)
            )
    
    @app.get(
        "/api/v1/federated/stats",
        response_model=FLStatsResponse,
        responses={400: {"model": ErrorResponse}}
    )
    async def get_fl_stats(
        system: EmotionRecommendationSystem = Depends(get_system)
    ):
        """
        获取联邦学习统计信息
        
        返回联邦学习配置、模型状态等信息
        """
        try:
            if not system.fl_manager:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="联邦学习管理器未初始化"
                )
            
            stats = system.fl_manager.get_fl_stats()
            
            return FLStatsResponse(
                success=True,
                client_id=stats["client_id"],
                current_round=stats["current_round"],
                config=stats["config"],
                local_models=stats["local_models"],
                global_models=stats["global_models"],
                pending_updates=stats["pending_updates"],
                model_save_dir=stats["model_save_dir"]
            )
            
        except Exception as e:
            logger.error(f"获取联邦学习统计失败: {e}")
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(e)
            )
    
    @app.get(
        "/api/v1/offline/status",
        response_model=OfflineStatusResponse,
        responses={400: {"model": ErrorResponse}}
    )
    async def get_offline_status(
        system: EmotionRecommendationSystem = Depends(get_system)
    ):
        """
        获取离线部署状态
        
        返回网络状态、离线模式、缓存状态等信息
        """
        try:
            if not system.offline_manager:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="离线部署管理器未初始化"
                )
            
            stats = system.offline_manager.get_stats()
            
            return OfflineStatusResponse(
                success=True,
                mode=stats["mode"],
                network_status=stats["network_status"],
                is_online=stats["is_online"],
                is_offline=stats["is_offline"],
                offline_features=stats["offline_features"],
                pending_sync_operations=stats["pending_sync_operations"],
                cache=stats["cache"],
                config=stats["config"]
            )
            
        except Exception as e:
            logger.error(f"获取离线状态失败: {e}")
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(e)
            )
    
    @app.post(
        "/api/v1/offline/config",
        response_model=OfflineStatusResponse,
        responses={400: {"model": ErrorResponse}}
    )
    async def update_offline_config(
        request: OfflineConfigRequest,
        system: EmotionRecommendationSystem = Depends(get_system)
    ):
        """
        更新离线配置
        
        设置离线模式、缓存策略等
        """
        try:
            if not system.offline_manager:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="离线部署管理器未初始化"
                )
            
            from app.utils.offline_deployment import OfflineMode
            
            mode = OfflineMode(request.mode.value)
            system.offline_manager.set_mode(mode)
            
            system.offline_manager.config.enable_local_cache = request.enable_local_cache
            system.offline_manager.config.cache_max_size_mb = request.cache_max_size_mb
            system.offline_manager.config.sync_on_reconnect = request.sync_on_reconnect
            
            stats = system.offline_manager.get_stats()
            
            return OfflineStatusResponse(
                success=True,
                mode=stats["mode"],
                network_status=stats["network_status"],
                is_online=stats["is_online"],
                is_offline=stats["is_offline"],
                offline_features=stats["offline_features"],
                pending_sync_operations=stats["pending_sync_operations"],
                cache=stats["cache"],
                config=stats["config"]
            )
            
        except Exception as e:
            logger.error(f"更新离线配置失败: {e}")
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(e)
            )
    
    @app.post(
        "/api/v1/offline/cache/set",
        response_model=CacheResponse,
        responses={400: {"model": ErrorResponse}}
    )
    async def set_cache(
        request: CacheOperationRequest,
        system: EmotionRecommendationSystem = Depends(get_system)
    ):
        """
        设置缓存
        
        存储数据到本地缓存
        """
        try:
            if not system.offline_manager:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="离线部署管理器未初始化"
                )
            
            if request.data is None:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="缓存数据不能为空"
                )
            
            success = system.offline_manager.cache.set(
                key=request.key,
                data=request.data,
                ttl_seconds=request.ttl_seconds
            )
            
            return CacheResponse(
                success=success,
                key=request.key,
                data=request.data,
                exists=True
            )
            
        except Exception as e:
            logger.error(f"设置缓存失败: {e}")
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(e)
            )
    
    @app.post(
        "/api/v1/offline/cache/get",
        response_model=CacheResponse,
        responses={400: {"model": ErrorResponse}}
    )
    async def get_cache(
        request: CacheOperationRequest,
        system: EmotionRecommendationSystem = Depends(get_system)
    ):
        """
        获取缓存
        
        从本地缓存获取数据
        """
        try:
            if not system.offline_manager:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="离线部署管理器未初始化"
                )
            
            data = system.offline_manager.cache.get(request.key)
            exists = data is not None
            
            return CacheResponse(
                success=True,
                key=request.key,
                data=data,
                exists=exists
            )
            
        except Exception as e:
            logger.error(f"获取缓存失败: {e}")
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(e)
            )
    
    @app.post(
        "/api/v1/offline/cache/delete",
        response_model=CacheResponse,
        responses={400: {"model": ErrorResponse}}
    )
    async def delete_cache(
        request: CacheOperationRequest,
        system: EmotionRecommendationSystem = Depends(get_system)
    ):
        """
        删除缓存
        
        从本地缓存删除指定数据
        """
        try:
            if not system.offline_manager:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="离线部署管理器未初始化"
                )
            
            success = system.offline_manager.cache.delete(request.key)
            
            return CacheResponse(
                success=success,
                key=request.key,
                data=None,
                exists=False
            )
            
        except Exception as e:
            logger.error(f"删除缓存失败: {e}")
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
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
