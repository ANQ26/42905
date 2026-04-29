"""
隐私保护模块
===========
提供数据加密、隐私保护、数据清理等功能
"""
import hashlib
import json
import os
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Any, Optional, List
from dataclasses import dataclass
from loguru import logger

try:
    from cryptography.fernet import Fernet
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
    import base64
    CRYPTO_AVAILABLE = True
except ImportError:
    CRYPTO_AVAILABLE = False
    logger.warning("cryptography库未安装，加密功能将受限")

from app.config import Settings


@dataclass
class PrivacyPolicy:
    """隐私策略配置"""
    data_retention_days: int = 30
    encrypt_sensitive_data: bool = True
    anonymize_user_data: bool = False
    log_privacy_events: bool = True
    allow_data_export: bool = True
    allow_data_deletion: bool = True


class PrivacyManager:
    """
    隐私管理器
    
    提供以下功能:
    1. 数据加密/解密
    2. 用户数据匿名化
    3. 数据保留策略
    4. 数据清理
    5. 数据导出
    """
    
    def __init__(self, settings: Settings):
        """
        初始化隐私管理器
        
        Args:
            settings: 系统配置
        """
        self.settings = settings
        self.policy = PrivacyPolicy(
            data_retention_days=settings.data_retention_days,
            encrypt_sensitive_data=settings.enable_encryption,
            anonymize_user_data=False,
            log_privacy_events=True,
            allow_data_export=True,
            allow_data_deletion=True
        )
        
        self._cipher: Optional[Fernet] = None
        self._initialize_cipher()
        
        self._event_log: List[Dict[str, Any]] = []
        
    def _initialize_cipher(self):
        """初始化加密器"""
        if not CRYPTO_AVAILABLE:
            logger.warning("加密功能不可用，数据将以明文存储")
            return
        
        try:
            key_file = self.settings.data_dir / ".encryption_key"
            
            if key_file.exists():
                with open(key_file, "rb") as f:
                    key = f.read()
            else:
                password = os.getenv("ENCRYPTION_PASSWORD", str(uuid.uuid4()))
                salt = os.urandom(16)
                
                kdf = PBKDF2HMAC(
                    algorithm=hashes.SHA256(),
                    length=32,
                    salt=salt,
                    iterations=480000,
                )
                
                key = base64.urlsafe_b64encode(kdf.derive(password.encode()))
                
                with open(key_file, "wb") as f:
                    f.write(key)
                
                logger.info("生成了新的加密密钥")
            
            self._cipher = Fernet(key)
            logger.info("加密器初始化完成")
            
        except Exception as e:
            logger.error(f"加密器初始化失败: {e}")
            self._cipher = None
    
    def encrypt(self, data: str) -> str:
        """
        加密数据
        
        Args:
            data: 要加密的字符串
            
        Returns:
            加密后的字符串
        """
        if not self._cipher or not self.policy.encrypt_sensitive_data:
            return data
        
        try:
            encrypted = self._cipher.encrypt(data.encode())
            return base64.urlsafe_b64encode(encrypted).decode()
        except Exception as e:
            logger.error(f"加密失败: {e}")
            return data
    
    def decrypt(self, encrypted_data: str) -> str:
        """
        解密数据
        
        Args:
            encrypted_data: 加密后的字符串
            
        Returns:
            解密后的字符串
        """
        if not self._cipher or not self.policy.encrypt_sensitive_data:
            return encrypted_data
        
        try:
            encrypted = base64.urlsafe_b64decode(encrypted_data.encode())
            decrypted = self._cipher.decrypt(encrypted)
            return decrypted.decode()
        except Exception as e:
            logger.error(f"解密失败: {e}")
            return encrypted_data
    
    def anonymize_user_id(self, user_id: str) -> str:
        """
        匿名化用户ID
        
        Args:
            user_id: 原始用户ID
            
        Returns:
            匿名化后的用户ID
        """
        if not self.policy.anonymize_user_data:
            return user_id
        
        salt = str(uuid.uuid4())
        combined = f"{user_id}_{salt}"
        return hashlib.sha256(combined.encode()).hexdigest()[:16]
    
    def hash_sensitive_data(self, data: str, salt: str = None) -> str:
        """
        哈希敏感数据
        
        Args:
            data: 要哈希的数据
            salt: 盐值（可选）
            
        Returns:
            哈希值
        """
        if salt:
            data = f"{data}_{salt}"
        
        return hashlib.sha256(data.encode()).hexdigest()
    
    def should_retain_data(self, created_at: datetime) -> bool:
        """
        检查数据是否应该保留
        
        Args:
            created_at: 数据创建时间
            
        Returns:
            是否应该保留
        """
        cutoff_date = datetime.now() - timedelta(days=self.policy.data_retention_days)
        return created_at >= cutoff_date
    
    def clean_expired_data(
        self, 
        data_store: Dict[str, Any],
        get_created_at_func
    ) -> int:
        """
        清理过期数据
        
        Args:
            data_store: 数据存储字典
            get_created_at_func: 获取创建时间的函数
            
        Returns:
            清理的数据数量
        """
        expired_keys = []
        
        for key, value in data_store.items():
            try:
                created_at = get_created_at_func(value)
                if not self.should_retain_data(created_at):
                    expired_keys.append(key)
            except Exception as e:
                logger.warning(f"检查数据过期时间失败: {e}")
        
        for key in expired_keys:
            del data_store[key]
            self._log_privacy_event(
                event_type="data_cleanup",
                description=f"已清理过期数据: {key}",
                affected_items=[key]
            )
        
        return len(expired_keys)
    
    def export_user_data(
        self, 
        user_id: str,
        user_profile: Any,
        interaction_history: List[Dict]
    ) -> Dict[str, Any]:
        """
        导出用户数据
        
        Args:
            user_id: 用户ID
            user_profile: 用户画像
            interaction_history: 交互历史
            
        Returns:
            导出的数据
        """
        if not self.policy.allow_data_export:
            raise PermissionError("数据导出功能已禁用")
        
        export_data = {
            "export_timestamp": datetime.now().isoformat(),
            "user_id": user_id,
            "profile": {
                "preferences": getattr(user_profile, 'preferences', {}),
                "tags_affinity": getattr(user_profile, 'tags_affinity', {}),
                "content_type_affinity": getattr(user_profile, 'content_type_affinity', {}),
                "created_at": getattr(user_profile, 'created_at', None)
            },
            "emotion_history": getattr(user_profile, 'emotion_history', [])[-50:],
            "interaction_history": interaction_history[-100:]
        }
        
        self._log_privacy_event(
            event_type="data_export",
            description=f"用户 {user_id} 导出了数据",
            affected_items=[user_id]
        )
        
        return export_data
    
    def delete_user_data(
        self, 
        user_id: str,
        user_profiles: Dict,
        interactions_callback=None
    ) -> bool:
        """
        删除用户数据
        
        Args:
            user_id: 用户ID
            user_profiles: 用户画像字典
            interactions_callback: 清理交互数据的回调函数
            
        Returns:
            是否成功删除
        """
        if not self.policy.allow_data_deletion:
            raise PermissionError("数据删除功能已禁用")
        
        deleted = False
        
        if user_id in user_profiles:
            del user_profiles[user_id]
            deleted = True
        
        if interactions_callback:
            interactions_callback(user_id)
        
        self._log_privacy_event(
            event_type="data_deletion",
            description=f"已删除用户 {user_id} 的所有数据",
            affected_items=[user_id]
        )
        
        return deleted
    
    def _log_privacy_event(
        self,
        event_type: str,
        description: str,
        affected_items: List[str] = None
    ):
        """
        记录隐私事件
        
        Args:
            event_type: 事件类型
            description: 描述
            affected_items: 受影响的项目
        """
        if not self.policy.log_privacy_events:
            return
        
        event = {
            "timestamp": datetime.now().isoformat(),
            "event_type": event_type,
            "description": description,
            "affected_items": affected_items or []
        }
        
        self._event_log.append(event)
        
        if len(self._event_log) > 1000:
            self._event_log = self._event_log[-500:]
        
        logger.info(f"隐私事件 [{event_type}]: {description}")
    
    def get_privacy_stats(self) -> Dict[str, Any]:
        """
        获取隐私统计信息
        
        Returns:
            统计信息字典
        """
        return {
            "policy": {
                "data_retention_days": self.policy.data_retention_days,
                "encrypt_sensitive_data": self.policy.encrypt_sensitive_data,
                "anonymize_user_data": self.policy.anonymize_user_data,
                "allow_data_export": self.policy.allow_data_export,
                "allow_data_deletion": self.policy.allow_data_deletion
            },
            "encryption_available": CRYPTO_AVAILABLE and self._cipher is not None,
            "privacy_events_logged": len(self._event_log)
        }
    
    def save_encrypted_data(
        self, 
        data: Dict[str, Any], 
        file_path: Path
    ):
        """
        保存加密数据到文件
        
        Args:
            data: 要保存的数据
            file_path: 文件路径
        """
        try:
            json_str = json.dumps(data, ensure_ascii=False, default=str)
            
            if self._cipher and self.policy.encrypt_sensitive_data:
                encrypted = self._cipher.encrypt(json_str.encode())
                with open(file_path, "wb") as f:
                    f.write(encrypted)
            else:
                with open(file_path, "w", encoding="utf-8") as f:
                    f.write(json_str)
                    
        except Exception as e:
            logger.error(f"保存加密数据失败: {e}")
            raise
    
    def load_encrypted_data(self, file_path: Path) -> Dict[str, Any]:
        """
        从文件加载加密数据
        
        Args:
            file_path: 文件路径
            
        Returns:
            解密后的数据
        """
        try:
            if self._cipher and self.policy.encrypt_sensitive_data:
                with open(file_path, "rb") as f:
                    encrypted = f.read()
                decrypted = self._cipher.decrypt(encrypted)
                return json.loads(decrypted.decode())
            else:
                with open(file_path, "r", encoding="utf-8") as f:
                    return json.load(f)
                    
        except Exception as e:
            logger.error(f"加载加密数据失败: {e}")
            raise
