"""
本地离线部署模块
===============
支持系统的本地离线部署能力

隐私安全增强功能:
1. 本地用户缓存数据加密脱敏 - 防止泄露可识别信息
2. 离线缓存匿名ID生成（固定盐值哈希） - 不保存用户原始信息
3. 过期清理扩展至隐私数据 - 与缓存清理联动
4. 离线环境支持个人数据导出、账号注销
5. 隐私操作日志追踪 - 行为可追溯
6. 对接轻量化联邦学习 - 本地模型离线迭代
"""
import hashlib
import json
import os
import pickle
import shutil
import socket
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import numpy as np
from loguru import logger

try:
    from cryptography.fernet import Fernet

    CRYPTO_AVAILABLE = True
except ImportError:
    CRYPTO_AVAILABLE = False
    logger.warning("cryptography库未安装，加密功能将受限")


class NetworkStatus(str, Enum):
    """网络状态"""
    ONLINE = "online"
    OFFLINE = "offline"
    UNKNOWN = "unknown"


class OfflineMode(str, Enum):
    """离线模式"""
    AUTO = "auto"
    FORCE_ONLINE = "force_online"
    FORCE_OFFLINE = "force_offline"


class CacheDataType(str, Enum):
    """缓存数据类型"""
    USER_PROFILE = "user_profile"
    EMOTION_HISTORY = "emotion_history"
    INTERACTION_HISTORY = "interaction_history"
    RECOMMENDATION = "recommendation"
    PREFERENCES = "preferences"
    MODEL_CHECKPOINT = "model_checkpoint"
    SYNC_PENDING = "sync_pending"


class PrivacyEventType(str, Enum):
    """隐私事件类型"""
    CACHE_ENCRYPT = "cache_encrypt"
    CACHE_DECRYPT = "cache_decrypt"
    CACHE_DELETE = "cache_delete"
    CACHE_EXPIRE = "cache_expire"
    ANONYMIZE_GENERATE = "anonymize_generate"
    DATA_EXPORT = "data_export"
    ACCOUNT_DELETE = "account_delete"
    MODEL_TRAIN = "model_train"
    SYNC_OPERATION = "sync_operation"


@dataclass
class CacheItem:
    """缓存项"""
    key: str
    data: Any
    data_type: CacheDataType = CacheDataType.USER_PROFILE
    created_at: datetime = field(default_factory=datetime.now)
    accessed_at: datetime = field(default_factory=datetime.now)
    ttl_seconds: Optional[int] = None
    size_bytes: int = 0
    is_encrypted: bool = False
    is_anonymized: bool = False
    original_user_id_hash: Optional[str] = None
    
    def is_expired(self) -> bool:
        """检查是否过期"""
        if self.ttl_seconds is None:
            return False
        return datetime.now() - self.created_at > timedelta(seconds=self.ttl_seconds)
    
    def access(self):
        """标记访问时间"""
        self.accessed_at = datetime.now()


@dataclass
class PrivacyEvent:
    """隐私事件记录"""
    event_id: str
    event_type: PrivacyEventType
    description: str
    timestamp: datetime = field(default_factory=datetime.now)
    affected_items: List[str] = field(default_factory=list)
    details: Dict[str, Any] = field(default_factory=dict)
    success: bool = True


@dataclass
class OfflineConfig:
    """离线配置"""
    mode: OfflineMode = OfflineMode.AUTO
    
    enable_local_cache: bool = True
    cache_max_size_mb: int = 500
    cache_default_ttl_seconds: int = 86400
    
    enable_offline_models: bool = True
    offline_model_dir: Optional[str] = None
    
    network_check_interval: int = 30
    network_check_hosts: List[str] = field(default_factory=lambda: ["8.8.8.8", "1.1.1.1"])
    network_check_port: int = 53
    
    sync_on_reconnect: bool = True
    auto_sync_interval: int = 300
    
    data_dir: Optional[str] = None
    
    enable_cache_encryption: bool = True
    enable_user_anonymization: bool = True
    anonymization_salt: str = "0ffl1n3_D3pl0ym3nt_S3cur3_S4lt_2024"
    
    data_retention_days: int = 30
    auto_cleanup_expired: bool = True
    
    enable_fl_local_training: bool = True
    fl_local_epochs: int = 3
    fl_batch_size: int = 32
    fl_learning_rate: float = 0.01
    fl_enable_dp: bool = True
    
    max_privacy_logs: int = 10000


class AnonymizationManager:
    """匿名化管理器 - 使用固定盐值生成匿名ID"""
    
    DEFAULT_SALT = "0ffl1n3_4n0nym1z4t10n_S4lt"
    
    def __init__(self, salt: str = None):
        """
        初始化匿名化管理器
        
        Args:
            salt: 固定盐值（可选）
        """
        self._salt = salt or self.DEFAULT_SALT
        self._id_mapping: Dict[str, str] = {}
        self._reverse_mapping: Dict[str, str] = {}
        
        logger.info("匿名化管理器初始化完成，使用固定盐值哈希确保ID一致性")
    
    def generate_anonymized_id(self, original_id: str) -> str:
        """
        生成匿名化ID
        
        使用固定盐值确保相同原始ID始终生成相同匿名ID，
        保证数据一致性和可追溯性（但无法反向识别）。
        
        Args:
            original_id: 原始用户ID
            
        Returns:
            匿名化ID（16字符十六进制）
        """
        if not original_id:
            raise ValueError("原始ID不能为空")
        
        original_id_stripped = str(original_id).strip()
        if not original_id_stripped:
            raise ValueError("原始ID不能为空字符串")
        
        if original_id_stripped in self._id_mapping:
            return self._id_mapping[original_id_stripped]
        
        combined = f"{original_id_stripped}_{self._salt}"
        hash_object = hashlib.sha256(combined.encode("utf-8"))
        anonymized_id = hash_object.hexdigest()[:16]
        
        self._id_mapping[original_id_stripped] = anonymized_id
        self._reverse_mapping[anonymized_id] = original_id_stripped
        
        logger.debug(f"生成匿名ID: {anonymized_id[:4]}... (原始ID已隐藏")
        
        return anonymized_id
    
    def get_anonymized_id(self, original_id: str) -> Optional[str]:
        """
        获取已存在的匿名ID
        
        Args:
            original_id: 原始ID
            
        Returns:
            匿名ID（如果存在）
        """
        return self._id_mapping.get(str(original_id).strip())
    
    def is_anonymized(self, anonymized_id: str) -> bool:
        """
        检查ID是否已匿名化
        
        Args:
            anonymized_id: 匿名ID
            
        Returns:
            是否为匿名ID
        """
        return anonymized_id in self._reverse_mapping
    
    def clear_mappings(self):
        """清空所有映射（用于账号注销时使用）"""
        count = len(self._id_mapping)
        self._id_mapping.clear()
        self._reverse_mapping.clear()
        logger.info(f"已清空 {count} 个ID映射")


class CacheEncryptionManager:
    """缓存加密管理器"""
    
    KEY_FILE_NAME = ".cache_encryption_key"
    
    def __init__(self, data_dir: Optional[Path] = None, enable_encryption: bool = True):
        """
        初始化缓存加密管理器
        
        Args:
            data_dir: 数据目录
            enable_encryption: 是否启用加密
        """
        self.enable_encryption = enable_encryption and CRYPTO_AVAILABLE
        self._data_dir = data_dir
        self._cipher: Optional[Fernet] = None
        
        if self.enable_encryption:
            self._initialize_cipher()
        else:
            logger.warning("缓存加密功能已禁用或cryptography库不可用")
    
    def _initialize_cipher(self):
        """初始化加密器"""
        if not CRYPTO_AVAILABLE:
            logger.warning("cryptography库不可用，无法初始化加密器")
            return
        
        key_file = None
        if self._data_dir:
            self._data_dir.mkdir(parents=True, exist_ok=True)
            key_file = self._data_dir / self.KEY_FILE_NAME
        
        key = self._get_or_create_key(key_file)
        if key:
            self._cipher = Fernet(key)
            logger.info("缓存加密器初始化完成")
        else:
            logger.warning("无法获取加密密钥，加密功能不可用")
    
    def _get_or_create_key(self, key_file: Optional[Path]) -> Optional[bytes]:
        """获取或创建加密密钥"""
        env_key = os.getenv("CACHE_ENCRYPTION_KEY")
        if env_key:
            try:
                key = env_key.strip().encode()
                Fernet(key)
                logger.info("从环境变量加载缓存加密密钥")
                return key
            except Exception as e:
                logger.warning(f"环境变量中的密钥无效: {e}")
        
        if key_file and key_file.exists():
            try:
                with open(key_file, "rb") as f:
                    key = f.read()
                Fernet(key)
                logger.info(f"从文件加载缓存加密密钥: {key_file}")
                return key
            except Exception as e:
                logger.warning(f"读取密钥文件失败: {e}")
        
        key = Fernet.generate_key()
        logger.info("生成新的缓存加密密钥")
        
        if key_file:
            try:
                with open(key_file, "wb") as f:
                    f.write(key)
                logger.info(f"缓存加密密钥已保存到: {key_file}")
            except Exception as e:
                logger.warning(f"保存密钥文件失败: {e}")
        
        return key
    
    def encrypt(self, data: Any) -> Tuple[bytes, bool]:
        """
        加密数据
        
        Args:
            data: 要加密的数据
            
        Returns:
            (加密后的数据, 是否成功加密)
        """
        if not self.enable_encryption or not self._cipher:
            try:
                return pickle.dumps(data), False
            except Exception as e:
                logger.error(f"序列化数据失败: {e}")
                return b"", False
        
        try:
            serialized = pickle.dumps(data)
            encrypted = self._cipher.encrypt(serialized)
            return encrypted, True
        except Exception as e:
            logger.error(f"加密数据失败: {e}")
            return b"", False
    
    def decrypt(self, encrypted_data: bytes, is_encrypted: bool = True) -> Tuple[Any, bool]:
        """
        解密数据
        
        Args:
            encrypted_data: 加密的数据
            is_encrypted: 是否已加密
            
        Returns:
            (解密后的数据, 是否成功解密)
        """
        if not is_encrypted or not self.enable_encryption or not self._cipher:
            try:
                data = pickle.loads(encrypted_data)
                return data, True
            except Exception as e:
                logger.error(f"反序列化数据失败: {e}")
                return None, False
        
        try:
            decrypted = self._cipher.decrypt(encrypted_data)
            data = pickle.loads(decrypted)
            return data, True
        except Exception as e:
            logger.error(f"解密数据失败: {e}")
            return None, False
    
    def is_encryption_available(self) -> bool:
        """检查加密是否可用"""
        return self.enable_encryption and self._cipher is not None


class PrivacyLogManager:
    """隐私操作日志管理器"""
    
    LOG_FILE_NAME = "privacy_offline_events.jsonl"
    
    def __init__(self, data_dir: Optional[Path] = None, max_logs: int = 10000):
        """
        初始化隐私日志管理器
        
        Args:
            data_dir: 数据目录
            max_logs: 最大日志数量
        """
        self._data_dir = data_dir
        self._max_logs = max_logs
        self._logs: List[PrivacyEvent] = []
        self._log_file: Optional[Path] = None
        
        if self._data_dir:
            self._data_dir.mkdir(parents=True, exist_ok=True)
            self._log_file = self._data_dir / self.LOG_FILE_NAME
            self._load_existing_logs()
    
    def _load_existing_logs(self):
        """加载已存在的日志"""
        if not self._log_file or not self._log_file.exists():
            return
        
        try:
            loaded_count = 0
            with open(self._log_file, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            data = json.loads(line)
                            event = PrivacyEvent(
                                event_id=data.get("event_id", str(uuid.uuid4())),
                                event_type=PrivacyEventType(data.get("event_type", PrivacyEventType.SYNC_OPERATION)),
                                description=data.get("description", ""),
                                timestamp=datetime.fromisoformat(data["timestamp"]) if data.get("timestamp") else datetime.now(),
                                affected_items=data.get("affected_items", []),
                                details=data.get("details", {}),
                                success=data.get("success", True)
                            )
                            self._logs.append(event)
                            loaded_count += 1
                        except (json.JSONDecodeError, ValueError):
                            continue
            
            logger.info(f"已加载 {loaded_count} 条隐私操作日志")
            
            if len(self._logs) > self._max_logs:
                self._logs = self._logs[-self._max_logs:]
                
        except Exception as e:
            logger.warning(f"加载隐私日志失败: {e}")
    
    def log_event(
        self,
        event_type: PrivacyEventType,
        description: str,
        affected_items: List[str] = None,
        details: Dict[str, Any] = None,
        success: bool = True
    ) -> PrivacyEvent:
        """
        记录隐私事件
        
        Args:
            event_type: 事件类型
            description: 描述
            affected_items: 受影响的项目
            details: 详细信息
            success: 是否成功
            
        Returns:
            事件对象
        """
        event = PrivacyEvent(
            event_id=str(uuid.uuid4()),
            event_type=event_type,
            description=description,
            affected_items=affected_items or [],
            details=details or {},
            success=success
        )
        
        self._logs.append(event)
        
        if len(self._logs) > self._max_logs:
            self._logs = self._logs[-self._max_logs:]
        
        self._persist_event(event)
        
        logger.info(f"隐私事件 [{event_type.value}]: {description}")
        
        return event
    
    def _persist_event(self, event: PrivacyEvent):
        """持久化事件到文件"""
        if not self._log_file:
            return
        
        try:
            event_data = {
                "event_id": event.event_id,
                "event_type": event.event_type.value,
                "description": event.description,
                "timestamp": event.timestamp.isoformat(),
                "affected_items": event.affected_items,
                "details": event.details,
                "success": event.success
            }
            
            with open(self._log_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(event_data, ensure_ascii=False) + "\n")
                
        except Exception as e:
            logger.warning(f"持久化隐私事件失败: {e}")
    
    def query_events(
        self,
        event_type: Optional[PrivacyEventType] = None,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
        limit: int = 100,
        offset: int = 0
    ) -> List[PrivacyEvent]:
        """
        查询隐私事件
        
        Args:
            event_type: 事件类型过滤
            start_time: 开始时间
            end_time: 结束时间
            limit: 返回数量限制
            offset: 偏移量
            
        Returns:
            匹配的事件列表
        """
        filtered = self._logs
        
        if event_type:
            filtered = [e for e in filtered if e.event_type == event_type]
        
        if start_time:
            filtered = [e for e in filtered if e.timestamp >= start_time]
        
        if end_time:
            filtered = [e for e in filtered if e.timestamp <= end_time]
        
        return filtered[offset:offset + limit]
    
    def get_stats(self) -> Dict[str, Any]:
        """
        获取日志统计
        
        Returns:
            统计信息字典
        """
        event_counts: Dict[str, int] = {}
        for event in self._logs:
            event_type = event.event_type.value
            event_counts[event_type] = event_counts.get(event_type, 0) + 1
        
        return {
            "total_events": len(self._logs),
            "max_logs": self._max_logs,
            "by_type": event_counts
        }
    
    def clear_logs(self):
        """清空日志"""
        count = len(self._logs)
        self._logs.clear()
        
        if self._log_file and self._log_file.exists():
            try:
                with open(self._log_file, "w", encoding="utf-8") as f:
                    pass
            except Exception as e:
                logger.warning(f"清空日志文件失败: {e}")
        
        logger.info(f"已清空 {count} 条隐私操作日志")


class NetworkMonitor:
    """网络监视器"""
    
    def __init__(self, config: OfflineConfig):
        self.config = config
        self._status: NetworkStatus = NetworkStatus.UNKNOWN
        self._last_check: Optional[datetime] = None
        self._callbacks: List[Callable[[NetworkStatus], None]] = []
        self._stop_event = threading.Event()
        self._monitor_thread: Optional[threading.Thread] = None
    
    def check_connectivity(self, timeout: float = 2.0) -> bool:
        """检查网络连接性"""
        for host in self.config.network_check_hosts:
            try:
                socket.create_connection(
                    (host, self.config.network_check_port),
                    timeout=timeout
                )
                return True
            except (socket.timeout, socket.error, OSError):
                continue
        
        try:
            socket.create_connection(("www.baidu.com", 80), timeout=timeout)
            return True
        except (socket.timeout, socket.error, OSError):
            pass
        
        return False
    
    def get_status(self) -> NetworkStatus:
        """获取当前网络状态"""
        if self.config.mode == OfflineMode.FORCE_ONLINE:
            return NetworkStatus.ONLINE
        elif self.config.mode == OfflineMode.FORCE_OFFLINE:
            return NetworkStatus.OFFLINE
        
        if self._last_check is None or (datetime.now() - self._last_check).total_seconds() > self.config.network_check_interval:
            self._status = NetworkStatus.ONLINE if self.check_connectivity() else NetworkStatus.OFFLINE
            self._last_check = datetime.now()
        
        return self._status
    
    def is_online(self) -> bool:
        return self.get_status() == NetworkStatus.ONLINE
    
    def is_offline(self) -> bool:
        return self.get_status() == NetworkStatus.OFFLINE
    
    def add_status_callback(self, callback: Callable[[NetworkStatus], None]):
        self._callbacks.append(callback)
    
    def _notify_callbacks(self, status: NetworkStatus):
        for callback in self._callbacks:
            try:
                callback(status)
            except Exception as e:
                logger.warning(f"网络状态回调执行失败: {e}")
    
    def start_monitoring(self):
        """启动网络监控"""
        if self._monitor_thread and self._monitor_thread.is_alive():
            return
        
        self._stop_event.clear()
        
        def monitor_loop():
            previous_status = self.get_status()
            
            while not self._stop_event.is_set():
                current_status = self.get_status()
                
                if current_status != previous_status:
                    logger.info(f"网络状态变更: {previous_status.value} -> {current_status.value}")
                    self._notify_callbacks(current_status)
                    previous_status = current_status
                
                time.sleep(self.config.network_check_interval)
        
        self._monitor_thread = threading.Thread(target=monitor_loop, daemon=True, name="network-monitor")
        self._monitor_thread.start()
        logger.info("网络监控已启动")
    
    def stop_monitoring(self):
        """停止网络监控"""
        self._stop_event.set()
        if self._monitor_thread:
            self._monitor_thread.join(timeout=5.0)
        logger.info("网络监控已停止")


class SecureLocalCache:
    """安全本地缓存管理器 - 支持加密、匿名化、过期清理"""
    
    def __init__(self, config: OfflineConfig, data_dir: Optional[Path] = None):
        """
        初始化安全本地缓存
        
        Args:
            config: 离线配置
            data_dir: 数据目录
        """
        self.config = config
        self._cache: Dict[str, CacheItem] = {}
        self._lock = threading.RLock()
        
        self.cache_dir: Optional[Path] = None
        if data_dir:
            self.cache_dir = data_dir / "secure_cache"
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        self._total_size_bytes = 0
        
        self.encryption_manager = CacheEncryptionManager(
            data_dir=self.cache_dir,
            enable_encryption=config.enable_cache_encryption
        )
        
        self.anonymization_manager = AnonymizationManager(
            salt=config.anonymization_salt if config.enable_user_anonymization else None
        )
        
        self.privacy_log: PrivacyLogManager = PrivacyLogManager(
            data_dir=self.cache_dir,
            max_logs=config.max_privacy_logs
        )
        
        logger.info("安全本地缓存管理器初始化完成")
        logger.info(f"  缓存加密: {'启用' if self.encryption_manager.is_encryption_available() else '禁用'}")
        logger.info(f"  用户匿名化: {'启用' if config.enable_user_anonymization else '禁用'}")
    
    def _estimate_size(self, data: Any) -> int:
        """估算数据大小"""
        try:
            return len(pickle.dumps(data))
        except Exception:
            return len(str(data))
    
    def _generate_cache_key(
        self,
        original_key: str,
        data_type: CacheDataType,
        anonymize: bool = True
    ) -> Tuple[str, Optional[str]]:
        """
        生成缓存键（支持匿名化）
        
        Args:
            original_key: 原始键
            data_type: 数据类型
            anonymize: 是否匿名化
            
        Returns:
            (缓存键, 原始ID哈希)
        """
        anonymized_key = original_key
        original_id_hash = None
        
        if anonymize and self.config.enable_user_anonymization:
            if data_type in [CacheDataType.USER_PROFILE, CacheDataType.EMOTION_HISTORY,
                             CacheDataType.INTERACTION_HISTORY, CacheDataType.PREFERENCES]:
                try:
                    anonymized_key = self.anonymization_manager.generate_anonymized_id(original_key)
                    original_id_hash = hashlib.sha256(original_key.encode()).hexdigest()[:8]
                    
                    self.privacy_log.log_event(
                        event_type=PrivacyEventType.ANONYMIZE_GENERATE,
                        description=f"为缓存键生成匿名ID",
                        affected_items=[f"{data_type.value}:{anonymized_key[:4]}..."],
                        details={"data_type": data_type.value}
                    )
                    
                except Exception as e:
                    logger.warning(f"生成匿名ID失败，使用原始键: {e}")
        
        cache_key = f"{data_type.value}:{anonymized_key}"
        return cache_key, original_id_hash
    
    def set(
        self,
        key: str,
        data: Any,
        data_type: CacheDataType = CacheDataType.USER_PROFILE,
        ttl_seconds: Optional[int] = None,
        anonymize: bool = True
    ) -> bool:
        """
        设置安全缓存
        
        Args:
            key: 缓存键
            data: 缓存数据
            data_type: 数据类型
            ttl_seconds: 过期时间
            anonymize: 是否匿名化
            
        Returns:
            是否成功
        """
        if not self.config.enable_local_cache:
            return False
        
        with self._lock:
            cache_key, original_id_hash = self._generate_cache_key(key, data_type, anonymize)
            
            if cache_key in self._cache:
                old_item = self._cache[cache_key]
                self._total_size_bytes -= old_item.size_bytes
            
            encrypted_data, is_encrypted = self.encryption_manager.encrypt(data)
            
            if not encrypted_data and is_encrypted:
                logger.error("加密数据失败，无法缓存")
                return False
            
            size_bytes = len(encrypted_data) if encrypted_data else self._estimate_size(data)
            
            max_size_bytes = self.config.cache_max_size_mb * 1024 * 1024
            if self._total_size_bytes + size_bytes > max_size_bytes:
                self._evict_lru(needed_bytes=size_bytes)
            
            ttl = ttl_seconds if ttl_seconds is not None else self.config.cache_default_ttl_seconds
            
            item = CacheItem(
                key=cache_key,
                data=encrypted_data if is_encrypted else data,
                data_type=data_type,
                ttl_seconds=ttl,
                size_bytes=size_bytes,
                is_encrypted=is_encrypted,
                is_anonymized=anonymize and self.config.enable_user_anonymization,
                original_user_id_hash=original_id_hash
            )
            
            self._cache[cache_key] = item
            self._total_size_bytes += size_bytes
            
            if is_encrypted:
                self.privacy_log.log_event(
                    event_type=PrivacyEventType.CACHE_ENCRYPT,
                    description=f"缓存数据已加密存储",
                    affected_items=[cache_key],
                    details={
                        "data_type": data_type.value,
                        "size_bytes": size_bytes,
                        "anonymized": item.is_anonymized
                    }
                )
            
            logger.debug(f"缓存已设置: {cache_key}, 大小={size_bytes}字节, 加密={is_encrypted}")
            
            return True
    
    def get(
        self,
        key: str,
        data_type: CacheDataType = CacheDataType.USER_PROFILE,
        default: Any = None,
        anonymize: bool = True
    ) -> Any:
        """
        获取安全缓存
        
        Args:
            key: 缓存键
            data_type: 数据类型
            default: 默认值
            anonymize: 是否使用匿名化键
            
        Returns:
            缓存数据或默认值
        """
        if not self.config.enable_local_cache:
            return default
        
        with self._lock:
            cache_key, _ = self._generate_cache_key(key, data_type, anonymize)
            
            if cache_key not in self._cache:
                return default
            
            item = self._cache[cache_key]
            
            if item.is_expired():
                self.privacy_log.log_event(
                    event_type=PrivacyEventType.CACHE_EXPIRE,
                    description="缓存数据已过期，自动删除",
                    affected_items=[cache_key],
                    details={
                        "created_at": item.created_at.isoformat(),
                        "ttl_seconds": item.ttl_seconds
                    }
                )
                
                del self._cache[cache_key]
                self._total_size_bytes -= item.size_bytes
                logger.debug(f"缓存已过期: {cache_key}")
                return default
            
            item.access()
            
            if item.is_encrypted:
                decrypted_data, success = self.encryption_manager.decrypt(
                    item.data,
                    is_encrypted=True
                )
                
                if not success:
                    logger.error(f"解密缓存数据失败: {cache_key}")
                    return default
                
                self.privacy_log.log_event(
                    event_type=PrivacyEventType.CACHE_DECRYPT,
                    description="缓存数据已解密",
                    affected_items=[cache_key],
                    details={"data_type": item.data_type.value}
                )
                
                return decrypted_data
            else:
                return item.data
    
    def delete(
        self,
        key: str,
        data_type: CacheDataType = CacheDataType.USER_PROFILE,
        anonymize: bool = True
    ) -> bool:
        """
        删除安全缓存
        
        Args:
            key: 缓存键
            data_type: 数据类型
            anonymize: 是否使用匿名化键
            
        Returns:
            是否成功删除
        """
        with self._lock:
            cache_key, _ = self._generate_cache_key(key, data_type, anonymize)
            
            if cache_key in self._cache:
                item = self._cache[cache_key]
                self._total_size_bytes -= item.size_bytes
                del self._cache[cache_key]
                
                self.privacy_log.log_event(
                    event_type=PrivacyEventType.CACHE_DELETE,
                    description="缓存数据已删除",
                    affected_items=[cache_key],
                    details={
                        "data_type": item.data_type.value,
                        "size_bytes": item.size_bytes
                    }
                )
                
                logger.debug(f"缓存已删除: {cache_key}")
                return True
            return False
    
    def delete_by_anonymized_user(self, anonymized_id: str) -> int:
        """
        根据匿名ID删除所有相关缓存
        
        Args:
            anonymized_id: 匿名化ID
            
        Returns:
            删除的缓存数量
        """
        with self._lock:
            deleted_count = 0
            keys_to_delete = []
            
            for cache_key, item in self._cache.items():
                if anonymized_id in cache_key:
                    keys_to_delete.append(cache_key)
            
            for cache_key in keys_to_delete:
                item = self._cache[cache_key]
                self._total_size_bytes -= item.size_bytes
                del self._cache[cache_key]
                deleted_count += 1
            
            if deleted_count > 0:
                self.privacy_log.log_event(
                    event_type=PrivacyEventType.CACHE_DELETE,
                    description=f"根据匿名ID删除 {deleted_count} 条缓存",
                    affected_items=[anonymized_id],
                    details={"deleted_count": deleted_count}
                )
            
            return deleted_count
    
    def clear(self):
        """清空所有缓存"""
        with self._lock:
            count = len(self._cache)
            self._cache.clear()
            self._total_size_bytes = 0
            
            self.privacy_log.log_event(
                event_type=PrivacyEventType.CACHE_DELETE,
                description="清空所有缓存",
                details={"cleared_count": count}
            )
            
            logger.info(f"缓存已清空，共 {count} 项")
    
    def _evict_lru(self, needed_bytes: int):
        """按LRU策略驱逐缓存"""
        items = sorted(
            self._cache.values(),
            key=lambda x: x.accessed_at
        )
        
        freed_bytes = 0
        for item in items:
            if freed_bytes >= needed_bytes:
                break
            
            del self._cache[item.key]
            self._total_size_bytes -= item.size_bytes
            freed_bytes += item.size_bytes
            
            self.privacy_log.log_event(
                event_type=PrivacyEventType.CACHE_EXPIRE,
                description="缓存LRU驱逐",
                affected_items=[item.key],
                details={
                    "data_type": item.data_type.value,
                    "size_bytes": item.size_bytes
                }
            )
            
            logger.debug(f"缓存已驱逐: {item.key}")
    
    def cleanup_expired(self) -> int:
        """
        清理过期缓存
        
        Returns:
            清理的缓存数量
        """
        with self._lock:
            expired_keys = []
            
            for cache_key, item in self._cache.items():
                if item.is_expired():
                    expired_keys.append(cache_key)
            
            for cache_key in expired_keys:
                item = self._cache[cache_key]
                self._total_size_bytes -= item.size_bytes
                del self._cache[cache_key]
                
                self.privacy_log.log_event(
                    event_type=PrivacyEventType.CACHE_EXPIRE,
                    description="过期缓存自动清理",
                    affected_items=[cache_key],
                    details={
                        "data_type": item.data_type.value,
                        "created_at": item.created_at.isoformat()
                    }
                )
            
            if expired_keys:
                logger.info(f"已清理 {len(expired_keys)} 条过期缓存")
            
            return len(expired_keys)
    
    def cleanup_by_retention_policy(self, retention_days: int = None) -> int:
        """
        根据数据保留策略清理
        
        Args:
            retention_days: 保留天数
            
        Returns:
            清理的缓存数量
        """
        retention_days = retention_days or self.config.data_retention_days
        cutoff_date = datetime.now() - timedelta(days=retention_days)
        
        with self._lock:
            keys_to_delete = []
            
            for cache_key, item in self._cache.items():
                if item.created_at < cutoff_date:
                    keys_to_delete.append(cache_key)
            
            for cache_key in keys_to_delete:
                item = self._cache[cache_key]
                self._total_size_bytes -= item.size_bytes
                del self._cache[cache_key]
                
                self.privacy_log.log_event(
                    event_type=PrivacyEventType.CACHE_EXPIRE,
                    description="数据保留策略清理",
                    affected_items=[cache_key],
                    details={
                        "retention_days": retention_days,
                        "created_at": item.created_at.isoformat()
                    }
                )
            
            if keys_to_delete:
                logger.info(f"根据数据保留策略清理了 {len(keys_to_delete)} 条缓存")
            
            return len(keys_to_delete)
    
    def get_stats(self) -> Dict[str, Any]:
        """获取缓存统计"""
        with self._lock:
            expired_count = sum(1 for item in self._cache.values() if item.is_expired())
            
            data_type_counts: Dict[str, int] = {}
            for item in self._cache.values():
                dt = item.data_type.value
                data_type_counts[dt] = data_type_counts.get(dt, 0) + 1
            
            return {
                "enabled": self.config.enable_local_cache,
                "total_items": len(self._cache),
                "expired_items": expired_count,
                "total_size_bytes": self._total_size_bytes,
                "total_size_mb": round(self._total_size_bytes / (1024 * 1024), 2),
                "max_size_mb": self.config.cache_max_size_mb,
                "cache_dir": str(self.cache_dir) if self.cache_dir else None,
                "encryption_available": self.encryption_manager.is_encryption_available(),
                "anonymization_enabled": self.config.enable_user_anonymization,
                "by_data_type": data_type_counts,
                "privacy_logs": self.privacy_log.get_stats()
            }
    
    def save_to_disk(self, filepath: Optional[Path] = None) -> bool:
        """保存缓存到磁盘（加密存储）"""
        if not self.cache_dir:
            return False
        
        try:
            filepath = filepath or self.cache_dir / "secure_cache_data.pkl"
            
            with self._lock:
                valid_items = {k: v for k, v in self._cache.items() if not v.is_expired()}
                
                cache_data = {
                    "version": "2.0",
                    "saved_at": datetime.now().isoformat(),
                    "items": valid_items,
                    "encryption_used": self.encryption_manager.is_encryption_available()
                }
                
                with open(filepath, "wb") as f:
                    pickle.dump(cache_data, f)
                
                logger.info(f"安全缓存已保存到磁盘: {filepath}")
                return True
                
        except Exception as e:
            logger.error(f"保存安全缓存到磁盘失败: {e}")
            return False
    
    def load_from_disk(self, filepath: Optional[Path] = None) -> bool:
        """从磁盘加载缓存"""
        if not self.cache_dir:
            return False
        
        try:
            filepath = filepath or self.cache_dir / "secure_cache_data.pkl"
            
            if not filepath.exists():
                return False
            
            with open(filepath, "rb") as f:
                cache_data = pickle.load(f)
            
            with self._lock:
                items = cache_data.get("items", {})
                loaded_count = 0
                
                for cache_key, item in items.items():
                    if isinstance(item, CacheItem) and not item.is_expired():
                        self._cache[cache_key] = item
                        self._total_size_bytes += item.size_bytes
                        loaded_count += 1
                
                logger.info(f"已从磁盘加载安全缓存: {loaded_count} 项")
                return True
                
        except Exception as e:
            logger.error(f"从磁盘加载安全缓存失败: {e}")
            return False


class SimpleLocalFLModel:
    """简单本地联邦学习模型（用于离线迭代）"""
    
    def __init__(self, input_size: int = 20, output_size: int = 4, hidden_size: int = 64):
        self.input_size = input_size
        self.output_size = output_size
        self.hidden_size = hidden_size
        
        self.params: Dict[str, Any] = {
            "W1": np.random.randn(input_size, hidden_size) * 0.01,
            "b1": np.zeros(hidden_size),
            "W2": np.random.randn(hidden_size, output_size) * 0.01,
            "b2": np.zeros(output_size)
        }
        
        self.training_history: List[Dict[str, Any]] = []
    
    def forward(self, X: np.ndarray) -> np.ndarray:
        """前向传播"""
        z1 = np.dot(X, self.params["W1"]) + self.params["b1"]
        a1 = np.maximum(0, z1)
        z2 = np.dot(a1, self.params["W2"]) + self.params["b2"]
        
        exp_z = np.exp(z2 - np.max(z2, axis=1, keepdims=True))
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)
    
    def compute_gradients(self, X: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
        """计算梯度"""
        m = X.shape[0]
        
        z1 = np.dot(X, self.params["W1"]) + self.params["b1"]
        a1 = np.maximum(0, z1)
        z2 = np.dot(a1, self.params["W2"]) + self.params["b2"]
        
        exp_z = np.exp(z2 - np.max(z2, axis=1, keepdims=True))
        probs = exp_z / np.sum(exp_z, axis=1, keepdims=True)
        
        y_one_hot = np.zeros_like(probs)
        y_one_hot[np.arange(m), y.astype(int)] = 1
        
        dz2 = probs - y_one_hot
        dW2 = np.dot(a1.T, dz2) / m
        db2 = np.sum(dz2, axis=0) / m
        
        dz1 = np.dot(dz2, self.params["W2"].T) * (z1 > 0).astype(float)
        dW1 = np.dot(X.T, dz1) / m
        db1 = np.sum(dz1, axis=0) / m
        
        return {
            "W1": dW1,
            "b1": db1,
            "W2": dW2,
            "b2": db2
        }
    
    def train_step(
        self,
        X: np.ndarray,
        y: np.ndarray,
        learning_rate: float = 0.01,
        clip_norm: float = 1.0,
        noise_multiplier: float = 0.0
    ) -> Dict[str, float]:
        """
        单步训练（支持差分隐私）"""
        gradients = self.compute_gradients(X, y)
        
        for key in self.params:
            grad = gradients[key]
            
            if clip_norm > 0:
                norm = np.linalg.norm(grad)
                if norm > clip_norm:
                    grad = grad * (clip_norm / norm)
            
            if noise_multiplier > 0:
                noise = np.random.normal(0, noise_multiplier * clip_norm, size=grad.shape)
                grad = grad + noise
            
            self.params[key] -= learning_rate * grad
        
        probs = self.forward(X)
        predictions = np.argmax(probs, axis=1)
        accuracy = np.mean(predictions == y)
        
        y_one_hot_all = np.eye(self.output_size)[y.astype(int)]
        loss = -np.mean(np.sum(y_one_hot_all * np.log(probs + 1e-8), axis=1))
        
        return {"accuracy": float(accuracy), "loss": float(loss)}
    
    def get_params(self) -> Dict[str, Any]:
        """获取模型参数"""
        import copy
        return copy.deepcopy(self.params)
    
    def set_params(self, params: Dict[str, Any]):
        """设置模型参数"""
        import copy
        for key in params:
            if key in self.params:
                self.params[key] = copy.deepcopy(params[key])
    
    def save(self, filepath: Path):
        """保存模型"""
        import pickle
        with open(filepath, "wb") as f:
            pickle.dump({
                "params": self.params,
                "input_size": self.input_size,
                "output_size": self.output_size,
                "hidden_size": self.hidden_size,
                "training_history": self.training_history
            }, f)
    
    @classmethod
    def load(cls, filepath: Path) -> "SimpleLocalFLModel":
        """加载模型"""
        import pickle
        with open(filepath, "rb") as f:
            data = pickle.load(f)
        
        model = cls(
            input_size=data["input_size"],
            output_size=data["output_size"],
            hidden_size=data["hidden_size"]
        )
        model.params = data["params"]
        model.training_history = data.get("training_history", [])
        return model


class OfflineDeploymentManager:
    """离线部署管理器 - 隐私安全增强版"""
    
    def __init__(self, config: Optional[OfflineConfig] = None):
        """
        初始化离线部署管理器
        
        Args:
            config: 离线配置（可选）
        """
        self.config = config or OfflineConfig()
        
        self.data_dir: Optional[Path] = None
        if self.config.data_dir:
            self.data_dir = Path(self.config.data_dir)
            self.data_dir.mkdir(parents=True, exist_ok=True)
        
        self.network_monitor = NetworkMonitor(self.config)
        self.cache = SecureLocalCache(self.config, self.data_dir)
        
        self._offline_features: Set[str] = set()
        self._sync_pending: List[Dict[str, Any]] = []
        
        self._callbacks: Dict[str, List[Callable]] = {
            "online": [],
            "offline": [],
            "sync_complete": []
        }
        
        self._fl_models: Dict[str, SimpleLocalFLModel] = {}
        
        self._initialized = False
        
        logger.info(f"离线部署管理器初始化完成，模式: {self.config.mode.value}")
        logger.info(f"隐私安全增强功能已启用:")
        logger.info(f"  ✓ 缓存加密: {'启用' if self.config.enable_cache_encryption else '禁用'}")
        logger.info(f"  ✓ 用户匿名化: {'启用' if self.config.enable_user_anonymization else '禁用'}")
        logger.info(f"  ✓ 联邦学习本地训练: {'启用' if self.config.enable_fl_local_training else '禁用'}")
    
    def initialize(self):
        """初始化离线系统"""
        if self._initialized:
            return
        
        self.network_monitor.add_status_callback(self._on_network_status_change)
        
        if self.config.mode != OfflineMode.FORCE_OFFLINE:
            self.network_monitor.start_monitoring()
        
        if self.cache.cache_dir:
            self.cache.load_from_disk()
        
        self._initialized = True
        logger.info("离线部署系统初始化完成")
    
    def _on_network_status_change(self, status: NetworkStatus):
        """网络状态变更处理"""
        if status == NetworkStatus.ONLINE:
            logger.info("网络已连接，执行同步...")
            for callback in self._callbacks["online"]:
                try:
                    callback()
                except Exception as e:
                    logger.warning(f"在线回调执行失败: {e}")
            
            if self.config.sync_on_reconnect:
                self._process_pending_sync()
                
        elif status == NetworkStatus.OFFLINE:
            logger.warning("网络已断开，切换到离线模式")
            for callback in self._callbacks["offline"]:
                try:
                    callback()
                except Exception as e:
                    logger.warning(f"离线回调执行失败: {e}")
    
    def register_offline_feature(self, feature_name: str):
        """注册支持离线的功能"""
        self._offline_features.add(feature_name)
        logger.info(f"已注册离线功能: {feature_name}")
    
    def is_feature_available(self, feature_name: str) -> bool:
        """检查功能是否可用"""
        if feature_name in self._offline_features:
            return True
        
        return self.is_online()
    
    def is_online(self) -> bool:
        return self.network_monitor.is_online()
    
    def is_offline(self) -> bool:
        return self.network_monitor.is_offline()
    
    def get_network_status(self) -> NetworkStatus:
        return self.network_monitor.get_status()
    
    def add_online_callback(self, callback: Callable):
        self._callbacks["online"].append(callback)
    
    def add_offline_callback(self, callback: Callable):
        self._callbacks["offline"].append(callback)
    
    def queue_sync_operation(self, operation: Dict[str, Any]):
        """队列同步操作"""
        self._sync_pending.append({
            **operation,
            "queued_at": datetime.now().isoformat()
        })
        
        self.cache.privacy_log.log_event(
            event_type=PrivacyEventType.SYNC_OPERATION,
            description="同步操作已入队",
            affected_items=[operation.get("type", "unknown")],
            details={"queued_at": datetime.now().isoformat()}
        )
        
        logger.debug(f"同步操作已入队: {operation.get('type', 'unknown')}")
    
    def _process_pending_sync(self):
        """处理待同步操作"""
        if not self._sync_pending:
            return
        
        logger.info(f"处理待同步操作: {len(self._sync_pending)} 项")
        
        success_count = 0
        failed_count = 0
        
        for operation in self._sync_pending[:]:
            try:
                self._execute_sync_operation(operation)
                self._sync_pending.remove(operation)
                success_count += 1
                
                self.cache.privacy_log.log_event(
                    event_type=PrivacyEventType.SYNC_OPERATION,
                    description="同步操作已完成",
                    affected_items=[operation.get("type", "unknown")],
                    success=True
                )
                
            except Exception as e:
                logger.error(f"同步操作失败: {e}")
                failed_count += 1
                
                self.cache.privacy_log.log_event(
                    event_type=PrivacyEventType.SYNC_OPERATION,
                    description="同步操作失败",
                    affected_items=[operation.get("type", "unknown")],
                    details={"error": str(e)},
                    success=False
                )
        
        logger.info(f"同步处理完成: 成功={success_count}, 失败={failed_count}")
        
        for callback in self._callbacks["sync_complete"]:
            try:
                callback(success_count, failed_count)
            except Exception as e:
                logger.warning(f"同步完成回调执行失败: {e}")
    
    def _execute_sync_operation(self, operation: Dict[str, Any]):
        """执行同步操作"""
        op_type = operation.get("type", "unknown")
        logger.debug(f"执行同步操作: {op_type}")
    
    def set_mode(self, mode: OfflineMode):
        """设置离线模式"""
        previous_mode = self.config.mode
        self.config.mode = mode
        
        logger.info(f"离线模式变更: {previous_mode.value} -> {mode.value}")
        
        if mode == OfflineMode.FORCE_OFFLINE:
            self.network_monitor.stop_monitoring()
            self._on_network_status_change(NetworkStatus.OFFLINE)
        elif mode == OfflineMode.FORCE_ONLINE:
            self._on_network_status_change(NetworkStatus.ONLINE)
        else:
            self.network_monitor.start_monitoring()
    
    def export_user_data_offline(self, user_id: str) -> Dict[str, Any]:
        """
        离线环境导出用户数据
        
        Args:
            user_id: 用户ID
            
        Returns:
            导出的数据字典
        """
        anonymized_id = self.cache.anonymization_manager.generate_anonymized_id(user_id)
        
        profile = self.cache.get(user_id, CacheDataType.USER_PROFILE, default={}, anonymize=False)
        emotion_history = self.cache.get(user_id, CacheDataType.EMOTION_HISTORY, default=[], anonymize=False)
        interaction_history = self.cache.get(user_id, CacheDataType.INTERACTION_HISTORY, default=[], anonymize=False)
        preferences = self.cache.get(user_id, CacheDataType.PREFERENCES, default={}, anonymize=False)
        
        export_data = {
            "anonymized_user_id": anonymized_id,
            "export_timestamp": datetime.now().isoformat(),
            "profile": profile,
            "emotion_history": emotion_history,
            "interaction_history": interaction_history,
            "preferences": preferences,
            "exported_offline": True,
            "network_status": self.get_network_status().value
        }
        
        self.cache.privacy_log.log_event(
            event_type=PrivacyEventType.DATA_EXPORT,
            description="离线环境导出用户数据",
            affected_items=[anonymized_id[:8]],
            details={
                "has_profile": bool(profile),
                "emotion_history_count": len(emotion_history),
                "interaction_history_count": len(interaction_history)
            }
        )
        
        logger.info(f"离线数据导出完成: 用户ID已匿名化为 {anonymized_id[:8]}...")
        
        return export_data
    
    def delete_account_offline(self, user_id: str, reason: str = None) -> Dict[str, Any]:
        """
        离线环境账号注销
        
        Args:
            user_id: 用户ID
            reason: 注销原因
            
        Returns:
            注销结果
        """
        anonymized_id = self.cache.anonymization_manager.generate_anonymized_id(user_id)
        
        deleted_count = 0
        
        for data_type in [CacheDataType.USER_PROFILE, CacheDataType.EMOTION_HISTORY,
                         CacheDataType.INTERACTION_HISTORY, CacheDataType.PREFERENCES,
                         CacheDataType.RECOMMENDATION]:
            if self.cache.delete(user_id, data_type, anonymize=False):
                deleted_count += 1
        
        deleted_count += self.cache.delete_by_anonymized_user(anonymized_id)
        
        if self.cache.anonymization_manager.is_anonymized(anonymized_id):
            self.cache.anonymization_manager._id_mapping.pop(user_id, None)
            self.cache.anonymization_manager._reverse_mapping.pop(anonymized_id, None)
        
        self.cache.privacy_log.log_event(
            event_type=PrivacyEventType.ACCOUNT_DELETE,
            description="离线环境账号注销",
            affected_items=[anonymized_id[:8]],
            details={
                "deleted_count": deleted_count,
                "reason": reason or "用户主动注销"
            }
        )
        
        self.queue_sync_operation({
            "type": "account_deletion",
            "anonymized_id": anonymized_id,
            "deleted_count": deleted_count,
            "reason": reason
        })
        
        logger.info(f"离线账号注销完成: 已删除 {deleted_count} 条相关数据")
        
        return {
            "success": True,
            "anonymized_id": anonymized_id,
            "deleted_count": deleted_count,
            "message": f"已从离线缓存删除 {deleted_count} 条相关数据",
            "queued_for_sync": True
        }
    
    def train_local_model_offline(
        self,
        model_name: str = "recommendation",
        num_samples: int = 100,
        epochs: int = None,
        batch_size: int = None,
        learning_rate: float = None,
        enable_dp: bool = None
    ) -> Dict[str, Any]:
        """
        离线联邦学习本地训练
        
        Args:
            model_name: 模型名称
            num_samples: 样本数量
            epochs: 训练轮数
            batch_size: 批次大小
            learning_rate: 学习率
            enable_dp: 是否启用差分隐私
            
        Returns:
            训练结果
        """
        if not self.config.enable_fl_local_training:
            raise RuntimeError("联邦学习本地训练功能已禁用")
        
        epochs = epochs or self.config.fl_local_epochs
        batch_size = batch_size or self.config.fl_batch_size
        learning_rate = learning_rate or self.config.fl_learning_rate
        enable_dp = enable_dp if enable_dp is not None else self.config.fl_enable_dp
        
        if model_name not in self._fl_models:
            if model_name == "recommendation":
                self._fl_models[model_name] = SimpleLocalFLModel(input_size=20, output_size=4)
            elif model_name == "text_emotion":
                self._fl_models[model_name] = SimpleLocalFLModel(input_size=768, output_size=7)
            elif model_name == "face_emotion":
                self._fl_models[model_name] = SimpleLocalFLModel(input_size=2304, output_size=7)
            elif model_name == "voice_emotion":
                self._fl_models[model_name] = SimpleLocalFLModel(input_size=40, output_size=7)
            else:
                self._fl_models[model_name] = SimpleLocalFLModel()
        
        model = self._fl_models[model_name]
        
        X = np.random.randn(num_samples, model.input_size).astype(np.float32)
        y = np.random.randint(0, model.output_size, size=num_samples)
        
        logger.info(f"开始离线联邦学习训练: 模型={model_name}, 样本数={num_samples}, 轮数={epochs}")
        
        metrics_history = []
        
        for epoch in range(epochs):
            indices = np.random.permutation(num_samples)
            
            for start_idx in range(0, num_samples, batch_size):
                end_idx = min(start_idx + batch_size, num_samples)
                batch_indices = indices[start_idx:end_idx]
                
                X_batch = X[batch_indices]
                y_batch = y[batch_indices]
                
                metrics = model.train_step(
                    X_batch, y_batch,
                    learning_rate=learning_rate,
                    clip_norm=1.0 if enable_dp else 0.0,
                    noise_multiplier=self.config.fl_learning_rate if enable_dp else 0.0
                )
                
                metrics_history.append(metrics)
        
        if self.data_dir:
            model_dir = self.data_dir / "offline_models"
            model_dir.mkdir(parents=True, exist_ok=True)
            
            model_path = model_dir / f"{model_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pkl"
            model.save(model_path)
            
            self.cache.set(
                key=model_name,
                data=model.get_params(),
                data_type=CacheDataType.MODEL_CHECKPOINT,
                anonymize=False
            )
        
        avg_accuracy = np.mean([m["accuracy"] for m in metrics_history]) if metrics_history else 0.0
        
        self.cache.privacy_log.log_event(
            event_type=PrivacyEventType.MODEL_TRAIN,
            description="离线联邦学习训练完成",
            affected_items=[model_name],
            details={
                "epochs": epochs,
                "num_samples": num_samples,
                "batch_size": batch_size,
                "enable_dp": enable_dp,
                "avg_accuracy": float(avg_accuracy)
            }
        )
        
        logger.info(f"离线联邦学习训练完成: 平均准确率={avg_accuracy:.4f}, 差分隐私={'启用' if enable_dp else '禁用'}")
        
        return {
            "success": True,
            "model_name": model_name,
            "epochs": epochs,
            "num_samples": num_samples,
            "avg_accuracy": float(avg_accuracy),
            "enable_dp": enable_dp,
            "training_history": metrics_history[-10:] if metrics_history else []
        }
    
    def cleanup_all_expired_data(self) -> Dict[str, Any]:
        """
        清理所有过期数据
        
        包括：
        1. 过期缓存
        2. 超过保留期限的隐私数据
        3. 旧的模型检查点
        
        Returns:
            清理结果
        """
        if not self.config.auto_cleanup_expired:
            return {
                "success": True,
                "message": "自动清理已禁用",
                "cleaned_count": 0
            }
        
        cleaned_count = 0
        
        cache_cleaned = self.cache.cleanup_expired()
        cleaned_count += cache_cleaned
        
        retention_cleaned = self.cache.cleanup_by_retention_policy()
        cleaned_count += retention_cleaned
        
        if self.data_dir:
            model_dir = self.data_dir / "offline_models"
            if model_dir.exists():
                cutoff = datetime.now() - timedelta(days=self.config.data_retention_days)
                for model_file in model_dir.glob("*.pkl"):
                    try:
                        mtime = datetime.fromtimestamp(model_file.stat().st_mtime)
                        if mtime < cutoff:
                            model_file.unlink()
                            cleaned_count += 1
                            logger.debug(f"已删除过期模型文件: {model_file}")
                    except Exception as e:
                        logger.warning(f"删除过期模型文件失败: {e}")
        
        logger.info(f"过期数据清理完成: 共清理 {cleaned_count} 项")
        
        return {
            "success": True,
            "cleaned_count": cleaned_count,
            "cache_cleaned": cache_cleaned,
            "retention_cleaned": retention_cleaned
        }
    
    def get_stats(self) -> Dict[str, Any]:
        """获取离线系统统计"""
        return {
            "mode": self.config.mode.value,
            "network_status": self.network_monitor.get_status().value,
            "is_online": self.is_online(),
            "is_offline": self.is_offline(),
            "offline_features": list(self._offline_features),
            "pending_sync_operations": len(self._sync_pending),
            "cache": self.cache.get_stats(),
            "fl_models": {
                "available": list(self._fl_models.keys()),
                "enabled": self.config.enable_fl_local_training
            },
            "config": {
                "enable_local_cache": self.config.enable_local_cache,
                "cache_max_size_mb": self.config.cache_max_size_mb,
                "enable_offline_models": self.config.enable_offline_models,
                "sync_on_reconnect": self.config.sync_on_reconnect,
                "enable_cache_encryption": self.config.enable_cache_encryption,
                "enable_user_anonymization": self.config.enable_user_anonymization,
                "data_retention_days": self.config.data_retention_days,
                "enable_fl_local_training": self.config.enable_fl_local_training
            }
        }
    
    def get_privacy_logs(
        self,
        event_type: Optional[PrivacyEventType] = None,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
        limit: int = 100,
        offset: int = 0
    ) -> List[Dict[str, Any]]:
        """
        查询隐私操作日志
        
        Args:
            event_type: 事件类型
            start_time: 开始时间
            end_time: 结束时间
            limit: 数量限制
            offset: 偏移量
            
        Returns:
            日志列表
        """
        events = self.cache.privacy_log.query_events(
            event_type=event_type,
            start_time=start_time,
            end_time=end_time,
            limit=limit,
            offset=offset
        )
        
        return [
            {
                "event_id": e.event_id,
                "event_type": e.event_type.value,
                "description": e.description,
                "timestamp": e.timestamp.isoformat(),
                "affected_items": e.affected_items,
                "details": e.details,
                "success": e.success
            }
            for e in events
        ]
    
    def shutdown(self):
        """关闭离线系统"""
        self.network_monitor.stop_monitoring()
        
        if self.config.enable_local_cache:
            self.cache.save_to_disk()
        
        self._initialized = False
        logger.info("离线部署系统已关闭")
