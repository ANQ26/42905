"""
隐私保护模块
===========
提供数据加密、隐私保护、数据清理等功能

改进内容:
1. 移除加密解密的重复编解码
2. 密钥备份和环境变量配置
3. 固定盐值用户匿名化保证ID唯一
4. 扩展数据清理支持数据库和文件存储
5. 导出数据可配置字段
6. 隐私事件持久化保存到文件
7. 细化异常类型
8. 完善空值校验和日志记录
"""
import hashlib
import json
import os
import shutil
import sqlite3
import uuid
from abc import ABC, abstractmethod
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Protocol, Set, Union
from loguru import logger

try:
    from cryptography.fernet import Fernet, InvalidToken
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
    CRYPTO_AVAILABLE = True
except ImportError:
    CRYPTO_AVAILABLE = False
    logger.warning("cryptography库未安装，加密功能将受限")

from app.config import Settings


class PrivacyError(Exception):
    """隐私操作基础异常"""
    def __init__(self, message: str, error_code: str = "PRIVACY_ERROR"):
        self.message = message
        self.error_code = error_code
        super().__init__(self.message)


class EncryptionError(PrivacyError):
    """加密操作异常"""
    def __init__(self, message: str, error_code: str = "ENCRYPTION_ERROR"):
        super().__init__(message, error_code)


class DecryptionError(PrivacyError):
    """解密操作异常"""
    def __init__(self, message: str, error_code: str = "DECRYPTION_ERROR"):
        super().__init__(message, error_code)


class KeyManagementError(PrivacyError):
    """密钥管理异常"""
    def __init__(self, message: str, error_code: str = "KEY_ERROR"):
        super().__init__(message, error_code)


class DataCleanupError(PrivacyError):
    """数据清理异常"""
    def __init__(self, message: str, error_code: str = "CLEANUP_ERROR"):
        super().__init__(message, error_code)


class DataExportError(PrivacyError):
    """数据导出异常"""
    def __init__(self, message: str, error_code: str = "EXPORT_ERROR"):
        super().__init__(message, error_code)


class DataDeletionError(PrivacyError):
    """数据删除异常"""
    def __init__(self, message: str, error_code: str = "DELETION_ERROR"):
        super().__init__(message, error_code)


class AnonymizationError(PrivacyError):
    """匿名化异常"""
    def __init__(self, message: str, error_code: str = "ANONYMIZATION_ERROR"):
        super().__init__(message, error_code)


class InvalidParameterError(PrivacyError):
    """无效参数异常"""
    def __init__(self, message: str, parameter: str = None):
        self.parameter = parameter
        msg = f"参数错误: {message}"
        if parameter:
            msg = f"参数 '{parameter}' 错误: {message}"
        super().__init__(msg, "INVALID_PARAMETER")


class EventType(str, Enum):
    """隐私事件类型"""
    DATA_ENCRYPT = "data_encrypt"
    DATA_DECRYPT = "data_decrypt"
    DATA_EXPORT = "data_export"
    DATA_DELETION = "data_deletion"
    DATA_CLEANUP = "data_cleanup"
    USER_ANONYMIZE = "user_anonymize"
    KEY_ROTATE = "key_rotate"
    KEY_BACKUP = "key_backup"
    KEY_RESTORE = "key_restore"
    POLICY_CHANGE = "policy_change"


class StorageType(str, Enum):
    """存储类型"""
    DICT = "dict"
    SQLITE = "sqlite"
    FILE = "file"


class ExportField(str, Enum):
    """可导出字段"""
    USER_ID = "user_id"
    EXPORT_TIMESTAMP = "export_timestamp"
    PREFERENCES = "preferences"
    TAGS_AFFINITY = "tags_affinity"
    CONTENT_TYPE_AFFINITY = "content_type_affinity"
    CREATED_AT = "created_at"
    EMOTION_HISTORY = "emotion_history"
    INTERACTION_HISTORY = "interaction_history"
    PROFILE_METADATA = "profile_metadata"


@dataclass
class PrivacyPolicy:
    """隐私策略配置"""
    data_retention_days: int = 30
    encrypt_sensitive_data: bool = True
    anonymize_user_data: bool = False
    log_privacy_events: bool = True
    allow_data_export: bool = True
    allow_data_deletion: bool = True
    allow_key_rotation: bool = True
    
    max_emotion_history_export: int = 100
    max_interaction_history_export: int = 200
    
    event_log_max_entries: int = 10000
    event_log_rotation_days: int = 7
    
    export_fields: Set[str] = field(default_factory=lambda: {
        ExportField.USER_ID.value,
        ExportField.EXPORT_TIMESTAMP.value,
        ExportField.PREFERENCES.value,
        ExportField.TAGS_AFFINITY.value,
        ExportField.CONTENT_TYPE_AFFINITY.value,
        ExportField.CREATED_AT.value,
        ExportField.EMOTION_HISTORY.value,
        ExportField.INTERACTION_HISTORY.value,
    })
    
    def validate(self) -> bool:
        """验证策略配置"""
        if self.data_retention_days < 1:
            raise InvalidParameterError(
                "数据保留天数必须大于等于1", 
                parameter="data_retention_days"
            )
        if self.max_emotion_history_export < 0:
            raise InvalidParameterError(
                "导出的情绪历史数量不能为负数",
                parameter="max_emotion_history_export"
            )
        if self.max_interaction_history_export < 0:
            raise InvalidParameterError(
                "导出的交互历史数量不能为负数",
                parameter="max_interaction_history_export"
            )
        return True


class DataStore(ABC):
    """数据存储抽象基类"""
    
    @abstractmethod
    def get_keys(self) -> List[str]:
        """获取所有键"""
        pass
    
    @abstractmethod
    def get_value(self, key: str) -> Optional[Any]:
        """获取值"""
        pass
    
    @abstractmethod
    def delete_key(self, key: str) -> bool:
        """删除键"""
        pass
    
    @abstractmethod
    def get_created_at(self, value: Any) -> Optional[datetime]:
        """获取创建时间"""
        pass


class DictDataStore(DataStore):
    """字典数据存储"""
    
    def __init__(
        self, 
        data_store: Dict[str, Any],
        get_created_at_func: Optional[Callable[[Any], Optional[datetime]]] = None
    ):
        self._data_store = data_store
        self._get_created_at_func = get_created_at_func
    
    def get_keys(self) -> List[str]:
        return list(self._data_store.keys())
    
    def get_value(self, key: str) -> Optional[Any]:
        return self._data_store.get(key)
    
    def delete_key(self, key: str) -> bool:
        if key in self._data_store:
            del self._data_store[key]
            return True
        return False
    
    def get_created_at(self, value: Any) -> Optional[datetime]:
        if self._get_created_at_func:
            return self._get_created_at_func(value)
        
        if isinstance(value, dict):
            created_at = value.get("created_at")
            if created_at:
                if isinstance(created_at, str):
                    try:
                        return datetime.fromisoformat(created_at)
                    except (ValueError, TypeError):
                        pass
                elif isinstance(created_at, datetime):
                    return created_at
        return None


class SQLiteDataStore(DataStore):
    """SQLite数据存储"""
    
    def __init__(
        self,
        db_path: Union[str, Path],
        table_name: str = "user_data",
        id_column: str = "user_id",
        created_at_column: str = "created_at"
    ):
        self.db_path = Path(db_path)
        self.table_name = table_name
        self.id_column = id_column
        self.created_at_column = created_at_column
        
        self._validate_table()
    
    def _validate_table(self):
        """验证表结构"""
        if not self.db_path.exists():
            raise DataCleanupError(f"数据库文件不存在: {self.db_path}")
        
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    f"PRAGMA table_info({self.table_name})"
                )
                columns = cursor.fetchall()
                column_names = [col[1] for col in columns]
                
                if self.id_column not in column_names:
                    raise DataCleanupError(
                        f"表 '{self.table_name}' 缺少ID列: {self.id_column}"
                    )
        except sqlite3.Error as e:
            raise DataCleanupError(f"验证表结构失败: {e}") from e
    
    @contextmanager
    def _get_connection(self):
        """获取数据库连接"""
        conn = None
        try:
            conn = sqlite3.connect(self.db_path)
            conn.row_factory = sqlite3.Row
            yield conn
            conn.commit()
        except Exception:
            if conn:
                conn.rollback()
            raise
        finally:
            if conn:
                conn.close()
    
    def get_keys(self) -> List[str]:
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(f"SELECT {self.id_column} FROM {self.table_name}")
                return [row[0] for row in cursor.fetchall()]
        except sqlite3.Error as e:
            raise DataCleanupError(f"获取键列表失败: {e}") from e
    
    def get_value(self, key: str) -> Optional[Any]:
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    f"SELECT * FROM {self.table_name} WHERE {self.id_column} = ?",
                    (key,)
                )
                row = cursor.fetchone()
                if row:
                    return dict(row)
                return None
        except sqlite3.Error as e:
            raise DataCleanupError(f"获取值失败: {e}") from e
    
    def delete_key(self, key: str) -> bool:
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    f"DELETE FROM {self.table_name} WHERE {self.id_column} = ?",
                    (key,)
                )
                return cursor.rowcount > 0
        except sqlite3.Error as e:
            raise DataCleanupError(f"删除键失败: {e}") from e
    
    def get_created_at(self, value: Any) -> Optional[datetime]:
        if isinstance(value, dict):
            created_at = value.get(self.created_at_column)
            if created_at:
                if isinstance(created_at, str):
                    try:
                        return datetime.fromisoformat(created_at)
                    except (ValueError, TypeError):
                        try:
                            return datetime.strptime(created_at, "%Y-%m-%d %H:%M:%S")
                        except (ValueError, TypeError):
                            pass
                elif isinstance(created_at, datetime):
                    return created_at
        return None


class FileDataStore(DataStore):
    """文件数据存储"""
    
    def __init__(
        self,
        directory: Union[str, Path],
        file_pattern: str = "*.json",
        get_created_from_file: bool = True
    ):
        self.directory = Path(directory)
        self.file_pattern = file_pattern
        self.get_created_from_file = get_created_from_file
        
        if not self.directory.exists():
            raise DataCleanupError(f"目录不存在: {self.directory}")
        if not self.directory.is_dir():
            raise DataCleanupError(f"路径不是目录: {self.directory}")
    
    def get_keys(self) -> List[str]:
        try:
            files = list(self.directory.glob(self.file_pattern))
            return [str(f) for f in files]
        except Exception as e:
            raise DataCleanupError(f"获取文件列表失败: {e}") from e
    
    def get_value(self, key: str) -> Optional[Any]:
        file_path = Path(key)
        if not file_path.exists():
            return None
        
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logger.warning(f"读取文件 {key} 失败: {e}")
            return None
    
    def delete_key(self, key: str) -> bool:
        file_path = Path(key)
        if not file_path.exists():
            return False
        
        try:
            if file_path.is_file():
                file_path.unlink()
            elif file_path.is_dir():
                shutil.rmtree(file_path)
            return True
        except Exception as e:
            raise DataCleanupError(f"删除文件 {key} 失败: {e}") from e
    
    def get_created_at(self, value: Any) -> Optional[datetime]:
        if self.get_created_from_file:
            if isinstance(value, dict) and "created_at" in value:
                created_at = value["created_at"]
                if isinstance(created_at, str):
                    try:
                        return datetime.fromisoformat(created_at)
                    except (ValueError, TypeError):
                        pass
                elif isinstance(created_at, datetime):
                    return created_at
        return None


class PrivacyManager:
    """
    隐私管理器
    
    提供以下功能:
    1. 数据加密/解密 (使用Fernet，移除重复编解码)
    2. 密钥管理 (环境变量、备份、恢复)
    3. 用户数据匿名化 (固定盐值保证唯一)
    4. 数据保留策略和清理 (支持多种存储)
    5. 数据导出 (可配置字段)
    6. 隐私事件持久化
    """
    
    DEFAULT_SALT = "eM0t10n_R3c0_2024_S3cur3_S4lt"
    KEY_ENV_VAR = "ENCRYPTION_KEY"
    KEY_PASSWORD_ENV_VAR = "ENCRYPTION_PASSWORD"
    SALT_ENV_VAR = "ANONYMIZATION_SALT"
    
    def __init__(self, settings: Settings):
        """
        初始化隐私管理器
        
        Args:
            settings: 系统配置
        """
        if settings is None:
            raise InvalidParameterError("settings不能为None", parameter="settings")
        
        self.settings = settings
        self.policy = PrivacyPolicy(
            data_retention_days=settings.data_retention_days,
            encrypt_sensitive_data=settings.enable_encryption,
            anonymize_user_data=False,
            log_privacy_events=True,
            allow_data_export=True,
            allow_data_deletion=True
        )
        
        try:
            self.policy.validate()
        except InvalidParameterError as e:
            logger.warning(f"隐私策略验证警告: {e}")
        
        self._cipher: Optional[Fernet] = None
        self._key_file: Optional[Path] = None
        self._key_backup_dir: Optional[Path] = None
        
        self._anonymization_salt: str = self._get_anonymization_salt()
        
        self._event_log: List[Dict[str, Any]] = []
        self._event_log_file: Optional[Path] = None
        self._last_rotation: datetime = datetime.now()
        
        self._initialize()
        
        logger.info(f"隐私管理器初始化完成，加密可用: {self.is_encryption_available()}")
    
    def _get_anonymization_salt(self) -> str:
        """获取匿名化盐值"""
        env_salt = os.getenv(self.SALT_ENV_VAR)
        if env_salt:
            logger.info("从环境变量加载匿名化盐值")
            return env_salt
        
        salt_file = self.settings.data_dir / ".anonymization_salt"
        
        if salt_file.exists():
            try:
                with open(salt_file, "r", encoding="utf-8") as f:
                    salt = f.read().strip()
                    logger.info("从文件加载匿名化盐值")
                    return salt
            except Exception as e:
                logger.warning(f"读取盐值文件失败，使用默认盐值: {e}")
        
        salt = self.DEFAULT_SALT
        
        try:
            self.settings.data_dir.mkdir(parents=True, exist_ok=True)
            with open(salt_file, "w", encoding="utf-8") as f:
                f.write(salt)
            logger.info("已保存匿名化盐值到文件")
        except Exception as e:
            logger.warning(f"保存盐值文件失败: {e}")
        
        return salt
    
    def _initialize(self):
        """初始化隐私管理器"""
        self._key_file = self.settings.data_dir / ".encryption_key"
        self._key_backup_dir = self.settings.data_dir / "key_backups"
        self._key_backup_dir.mkdir(parents=True, exist_ok=True)
        
        self._event_log_file = self.settings.data_dir / "privacy_events.jsonl"
        
        self._load_existing_events()
        
        if CRYPTO_AVAILABLE:
            self._initialize_cipher()
    
    def _load_existing_events(self):
        """加载已存在的事件日志"""
        if self._event_log_file and self._event_log_file.exists():
            try:
                loaded_count = 0
                with open(self._event_log_file, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            try:
                                event = json.loads(line)
                                self._event_log.append(event)
                                loaded_count += 1
                            except json.JSONDecodeError:
                                continue
                
                if loaded_count > 0:
                    logger.info(f"已加载 {loaded_count} 条历史隐私事件")
                    
                    if len(self._event_log) > self.policy.event_log_max_entries:
                        self._event_log = self._event_log[-self.policy.event_log_max_entries:]
                        
            except Exception as e:
                logger.warning(f"加载历史事件日志失败: {e}")
    
    def _initialize_cipher(self):
        """初始化加密器"""
        try:
            key = self._get_encryption_key()
            
            if key:
                self._cipher = Fernet(key)
                logger.info("加密器初始化完成")
            else:
                logger.warning("无法获取加密密钥，加密功能暂不可用")
                
        except Exception as e:
            logger.error(f"加密器初始化失败: {e}")
            self._cipher = None
    
    def _get_encryption_key(self) -> Optional[bytes]:
        """
        获取加密密钥
        
        优先级:
        1. 环境变量 ENCRYPTION_KEY
        2. 从密码和盐值派生 (ENCRYPTION_PASSWORD)
        3. 从密钥文件加载
        4. 生成新密钥
        """
        env_key = os.getenv(self.KEY_ENV_VAR)
        if env_key:
            try:
                key = env_key.strip().encode()
                Fernet(key)
                logger.info("从环境变量加载加密密钥")
                return key
            except Exception as e:
                logger.warning(f"环境变量中的密钥无效: {e}")
        
        env_password = os.getenv(self.KEY_PASSWORD_ENV_VAR)
        if env_password:
            try:
                key = self._derive_key_from_password(env_password)
                logger.info("从环境变量密码派生加密密钥")
                return key
            except Exception as e:
                logger.warning(f"从密码派生密钥失败: {e}")
        
        if self._key_file and self._key_file.exists():
            try:
                with open(self._key_file, "rb") as f:
                    key = f.read()
                
                Fernet(key)
                logger.info(f"从密钥文件加载: {self._key_file}")
                return key
            except Exception as e:
                logger.warning(f"读取密钥文件失败: {e}")
                
                backup_key = self._try_restore_from_backup()
                if backup_key:
                    return backup_key
        
        key = Fernet.generate_key()
        logger.info("生成新的加密密钥")
        
        self._save_key(key)
        
        self._backup_key(key)
        
        return key
    
    def _derive_key_from_password(self, password: str) -> bytes:
        """
        从密码派生密钥
        
        Args:
            password: 密码
            
        Returns:
            派生的密钥
        """
        salt_file = self.settings.data_dir / ".key_salt"
        salt: bytes
        
        if salt_file.exists():
            with open(salt_file, "rb") as f:
                salt = f.read()
        else:
            salt = os.urandom(16)
            self.settings.data_dir.mkdir(parents=True, exist_ok=True)
            with open(salt_file, "wb") as f:
                f.write(salt)
        
        kdf = PBKDF2HMAC(
            algorithm=hashes.SHA256(),
            length=32,
            salt=salt,
            iterations=480000,
        )
        
        import base64
        key = base64.urlsafe_b64encode(kdf.derive(password.encode()))
        
        return key
    
    def _save_key(self, key: bytes):
        """保存密钥到文件"""
        if not self._key_file:
            return
        
        try:
            self.settings.data_dir.mkdir(parents=True, exist_ok=True)
            
            temp_file = self._key_file.with_suffix(".tmp")
            with open(temp_file, "wb") as f:
                f.write(key)
            
            if self._key_file.exists():
                old_backup = self._key_file.with_suffix(".old")
                shutil.copy2(self._key_file, old_backup)
            
            temp_file.replace(self._key_file)
            
            logger.info(f"密钥已保存到: {self._key_file}")
            
        except Exception as e:
            raise KeyManagementError(f"保存密钥失败: {e}") from e
    
    def _backup_key(self, key: bytes):
        """备份密钥"""
        if not self._key_backup_dir:
            return
        
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            backup_file = self._key_backup_dir / f"key_backup_{timestamp}.key"
            
            with open(backup_file, "wb") as f:
                f.write(key)
            
            self._rotate_backups()
            
            self._log_privacy_event(
                event_type=EventType.KEY_BACKUP,
                description=f"密钥已备份到: {backup_file.name}",
                affected_items=[str(backup_file)]
            )
            
            logger.info(f"密钥已备份到: {backup_file}")
            
        except Exception as e:
            logger.warning(f"密钥备份失败: {e}")
    
    def _rotate_backups(self):
        """轮换备份，保留最新的N个"""
        if not self._key_backup_dir:
            return
        
        try:
            backups = sorted(
                self._key_backup_dir.glob("key_backup_*.key"),
                key=lambda x: x.stat().st_mtime,
                reverse=True
            )
            
            max_backups = 5
            if len(backups) > max_backups:
                for old_backup in backups[max_backups:]:
                    old_backup.unlink()
                    logger.debug(f"已删除旧备份: {old_backup}")
                    
        except Exception as e:
            logger.warning(f"轮换备份失败: {e}")
    
    def _try_restore_from_backup(self) -> Optional[bytes]:
        """尝试从备份恢复密钥"""
        if not self._key_backup_dir:
            return None
        
        try:
            backups = sorted(
                self._key_backup_dir.glob("key_backup_*.key"),
                key=lambda x: x.stat().st_mtime,
                reverse=True
            )
            
            for backup in backups:
                try:
                    with open(backup, "rb") as f:
                        key = f.read()
                    
                    Fernet(key)
                    
                    self._log_privacy_event(
                        event_type=EventType.KEY_RESTORE,
                        description=f"从备份恢复密钥: {backup.name}",
                        affected_items=[str(backup)]
                    )
                    
                    logger.warning(f"从备份恢复密钥: {backup}")
                    self._save_key(key)
                    
                    return key
                except Exception as e:
                    logger.warning(f"尝试备份 {backup} 失败: {e}")
                    continue
                    
        except Exception as e:
            logger.warning(f"从备份恢复密钥失败: {e}")
        
        return None
    
    def is_encryption_available(self) -> bool:
        """检查加密功能是否可用"""
        return CRYPTO_AVAILABLE and self._cipher is not None
    
    def encrypt(self, data: str) -> str:
        """
        加密数据
        
        重要: Fernet的encrypt方法已经返回base64编码的bytes，
             不需要再次进行base64编解码，避免重复编码问题。
        
        Args:
            data: 要加密的字符串
            
        Returns:
            加密后的字符串 (Fernet格式的base64编码)
            
        Raises:
            EncryptionError: 加密失败时抛出
            InvalidParameterError: 参数无效时抛出
        """
        if data is None:
            raise InvalidParameterError("要加密的数据不能为None", parameter="data")
        
        if not isinstance(data, str):
            raise InvalidParameterError(
                f"要加密的数据必须是字符串，实际类型: {type(data)}",
                parameter="data"
            )
        
        if not self.is_encryption_available() or not self.policy.encrypt_sensitive_data:
            logger.debug("加密功能不可用或已禁用，返回原始数据")
            return data
        
        try:
            encrypted_bytes = self._cipher.encrypt(data.encode("utf-8"))
            
            encrypted_str = encrypted_bytes.decode("utf-8")
            
            self._log_privacy_event(
                event_type=EventType.DATA_ENCRYPT,
                description="数据加密操作",
                affected_items=[]
            )
            
            return encrypted_str
            
        except Exception as e:
            error_msg = f"加密失败: {str(e)}"
            logger.error(error_msg)
            raise EncryptionError(error_msg) from e
    
    def decrypt(self, encrypted_data: str) -> str:
        """
        解密数据
        
        重要: Fernet的decrypt方法直接接受base64编码的bytes，
             不需要先解码再编码，避免重复编解码问题。
        
        Args:
            encrypted_data: 加密后的字符串 (Fernet格式)
            
        Returns:
            解密后的字符串
            
        Raises:
            DecryptionError: 解密失败时抛出
            InvalidParameterError: 参数无效时抛出
        """
        if encrypted_data is None:
            raise InvalidParameterError("要解密的数据不能为None", parameter="encrypted_data")
        
        if not isinstance(encrypted_data, str):
            raise InvalidParameterError(
                f"要解密的数据必须是字符串，实际类型: {type(encrypted_data)}",
                parameter="encrypted_data"
            )
        
        if not self.is_encryption_available() or not self.policy.encrypt_sensitive_data:
            logger.debug("加密功能不可用或已禁用，返回原始数据")
            return encrypted_data
        
        try:
            encrypted_bytes = encrypted_data.encode("utf-8")
            
            decrypted_bytes = self._cipher.decrypt(encrypted_bytes)
            
            decrypted_str = decrypted_bytes.decode("utf-8")
            
            self._log_privacy_event(
                event_type=EventType.DATA_DECRYPT,
                description="数据解密操作",
                affected_items=[]
            )
            
            return decrypted_str
            
        except InvalidToken as e:
            error_msg = f"解密失败: 无效的加密令牌或密钥不匹配 - {str(e)}"
            logger.error(error_msg)
            raise DecryptionError(error_msg, error_code="DECRYPTION_INVALID_TOKEN") from e
        except Exception as e:
            error_msg = f"解密失败: {str(e)}"
            logger.error(error_msg)
            raise DecryptionError(error_msg) from e
    
    def anonymize_user_id(self, user_id: str) -> str:
        """
        匿名化用户ID
        
        使用固定盐值确保相同的用户ID始终生成相同的匿名ID，
        保证数据的一致性和可追溯性（但无法反向识别）。
        
        Args:
            user_id: 原始用户ID
            
        Returns:
            匿名化后的用户ID (十六进制哈希值，长度16字符)
            
        Raises:
            AnonymizationError: 匿名化失败时抛出
            InvalidParameterError: 参数无效时抛出
        """
        if user_id is None:
            raise InvalidParameterError("用户ID不能为None", parameter="user_id")
        
        if not isinstance(user_id, str):
            raise InvalidParameterError(
                f"用户ID必须是字符串，实际类型: {type(user_id)}",
                parameter="user_id"
            )
        
        user_id_stripped = user_id.strip()
        if not user_id_stripped:
            raise InvalidParameterError("用户ID不能为空字符串", parameter="user_id")
        
        if not self.policy.anonymize_user_data:
            return user_id_stripped
        
        try:
            combined = f"{user_id_stripped}_{self._anonymization_salt}"
            
            hash_object = hashlib.sha256(combined.encode("utf-8"))
            anonymized_id = hash_object.hexdigest()[:16]
            
            self._log_privacy_event(
                event_type=EventType.USER_ANONYMIZE,
                description=f"用户ID匿名化: {anonymized_id[:4]}...",
                affected_items=[anonymized_id[:8]]
            )
            
            return anonymized_id
            
        except Exception as e:
            error_msg = f"用户ID匿名化失败: {str(e)}"
            logger.error(error_msg)
            raise AnonymizationError(error_msg) from e
    
    def hash_sensitive_data(self, data: str, salt: str = None) -> str:
        """
        哈希敏感数据
        
        Args:
            data: 要哈希的数据
            salt: 盐值（可选，默认使用系统盐值）
            
        Returns:
            哈希值 (十六进制字符串)
            
        Raises:
            InvalidParameterError: 参数无效时抛出
        """
        if data is None:
            raise InvalidParameterError("要哈希的数据不能为None", parameter="data")
        
        if not isinstance(data, str):
            raise InvalidParameterError(
                f"要哈希的数据必须是字符串，实际类型: {type(data)}",
                parameter="data"
            )
        
        data_stripped = data.strip()
        
        actual_salt = salt if salt else self._anonymization_salt
        combined = f"{data_stripped}_{actual_salt}"
        
        return hashlib.sha256(combined.encode("utf-8")).hexdigest()
    
    def should_retain_data(self, created_at: Optional[datetime]) -> bool:
        """
        检查数据是否应该保留
        
        Args:
            created_at: 数据创建时间
            
        Returns:
            是否应该保留（未过期返回True，过期返回False）
            
        Raises:
            InvalidParameterError: 参数无效时抛出
        """
        if created_at is None:
            logger.warning("数据创建时间为None，默认保留")
            return True
        
        if not isinstance(created_at, datetime):
            raise InvalidParameterError(
                f"created_at必须是datetime类型，实际类型: {type(created_at)}",
                parameter="created_at"
            )
        
        cutoff_date = datetime.now() - timedelta(days=self.policy.data_retention_days)
        
        return created_at >= cutoff_date
    
    def clean_expired_data(
        self,
        data_store: Union[Dict[str, Any], DataStore],
        storage_type: StorageType = StorageType.DICT,
        get_created_at_func: Optional[Callable[[Any], Optional[datetime]]] = None,
        dry_run: bool = False
    ) -> Dict[str, Any]:
        """
        清理过期数据
        
        支持多种存储类型：
        - DICT: Python字典存储
        - SQLITE: SQLite数据库
        - FILE: 文件系统
        
        Args:
            data_store: 数据存储（字典或DataStore实例）
            storage_type: 存储类型
            get_created_at_func: 获取创建时间的函数（仅DICT类型使用）
            dry_run: 试运行模式，只检查不删除
            
        Returns:
            清理结果字典，包含:
            - total_count: 总数据数量
            - expired_count: 过期数据数量
            - cleaned_count: 实际清理数量
            - deleted_keys: 删除的键列表
            
        Raises:
            DataCleanupError: 清理失败时抛出
            InvalidParameterError: 参数无效时抛出
        """
        if data_store is None:
            raise InvalidParameterError("data_store不能为None", parameter="data_store")
        
        store: DataStore
        
        if isinstance(data_store, DataStore):
            store = data_store
        elif isinstance(data_store, dict):
            store = DictDataStore(data_store, get_created_at_func)
        else:
            raise InvalidParameterError(
                f"不支持的data_store类型: {type(data_store)}",
                parameter="data_store"
            )
        
        try:
            all_keys = store.get_keys()
            total_count = len(all_keys)
            
            expired_keys: List[str] = []
            deleted_keys: List[str] = []
            
            for key in all_keys:
                try:
                    value = store.get_value(key)
                    if value is None:
                        continue
                    
                    created_at = store.get_created_at(value)
                    
                    if not self.should_retain_data(created_at):
                        expired_keys.append(key)
                        
                        if not dry_run:
                            if store.delete_key(key):
                                deleted_keys.append(key)
                                
                except Exception as e:
                    logger.warning(f"处理键 {key} 时出错: {e}")
                    continue
            
            result = {
                "total_count": total_count,
                "expired_count": len(expired_keys),
                "cleaned_count": len(deleted_keys),
                "deleted_keys": deleted_keys,
                "expired_keys": expired_keys,
                "dry_run": dry_run
            }
            
            if not dry_run and deleted_keys:
                self._log_privacy_event(
                    event_type=EventType.DATA_CLEANUP,
                    description=f"数据清理完成，清理了 {len(deleted_keys)} 条过期数据",
                    affected_items=deleted_keys[:10]
                )
                
                logger.info(
                    f"数据清理完成: 总数={total_count}, "
                    f"过期={len(expired_keys)}, 已清理={len(deleted_keys)}"
                )
            
            return result
            
        except Exception as e:
            error_msg = f"数据清理失败: {str(e)}"
            logger.error(error_msg)
            raise DataCleanupError(error_msg) from e
    
    def clean_expired_files(
        self,
        directory: Union[str, Path],
        file_pattern: str = "*",
        dry_run: bool = False
    ) -> Dict[str, Any]:
        """
        清理过期文件
        
        基于文件的修改时间判断是否过期。
        
        Args:
            directory: 目录路径
            file_pattern: 文件匹配模式
            dry_run: 试运行模式
            
        Returns:
            清理结果字典
        """
        directory_path = Path(directory)
        
        if not directory_path.exists():
            raise InvalidParameterError(f"目录不存在: {directory}", parameter="directory")
        
        if not directory_path.is_dir():
            raise InvalidParameterError(f"路径不是目录: {directory}", parameter="directory")
        
        store = FileDataStore(directory_path, file_pattern, get_created_from_file=False)
        
        class MTimeDataStore(FileDataStore):
            def get_created_at(self, value: Any) -> Optional[datetime]:
                file_path = Path(value) if isinstance(value, str) else Path(str(value))
                if file_path.exists():
                    mtime = file_path.stat().st_mtime
                    return datetime.fromtimestamp(mtime)
                return None
        
        mtime_store = MTimeDataStore(directory_path, file_pattern)
        
        return self.clean_expired_data(
            data_store=mtime_store,
            storage_type=StorageType.FILE,
            dry_run=dry_run
        )
    
    def export_user_data(
        self,
        user_id: str,
        user_profile: Any,
        interaction_history: List[Dict],
        fields: Optional[Set[str]] = None,
        max_emotion_history: Optional[int] = None,
        max_interaction_history: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        导出用户数据
        
        支持配置要导出的字段，灵活控制导出内容。
        
        Args:
            user_id: 用户ID
            user_profile: 用户画像对象
            interaction_history: 交互历史列表
            fields: 要导出的字段集合（使用ExportField枚举值）
            max_emotion_history: 最大情绪历史数量
            max_interaction_history: 最大交互历史数量
            
        Returns:
            导出的数据字典
            
        Raises:
            DataExportError: 导出失败时抛出
            InvalidParameterError: 参数无效时抛出
            PermissionError: 导出功能被禁用时抛出
        """
        if user_id is None:
            raise InvalidParameterError("user_id不能为None", parameter="user_id")
        
        if not self.policy.allow_data_export:
            raise PermissionError("数据导出功能已被禁用")
        
        export_fields = fields if fields is not None else self.policy.export_fields
        
        max_emotion = (
            max_emotion_history 
            if max_emotion_history is not None 
            else self.policy.max_emotion_history_export
        )
        max_interaction = (
            max_interaction_history 
            if max_interaction_history is not None 
            else self.policy.max_interaction_history_export
        )
        
        try:
            export_data: Dict[str, Any] = {}
            
            if ExportField.EXPORT_TIMESTAMP.value in export_fields:
                export_data["export_timestamp"] = datetime.now().isoformat()
            
            if ExportField.USER_ID.value in export_fields:
                export_data["user_id"] = user_id
            
            if ExportField.CREATED_AT.value in export_fields:
                created_at = getattr(user_profile, 'created_at', None)
                if created_at:
                    if isinstance(created_at, datetime):
                        export_data["created_at"] = created_at.isoformat()
                    else:
                        export_data["created_at"] = str(created_at)
            
            profile_fields = {}
            
            if ExportField.PREFERENCES.value in export_fields:
                profile_fields["preferences"] = getattr(user_profile, 'preferences', {})
            
            if ExportField.TAGS_AFFINITY.value in export_fields:
                profile_fields["tags_affinity"] = getattr(user_profile, 'tags_affinity', {})
            
            if ExportField.CONTENT_TYPE_AFFINITY.value in export_fields:
                profile_fields["content_type_affinity"] = getattr(
                    user_profile, 'content_type_affinity', {}
                )
            
            if profile_fields:
                export_data["profile"] = profile_fields
            
            if ExportField.EMOTION_HISTORY.value in export_fields:
                emotion_history = getattr(user_profile, 'emotion_history', [])
                if max_emotion > 0:
                    emotion_history = emotion_history[-max_emotion:]
                export_data["emotion_history"] = emotion_history
            
            if ExportField.INTERACTION_HISTORY.value in export_fields:
                if max_interaction > 0:
                    interaction_history = interaction_history[-max_interaction:]
                export_data["interaction_history"] = interaction_history
            
            if ExportField.PROFILE_METADATA.value in export_fields:
                export_data["metadata"] = {
                    "export_version": "1.0",
                    "anonymized": self.policy.anonymize_user_data,
                    "fields_exported": list(export_fields)
                }
            
            self._log_privacy_event(
                event_type=EventType.DATA_EXPORT,
                description=f"用户 {user_id[:8]}... 请求导出数据",
                affected_items=[user_id[:8]]
            )
            
            logger.info(f"用户数据导出完成: user_id={user_id[:8]}...")
            
            return export_data
            
        except PermissionError:
            raise
        except Exception as e:
            error_msg = f"数据导出失败: {str(e)}"
            logger.error(error_msg)
            raise DataExportError(error_msg) from e
    
    def delete_user_data(
        self,
        user_id: str,
        user_profiles: Optional[Dict[str, Any]] = None,
        interactions_callback: Optional[Callable[[str], None]] = None,
        additional_stores: Optional[List[DataStore]] = None
    ) -> Dict[str, Any]:
        """
        删除用户数据
        
        支持从多个存储位置删除用户数据。
        
        Args:
            user_id: 用户ID
            user_profiles: 用户画像字典
            interactions_callback: 清理交互数据的回调函数
            additional_stores: 额外的数据存储列表
            
        Returns:
            删除结果字典，包含:
            - success: 是否成功
            - deleted_from: 删除的位置列表
            - message: 结果消息
            
        Raises:
            DataDeletionError: 删除失败时抛出
            InvalidParameterError: 参数无效时抛出
            PermissionError: 删除功能被禁用时抛出
        """
        if user_id is None:
            raise InvalidParameterError("user_id不能为None", parameter="user_id")
        
        if not self.policy.allow_data_deletion:
            raise PermissionError("数据删除功能已被禁用")
        
        deleted_from: List[str] = []
        errors: List[str] = []
        
        try:
            if user_profiles is not None:
                if user_id in user_profiles:
                    del user_profiles[user_id]
                    deleted_from.append("user_profiles")
                    logger.debug(f"从user_profiles删除用户: {user_id}")
            
            if interactions_callback is not None:
                try:
                    interactions_callback(user_id)
                    deleted_from.append("interactions")
                    logger.debug(f"从interactions删除用户: {user_id}")
                except Exception as e:
                    errors.append(f"interactions_callback失败: {e}")
                    logger.warning(f"调用interactions_callback失败: {e}")
            
            if additional_stores:
                for i, store in enumerate(additional_stores):
                    try:
                        if store.delete_key(user_id):
                            deleted_from.append(f"additional_store_{i}")
                            logger.debug(f"从additional_store_{i}删除用户: {user_id}")
                    except Exception as e:
                        errors.append(f"additional_store_{i}失败: {e}")
                        logger.warning(f"从additional_store_{i}删除失败: {e}")
            
            self._log_privacy_event(
                event_type=EventType.DATA_DELETION,
                description=f"用户 {user_id[:8]}... 数据已删除，位置: {deleted_from}",
                affected_items=[user_id[:8]] + deleted_from
            )
            
            result = {
                "success": len(deleted_from) > 0 or len(errors) == 0,
                "deleted_from": deleted_from,
                "errors": errors,
                "message": f"已从 {len(deleted_from)} 个位置删除数据"
            }
            
            logger.info(
                f"用户数据删除完成: user_id={user_id[:8]}..., "
                f"删除位置数={len(deleted_from)}, 错误数={len(errors)}"
            )
            
            return result
            
        except PermissionError:
            raise
        except Exception as e:
            error_msg = f"数据删除失败: {str(e)}"
            logger.error(error_msg)
            raise DataDeletionError(error_msg) from e
    
    def _log_privacy_event(
        self,
        event_type: Union[EventType, str],
        description: str,
        affected_items: Optional[List[str]] = None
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
        
        event_type_str = (
            event_type.value 
            if isinstance(event_type, EventType) 
            else str(event_type)
        )
        
        event = {
            "id": str(uuid.uuid4()),
            "timestamp": datetime.now().isoformat(),
            "event_type": event_type_str,
            "description": description,
            "affected_items": affected_items or []
        }
        
        self._event_log.append(event)
        
        if len(self._event_log) > self.policy.event_log_max_entries:
            self._event_log = self._event_log[-self.policy.event_log_max_entries:]
        
        self._persist_event(event)
        
        logger.info(f"隐私事件 [{event_type_str}]: {description}")
    
    def _persist_event(self, event: Dict[str, Any]):
        """
        持久化事件到文件
        
        Args:
            event: 事件字典
        """
        if not self._event_log_file:
            return
        
        try:
            self._check_rotation()
            
            with open(self._event_log_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(event, ensure_ascii=False) + "\n")
                
        except Exception as e:
            logger.warning(f"持久化隐私事件失败: {e}")
    
    def _check_rotation(self):
        """检查是否需要轮转日志"""
        if not self._event_log_file or not self._event_log_file.exists():
            return
        
        try:
            rotation_threshold = timedelta(days=self.policy.event_log_rotation_days)
            time_since_last_rotation = datetime.now() - self._last_rotation
            
            if time_since_last_rotation >= rotation_threshold:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                rotated_file = self._event_log_file.with_name(
                    f"privacy_events_{timestamp}.jsonl"
                )
                
                shutil.copy2(self._event_log_file, rotated_file)
                
                with open(self._event_log_file, "w", encoding="utf-8") as f:
                    pass
                
                self._last_rotation = datetime.now()
                
                logger.info(f"隐私事件日志已轮转: {rotated_file}")
                
                self._rotate_old_logs()
                
        except Exception as e:
            logger.warning(f"日志轮转检查失败: {e}")
    
    def _rotate_old_logs(self):
        """轮换旧日志文件，保留最新的N个"""
        if not self._event_log_file:
            return
        
        try:
            log_dir = self._event_log_file.parent
            log_files = sorted(
                log_dir.glob("privacy_events_*.jsonl"),
                key=lambda x: x.stat().st_mtime,
                reverse=True
            )
            
            max_rotated_logs = 10
            if len(log_files) > max_rotated_logs:
                for old_log in log_files[max_rotated_logs:]:
                    old_log.unlink()
                    logger.debug(f"已删除旧日志: {old_log}")
                    
        except Exception as e:
            logger.warning(f"旧日志轮转失败: {e}")
    
    def get_privacy_stats(self) -> Dict[str, Any]:
        """
        获取隐私统计信息
        
        Returns:
            统计信息字典
        """
        event_counts: Dict[str, int] = {}
        for event in self._event_log:
            event_type = event.get("event_type", "unknown")
            event_counts[event_type] = event_counts.get(event_type, 0) + 1
        
        return {
            "policy": {
                "data_retention_days": self.policy.data_retention_days,
                "encrypt_sensitive_data": self.policy.encrypt_sensitive_data,
                "anonymize_user_data": self.policy.anonymize_user_data,
                "allow_data_export": self.policy.allow_data_export,
                "allow_data_deletion": self.policy.allow_data_deletion,
                "export_fields": list(self.policy.export_fields)
            },
            "crypto": {
                "library_available": CRYPTO_AVAILABLE,
                "cipher_initialized": self._cipher is not None,
                "encryption_enabled": self.policy.encrypt_sensitive_data
            },
            "events": {
                "total_logged": len(self._event_log),
                "by_type": event_counts,
                "max_entries": self.policy.event_log_max_entries
            }
        }
    
    def rotate_key(self) -> Dict[str, Any]:
        """
        轮换加密密钥
        
        生成新密钥并备份旧密钥。
        注意：已用旧密钥加密的数据需要重新加密。
        
        Returns:
            轮换结果字典
        """
        if not self.policy.allow_key_rotation:
            raise KeyManagementError("密钥轮换功能已被禁用")
        
        if not CRYPTO_AVAILABLE:
            raise KeyManagementError("cryptography库不可用，无法轮换密钥")
        
        try:
            if self._cipher and self._key_file and self._key_file.exists():
                with open(self._key_file, "rb") as f:
                    old_key = f.read()
                
                self._backup_key(old_key)
            
            new_key = Fernet.generate_key()
            
            self._save_key(new_key)
            
            self._cipher = Fernet(new_key)
            
            self._log_privacy_event(
                event_type=EventType.KEY_ROTATE,
                description="加密密钥已轮换",
                affected_items=[]
            )
            
            logger.warning("密钥已轮换。注意：已用旧密钥加密的数据需要重新加密才能使用新密钥解密。")
            
            return {
                "success": True,
                "message": "密钥轮换成功。请重新加密所有使用旧密钥加密的数据。",
                "backup_created": True
            }
            
        except Exception as e:
            error_msg = f"密钥轮换失败: {str(e)}"
            logger.error(error_msg)
            raise KeyManagementError(error_msg) from e
    
    def save_encrypted_data(
        self,
        data: Dict[str, Any],
        file_path: Path
    ) -> None:
        """
        保存加密数据到文件
        
        Args:
            data: 要保存的数据
            file_path: 文件路径
            
        Raises:
            EncryptionError: 加密或保存失败时抛出
            InvalidParameterError: 参数无效时抛出
        """
        if data is None:
            raise InvalidParameterError("要保存的数据不能为None", parameter="data")
        
        if file_path is None:
            raise InvalidParameterError("文件路径不能为None", parameter="file_path")
        
        try:
            json_str = json.dumps(data, ensure_ascii=False, default=str)
            
            if self.is_encryption_available() and self.policy.encrypt_sensitive_data:
                encrypted_str = self.encrypt(json_str)
                
                with open(file_path, "w", encoding="utf-8") as f:
                    f.write(encrypted_str)
            else:
                with open(file_path, "w", encoding="utf-8") as f:
                    f.write(json_str)
            
            logger.debug(f"数据已保存到: {file_path}")
            
        except Exception as e:
            error_msg = f"保存加密数据失败: {str(e)}"
            logger.error(error_msg)
            raise EncryptionError(error_msg) from e
    
    def load_encrypted_data(self, file_path: Path) -> Dict[str, Any]:
        """
        从文件加载加密数据
        
        Args:
            file_path: 文件路径
            
        Returns:
            解密后的数据字典
            
        Raises:
            DecryptionError: 解密或加载失败时抛出
            InvalidParameterError: 参数无效时抛出
        """
        if file_path is None:
            raise InvalidParameterError("文件路径不能为None", parameter="file_path")
        
        if not file_path.exists():
            raise InvalidParameterError(f"文件不存在: {file_path}", parameter="file_path")
        
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()
            
            if self.is_encryption_available() and self.policy.encrypt_sensitive_data:
                try:
                    decrypted_str = self.decrypt(content)
                    return json.loads(decrypted_str)
                except DecryptionError:
                    logger.warning(f"文件 {file_path} 解密失败，尝试作为明文读取")
            
            return json.loads(content)
            
        except json.JSONDecodeError as e:
            error_msg = f"文件 {file_path} JSON解析失败: {str(e)}"
            logger.error(error_msg)
            raise DecryptionError(error_msg) from e
        except Exception as e:
            error_msg = f"加载加密数据失败: {str(e)}"
            logger.error(error_msg)
            raise DecryptionError(error_msg) from e
