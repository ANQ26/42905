"""
本地离线部署模块
===============
支持系统的本地离线部署能力
提供:
1. 离线模式检测和管理
2. 本地数据缓存策略
3. 离线功能配置
4. 网络状态监控
5. 离线/在线切换
"""
import json
import os
import shutil
import socket
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set

from loguru import logger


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


@dataclass
class CacheItem:
    """缓存项"""
    key: str
    data: Any
    created_at: datetime = field(default_factory=datetime.now)
    accessed_at: datetime = field(default_factory=datetime.now)
    ttl_seconds: Optional[int] = None
    size_bytes: int = 0
    
    def is_expired(self) -> bool:
        """检查是否过期"""
        if self.ttl_seconds is None:
            return False
        return datetime.now() - self.created_at > timedelta(seconds=self.ttl_seconds)
    
    def access(self):
        """标记访问时间"""
        self.accessed_at = datetime.now()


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
        """
        检查网络连接性
        
        Args:
            timeout: 超时时间（秒）
            
        Returns:
            是否有网络连接
        """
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
        """检查是否在线"""
        return self.get_status() == NetworkStatus.ONLINE
    
    def is_offline(self) -> bool:
        """检查是否离线"""
        return self.get_status() == NetworkStatus.OFFLINE
    
    def add_status_callback(self, callback: Callable[[NetworkStatus], None]):
        """添加状态变更回调"""
        self._callbacks.append(callback)
    
    def _notify_callbacks(self, status: NetworkStatus):
        """通知所有回调"""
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


class LocalCache:
    """本地缓存管理器"""
    
    def __init__(self, config: OfflineConfig):
        self.config = config
        self._cache: Dict[str, CacheItem] = {}
        self._lock = threading.RLock()
        
        self.cache_dir: Optional[Path] = None
        if config.data_dir:
            self.cache_dir = Path(config.data_dir) / "cache"
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        self._total_size_bytes = 0
    
    def _estimate_size(self, data: Any) -> int:
        """估算数据大小"""
        try:
            import pickle
            return len(pickle.dumps(data))
        except Exception:
            return len(str(data))
    
    def set(
        self,
        key: str,
        data: Any,
        ttl_seconds: Optional[int] = None
    ) -> bool:
        """
        设置缓存
        
        Args:
            key: 缓存键
            data: 缓存数据
            ttl_seconds: 过期时间（秒），None表示永不过期
            
        Returns:
            是否成功
        """
        if not self.config.enable_local_cache:
            return False
        
        with self._lock:
            if key in self._cache:
                old_item = self._cache[key]
                self._total_size_bytes -= old_item.size_bytes
            
            size_bytes = self._estimate_size(data)
            
            max_size_bytes = self.config.cache_max_size_mb * 1024 * 1024
            if self._total_size_bytes + size_bytes > max_size_bytes:
                self._evict_lru(needed_bytes=size_bytes)
            
            ttl = ttl_seconds if ttl_seconds is not None else self.config.cache_default_ttl_seconds
            
            item = CacheItem(
                key=key,
                data=data,
                ttl_seconds=ttl,
                size_bytes=size_bytes
            )
            
            self._cache[key] = item
            self._total_size_bytes += size_bytes
            
            logger.debug(f"缓存已设置: {key}, 大小={size_bytes}字节")
            
            return True
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        获取缓存
        
        Args:
            key: 缓存键
            default: 默认值
            
        Returns:
            缓存数据或默认值
        """
        if not self.config.enable_local_cache:
            return default
        
        with self._lock:
            if key not in self._cache:
                return default
            
            item = self._cache[key]
            
            if item.is_expired():
                del self._cache[key]
                self._total_size_bytes -= item.size_bytes
                logger.debug(f"缓存已过期: {key}")
                return default
            
            item.access()
            return item.data
    
    def delete(self, key: str) -> bool:
        """
        删除缓存
        
        Args:
            key: 缓存键
            
        Returns:
            是否成功删除
        """
        with self._lock:
            if key in self._cache:
                item = self._cache[key]
                self._total_size_bytes -= item.size_bytes
                del self._cache[key]
                logger.debug(f"缓存已删除: {key}")
                return True
            return False
    
    def clear(self):
        """清空所有缓存"""
        with self._lock:
            self._cache.clear()
            self._total_size_bytes = 0
            logger.info("缓存已清空")
    
    def _evict_lru(self, needed_bytes: int):
        """
        按LRU策略驱逐缓存
        
        Args:
            needed_bytes: 需要释放的字节数
        """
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
            logger.debug(f"缓存已驱逐: {item.key}")
    
    def get_stats(self) -> Dict[str, Any]:
        """
        获取缓存统计
        
        Returns:
            统计信息字典
        """
        with self._lock:
            expired_count = sum(1 for item in self._cache.values() if item.is_expired())
            
            return {
                "enabled": self.config.enable_local_cache,
                "total_items": len(self._cache),
                "expired_items": expired_count,
                "total_size_bytes": self._total_size_bytes,
                "total_size_mb": round(self._total_size_bytes / (1024 * 1024), 2),
                "max_size_mb": self.config.cache_max_size_mb,
                "cache_dir": str(self.cache_dir) if self.cache_dir else None
            }
    
    def save_to_disk(self, filepath: Optional[Path] = None) -> bool:
        """
        保存缓存到磁盘
        
        Args:
            filepath: 文件路径（可选）
            
        Returns:
            是否成功
        """
        if not self.cache_dir:
            return False
        
        try:
            import pickle
            
            filepath = filepath or self.cache_dir / "cache_data.pkl"
            
            with self._lock:
                cache_data = {
                    "version": "1.0",
                    "saved_at": datetime.now().isoformat(),
                    "items": {k: v for k, v in self._cache.items() if not v.is_expired()}
                }
                
                with open(filepath, "wb") as f:
                    pickle.dump(cache_data, f)
                
                logger.info(f"缓存已保存到磁盘: {filepath}")
                return True
                
        except Exception as e:
            logger.error(f"保存缓存到磁盘失败: {e}")
            return False
    
    def load_from_disk(self, filepath: Optional[Path] = None) -> bool:
        """
        从磁盘加载缓存
        
        Args:
            filepath: 文件路径（可选）
            
        Returns:
            是否成功
        """
        if not self.cache_dir:
            return False
        
        try:
            import pickle
            
            filepath = filepath or self.cache_dir / "cache_data.pkl"
            
            if not filepath.exists():
                return False
            
            with open(filepath, "rb") as f:
                cache_data = pickle.load(f)
            
            with self._lock:
                items = cache_data.get("items", {})
                loaded_count = 0
                
                for key, item in items.items():
                    if not item.is_expired():
                        self._cache[key] = item
                        self._total_size_bytes += item.size_bytes
                        loaded_count += 1
                
                logger.info(f"已从磁盘加载缓存: {loaded_count} 项")
                return True
                
        except Exception as e:
            logger.error(f"从磁盘加载缓存失败: {e}")
            return False


class OfflineDeploymentManager:
    """离线部署管理器"""
    
    def __init__(self, config: Optional[OfflineConfig] = None):
        """
        初始化离线部署管理器
        
        Args:
            config: 离线配置（可选）
        """
        self.config = config or OfflineConfig()
        
        self.network_monitor = NetworkMonitor(self.config)
        self.cache = LocalCache(self.config)
        
        self._offline_features: Set[str] = set()
        self._sync_pending: List[Dict[str, Any]] = []
        
        self._callbacks: Dict[str, List[Callable]] = {
            "online": [],
            "offline": [],
            "sync_complete": []
        }
        
        self._initialized = False
        
        logger.info(f"离线部署管理器初始化完成，模式: {self.config.mode.value}")
    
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
        """
        注册支持离线的功能
        
        Args:
            feature_name: 功能名称
        """
        self._offline_features.add(feature_name)
        logger.info(f"已注册离线功能: {feature_name}")
    
    def is_feature_available(self, feature_name: str) -> bool:
        """
        检查功能是否可用
        
        Args:
            feature_name: 功能名称
            
        Returns:
            是否可用
        """
        if feature_name in self._offline_features:
            return True
        
        return self.is_online()
    
    def is_online(self) -> bool:
        """检查是否在线"""
        return self.network_monitor.is_online()
    
    def is_offline(self) -> bool:
        """检查是否离线"""
        return self.network_monitor.is_offline()
    
    def get_network_status(self) -> NetworkStatus:
        """获取网络状态"""
        return self.network_monitor.get_status()
    
    def add_online_callback(self, callback: Callable):
        """添加上线回调"""
        self._callbacks["online"].append(callback)
    
    def add_offline_callback(self, callback: Callable):
        """添加离线回调"""
        self._callbacks["offline"].append(callback)
    
    def queue_sync_operation(self, operation: Dict[str, Any]):
        """
        队列同步操作
        
        Args:
            operation: 操作字典
        """
        self._sync_pending.append({
            **operation,
            "queued_at": datetime.now().isoformat()
        })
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
            except Exception as e:
                logger.error(f"同步操作失败: {e}")
                failed_count += 1
        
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
        """
        设置离线模式
        
        Args:
            mode: 离线模式
        """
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
    
    def get_stats(self) -> Dict[str, Any]:
        """
        获取离线系统统计
        
        Returns:
            统计信息字典
        """
        return {
            "mode": self.config.mode.value,
            "network_status": self.network_monitor.get_status().value,
            "is_online": self.is_online(),
            "is_offline": self.is_offline(),
            "offline_features": list(self._offline_features),
            "pending_sync_operations": len(self._sync_pending),
            "cache": self.cache.get_stats(),
            "config": {
                "enable_local_cache": self.config.enable_local_cache,
                "cache_max_size_mb": self.config.cache_max_size_mb,
                "enable_offline_models": self.config.enable_offline_models,
                "sync_on_reconnect": self.config.sync_on_reconnect
            }
        }
    
    def shutdown(self):
        """关闭离线系统"""
        self.network_monitor.stop_monitoring()
        
        if self.config.enable_local_cache:
            self.cache.save_to_disk()
        
        self._initialized = False
        logger.info("离线部署系统已关闭")
