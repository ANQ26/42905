"""
数据管理模块
===========
提供数据导入导出、备份恢复等功能
"""
import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional
from loguru import logger

from app.config import Settings


class DataManager:
    """
    数据管理器
    
    提供以下功能:
    1. 数据备份
    2. 数据恢复
    3. 数据导入导出
    4. 数据清理
    """
    
    def __init__(self, settings: Settings):
        """
        初始化数据管理器
        
        Args:
            settings: 系统配置
        """
        self.settings = settings
        self.data_dir = settings.data_dir
        self.backup_dir = self.data_dir / "backups"
        self.backup_dir.mkdir(parents=True, exist_ok=True)
        
    def create_backup(self, backup_name: str = None) -> Path:
        """
        创建数据备份
        
        Args:
            backup_name: 备份名称（可选，默认为时间戳）
            
        Returns:
            备份文件路径
        """
        if not backup_name:
            backup_name = f"backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        backup_path = self.backup_dir / backup_name
        backup_path.mkdir(parents=True, exist_ok=True)
        
        files_to_backup = [
            "content_store.json",
            "user_profiles.json"
        ]
        
        backed_up = []
        for filename in files_to_backup:
            source = self.data_dir / filename
            if source.exists():
                dest = backup_path / filename
                shutil.copy2(source, dest)
                backed_up.append(filename)
                logger.info(f"已备份: {filename}")
        
        backup_info = {
            "backup_name": backup_name,
            "created_at": datetime.now().isoformat(),
            "files_backed_up": backed_up,
            "version": "1.0.0"
        }
        
        info_path = backup_path / "backup_info.json"
        with open(info_path, "w", encoding="utf-8") as f:
            json.dump(backup_info, f, ensure_ascii=False, indent=2)
        
        logger.success(f"备份创建完成: {backup_path}")
        return backup_path
    
    def list_backups(self) -> List[Dict[str, Any]]:
        """
        列出所有可用的备份
        
        Returns:
            备份信息列表
        """
        backups = []
        
        for backup_dir in sorted(self.backup_dir.iterdir(), reverse=True):
            if backup_dir.is_dir():
                info_path = backup_dir / "backup_info.json"
                if info_path.exists():
                    try:
                        with open(info_path, "r", encoding="utf-8") as f:
                            info = json.load(f)
                        backups.append({
                            "name": backup_dir.name,
                            "path": str(backup_dir),
                            "created_at": info.get("created_at"),
                            "files": info.get("files_backed_up", [])
                        })
                    except Exception as e:
                        logger.warning(f"读取备份信息失败: {e}")
        
        return backups
    
    def restore_backup(self, backup_name: str) -> bool:
        """
        从备份恢复数据
        
        Args:
            backup_name: 备份名称
            
        Returns:
            是否恢复成功
        """
        backup_path = self.backup_dir / backup_name
        
        if not backup_path.exists():
            logger.error(f"备份不存在: {backup_name}")
            return False
        
        info_path = backup_path / "backup_info.json"
        if not info_path.exists():
            logger.error(f"备份信息文件不存在")
            return False
        
        try:
            with open(info_path, "r", encoding="utf-8") as f:
                info = json.load(f)
            
            files_to_restore = info.get("files_backed_up", [])
            
            for filename in files_to_restore:
                source = backup_path / filename
                dest = self.data_dir / filename
                
                if dest.exists():
                    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                    backup_old = self.data_dir / f"{filename}.{timestamp}.old"
                    shutil.copy2(dest, backup_old)
                    logger.info(f"已备份现有文件: {backup_old}")
                
                shutil.copy2(source, dest)
                logger.info(f"已恢复: {filename}")
            
            logger.success(f"从备份 {backup_name} 恢复成功")
            return True
            
        except Exception as e:
            logger.error(f"恢复备份失败: {e}")
            return False
    
    def export_content_data(self, export_path: Path = None) -> Path:
        """
        导出内容数据
        
        Args:
            export_path: 导出路径（可选）
            
        Returns:
            导出文件路径
        """
        if export_path is None:
            export_path = self.data_dir / f"content_export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        
        content_file = self.data_dir / "content_store.json"
        
        if content_file.exists():
            shutil.copy2(content_file, export_path)
        else:
            with open(export_path, "w", encoding="utf-8") as f:
                json.dump({"contents": [], "exported_at": datetime.now().isoformat()}, f)
        
        logger.info(f"内容数据已导出到: {export_path}")
        return export_path
    
    def import_content_data(self, import_path: Path, merge: bool = True) -> bool:
        """
        导入内容数据
        
        Args:
            import_path: 导入文件路径
            merge: 是否与现有数据合并
            
        Returns:
            是否导入成功
        """
        if not import_path.exists():
            logger.error(f"导入文件不存在: {import_path}")
            return False
        
        try:
            with open(import_path, "r", encoding="utf-8") as f:
                import_data = json.load(f)
            
            if "contents" not in import_data:
                logger.error("无效的内容数据格式")
                return False
            
            content_file = self.data_dir / "content_store.json"
            
            if merge and content_file.exists():
                with open(content_file, "r", encoding="utf-8") as f:
                    existing = json.load(f)
                
                existing_ids = {c.get("id") for c in existing.get("contents", [])}
                new_contents = [
                    c for c in import_data["contents"]
                    if c.get("id") not in existing_ids
                ]
                
                existing.setdefault("contents", []).extend(new_contents)
                existing["imported_at"] = datetime.now().isoformat()
                
                with open(content_file, "w", encoding="utf-8") as f:
                    json.dump(existing, f, ensure_ascii=False, indent=2)
                
                logger.info(f"已合并导入 {len(new_contents)} 个新内容项")
            else:
                shutil.copy2(import_path, content_file)
                logger.info(f"已导入 {len(import_data.get('contents', []))} 个内容项")
            
            return True
            
        except Exception as e:
            logger.error(f"导入内容数据失败: {e}")
            return False
    
    def cleanup_old_backups(self, keep_count: int = 10) -> int:
        """
        清理旧备份
        
        Args:
            keep_count: 保留的最新备份数量
            
        Returns:
            删除的备份数量
        """
        backups = self.list_backups()
        
        if len(backups) <= keep_count:
            return 0
        
        to_delete = backups[keep_count:]
        deleted_count = 0
        
        for backup in to_delete:
            try:
                backup_path = Path(backup["path"])
                if backup_path.exists():
                    shutil.rmtree(backup_path)
                    deleted_count += 1
                    logger.info(f"已删除旧备份: {backup['name']}")
            except Exception as e:
                logger.warning(f"删除备份失败: {e}")
        
        return deleted_count
    
    def get_storage_info(self) -> Dict[str, Any]:
        """
        获取存储信息
        
        Returns:
            存储信息字典
        """
        total_size = 0
        file_count = 0
        
        if self.data_dir.exists():
            for item in self.data_dir.rglob("*"):
                if item.is_file():
                    total_size += item.stat().st_size
                    file_count += 1
        
        backup_count = len(list(self.backup_dir.iterdir())) if self.backup_dir.exists() else 0
        
        return {
            "data_directory": str(self.data_dir),
            "backup_directory": str(self.backup_dir),
            "total_size_bytes": total_size,
            "total_size_mb": round(total_size / (1024 * 1024), 2),
            "file_count": file_count,
            "backup_count": backup_count
        }
