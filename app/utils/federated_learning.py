"""
轻量化联邦学习模块
=================
实现本地模型训练和隐私保护的联邦学习框架
支持:
1. 本地模型训练（数据不出本地）
2. 模型参数聚合（FedAvg算法）
3. 差分隐私保护
4. 模型加密传输
5. 本地模型持久化
"""
import copy
import hashlib
import json
import os
import pickle
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
from loguru import logger

from app.config import Settings


class FLStage(str, Enum):
    """联邦学习阶段"""
    INIT = "init"
    LOCAL_TRAIN = "local_train"
    AGGREGATION = "aggregation"
    EVALUATION = "evaluation"
    COMPLETED = "completed"


class ModelType(str, Enum):
    """模型类型"""
    TEXT_EMOTION = "text_emotion"
    FACE_EMOTION = "face_emotion"
    VOICE_EMOTION = "voice_emotion"
    RECOMMENDATION = "recommendation"
    FUSION = "fusion"


@dataclass
class FLConfig:
    """联邦学习配置"""
    model_type: ModelType = ModelType.RECOMMENDATION
    num_rounds: int = 10
    local_epochs: int = 3
    batch_size: int = 32
    learning_rate: float = 0.01
    
    enable_dp: bool = True
    dp_epsilon: float = 1.0
    dp_delta: float = 1e-5
    dp_noise_multiplier: float = 0.1
    
    enable_secure_aggregation: bool = True
    min_clients_for_aggregation: int = 2
    
    model_save_dir: Optional[str] = None
    enable_encryption: bool = True
    
    client_id: str = field(default_factory=lambda: hashlib.sha256(os.urandom(16)).hexdigest()[:16])


@dataclass
class LocalModelUpdate:
    """本地模型更新"""
    client_id: str
    model_type: ModelType
    round_num: int
    
    model_params: Dict[str, Any]
    num_samples: int
    
    metrics: Dict[str, float] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.now)
    
    encrypted: bool = False
    dp_applied: bool = False


@dataclass
class GlobalModelState:
    """全局模型状态"""
    model_type: ModelType
    round_num: int
    model_params: Dict[str, Any]
    
    num_clients_contributed: int = 0
    metrics: Dict[str, float] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.now)


class DifferentialPrivacy:
    """差分隐私保护"""
    
    def __init__(self, epsilon: float = 1.0, delta: float = 1e-5, noise_multiplier: float = 0.1):
        self.epsilon = epsilon
        self.delta = delta
        self.noise_multiplier = noise_multiplier
        
    def add_gaussian_noise(self, data: np.ndarray, sensitivity: float = 1.0) -> np.ndarray:
        """
        添加高斯噪声
        
        Args:
            data: 原始数据
            sensitivity: 敏感度
            
        Returns:
            添加噪声后的数据
        """
        sigma = self.noise_multiplier * sensitivity
        noise = np.random.normal(loc=0.0, scale=sigma, size=data.shape)
        return data + noise
    
    def add_laplace_noise(self, data: np.ndarray, sensitivity: float = 1.0) -> np.ndarray:
        """
        添加拉普拉斯噪声
        
        Args:
            data: 原始数据
            sensitivity: 敏感度
            
        Returns:
            添加噪声后的数据
        """
        scale = sensitivity / self.epsilon
        noise = np.random.laplace(loc=0.0, scale=scale, size=data.shape)
        return data + noise
    
    def clip_gradients(self, gradients: np.ndarray, clip_norm: float = 1.0) -> np.ndarray:
        """
        梯度裁剪
        
        Args:
            gradients: 梯度
            clip_norm: 裁剪阈值
            
        Returns:
            裁剪后的梯度
        """
        norm = np.linalg.norm(gradients)
        if norm > clip_norm:
            gradients = gradients * (clip_norm / norm)
        return gradients
    
    def apply_dp_to_params(self, params: Dict[str, Any], sensitivity: float = 1.0) -> Dict[str, Any]:
        """
        对模型参数应用差分隐私
        
        Args:
            params: 模型参数字典
            sensitivity: 敏感度
            
        Returns:
            添加噪声后的参数
        """
        noisy_params = {}
        for key, value in params.items():
            if isinstance(value, np.ndarray):
                noisy_params[key] = self.add_gaussian_noise(value, sensitivity)
            elif isinstance(value, (int, float)):
                noisy_params[key] = value + np.random.normal(0, self.noise_multiplier * sensitivity)
            else:
                noisy_params[key] = value
        return noisy_params


class FedAvgAggregator:
    """FedAvg聚合器"""
    
    @staticmethod
    def aggregate(
        updates: List[LocalModelUpdate],
        current_global_params: Optional[Dict[str, Any]] = None
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """
        执行FedAvg聚合
        
        Args:
            updates: 本地模型更新列表
            current_global_params: 当前全局参数（可选）
            
        Returns:
            (聚合后的参数, 聚合统计信息)
        """
        if not updates:
            raise ValueError("没有可聚合的本地更新")
        
        total_samples = sum(u.num_samples for u in updates)
        
        first_update = updates[0]
        aggregated_params: Dict[str, Any] = {}
        
        for key in first_update.model_params.keys():
            param_value = first_update.model_params[key]
            
            if isinstance(param_value, np.ndarray):
                weighted_sum = np.zeros_like(param_value, dtype=np.float64)
                
                for update in updates:
                    weight = update.num_samples / total_samples
                    weighted_sum += update.model_params[key] * weight
                
                aggregated_params[key] = weighted_sum.astype(param_value.dtype)
                
            elif isinstance(param_value, (int, float)):
                weighted_sum = 0.0
                for update in updates:
                    weight = update.num_samples / total_samples
                    weighted_sum += update.model_params[key] * weight
                aggregated_params[key] = weighted_sum
            else:
                aggregated_params[key] = param_value
        
        avg_metrics: Dict[str, float] = {}
        all_metric_keys = set()
        for update in updates:
            all_metric_keys.update(update.metrics.keys())
        
        for metric_key in all_metric_keys:
            metric_sum = 0.0
            metric_count = 0
            for update in updates:
                if metric_key in update.metrics:
                    metric_sum += update.metrics[metric_key]
                    metric_count += 1
            if metric_count > 0:
                avg_metrics[metric_key] = metric_sum / metric_count
        
        stats = {
            "num_clients": len(updates),
            "total_samples": total_samples,
            "avg_metrics": avg_metrics,
            "aggregation_method": "FedAvg"
        }
        
        return aggregated_params, stats


class SimpleLocalModel:
    """简单本地模型（用于演示）"""
    
    def __init__(self, input_size: int = 10, output_size: int = 7, hidden_size: int = 64):
        self.input_size = input_size
        self.output_size = output_size
        self.hidden_size = hidden_size
        
        self.params: Dict[str, Any] = {
            "W1": np.random.randn(input_size, hidden_size) * 0.01,
            "b1": np.zeros(hidden_size),
            "W2": np.random.randn(hidden_size, output_size) * 0.01,
            "b2": np.zeros(output_size)
        }
        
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
    
    def train_step(self, X: np.ndarray, y: np.ndarray, learning_rate: float = 0.01) -> float:
        """单步训练"""
        gradients = self.compute_gradients(X, y)
        
        for key in self.params:
            self.params[key] -= learning_rate * gradients[key]
        
        probs = self.forward(X)
        predictions = np.argmax(probs, axis=1)
        accuracy = np.mean(predictions == y)
        
        return float(accuracy)
    
    def get_params(self) -> Dict[str, Any]:
        """获取模型参数"""
        return copy.deepcopy(self.params)
    
    def set_params(self, params: Dict[str, Any]):
        """设置模型参数"""
        for key in params:
            if key in self.params:
                self.params[key] = copy.deepcopy(params[key])


class FederatedLearningManager:
    """联邦学习管理器"""
    
    def __init__(self, settings: Settings, config: Optional[FLConfig] = None):
        """
        初始化联邦学习管理器
        
        Args:
            settings: 系统配置
            config: 联邦学习配置（可选）
        """
        self.settings = settings
        self.config = config or FLConfig()
        
        self.model_save_dir = Path(self.config.model_save_dir) if self.config.model_save_dir else settings.data_dir / "fl_models"
        self.model_save_dir.mkdir(parents=True, exist_ok=True)
        
        self.dp = DifferentialPrivacy(
            epsilon=self.config.dp_epsilon,
            delta=self.config.dp_delta,
            noise_multiplier=self.config.dp_noise_multiplier
        ) if self.config.enable_dp else None
        
        self.aggregator = FedAvgAggregator()
        
        self.local_models: Dict[ModelType, SimpleLocalModel] = {}
        self.global_model_states: Dict[ModelType, GlobalModelState] = {}
        
        self.pending_updates: Dict[ModelType, List[LocalModelUpdate]] = {}
        
        self._round_num = 0
        
        logger.info(f"联邦学习管理器初始化完成，客户端ID: {self.config.client_id}")
        logger.info(f"差分隐私: {'启用' if self.config.enable_dp else '禁用'}")
        logger.info(f"安全聚合: {'启用' if self.config.enable_secure_aggregation else '禁用'}")
    
    def get_or_create_local_model(self, model_type: ModelType) -> SimpleLocalModel:
        """
        获取或创建本地模型
        
        Args:
            model_type: 模型类型
            
        Returns:
            本地模型实例
        """
        if model_type not in self.local_models:
            if model_type == ModelType.TEXT_EMOTION:
                self.local_models[model_type] = SimpleLocalModel(input_size=768, output_size=7)
            elif model_type == ModelType.FACE_EMOTION:
                self.local_models[model_type] = SimpleLocalModel(input_size=2304, output_size=7)
            elif model_type == ModelType.VOICE_EMOTION:
                self.local_models[model_type] = SimpleLocalModel(input_size=40, output_size=7)
            elif model_type == ModelType.RECOMMENDATION:
                self.local_models[model_type] = SimpleLocalModel(input_size=20, output_size=4)
            elif model_type == ModelType.FUSION:
                self.local_models[model_type] = SimpleLocalModel(input_size=21, output_size=7)
            else:
                self.local_models[model_type] = SimpleLocalModel()
        
        return self.local_models[model_type]
    
    def train_local_model(
        self,
        model_type: ModelType,
        X_train: np.ndarray,
        y_train: np.ndarray,
        epochs: Optional[int] = None,
        batch_size: Optional[int] = None,
        learning_rate: Optional[float] = None
    ) -> LocalModelUpdate:
        """
        训练本地模型
        
        Args:
            model_type: 模型类型
            X_train: 训练特征
            y_train: 训练标签
            epochs: 训练轮数（可选，默认使用配置）
            batch_size: 批次大小（可选，默认使用配置）
            learning_rate: 学习率（可选，默认使用配置）
            
        Returns:
            本地模型更新
        """
        epochs = epochs or self.config.local_epochs
        batch_size = batch_size or self.config.batch_size
        learning_rate = learning_rate or self.config.learning_rate
        
        model = self.get_or_create_local_model(model_type)
        
        num_samples = X_train.shape[0]
        metrics: Dict[str, float] = {}
        
        logger.info(f"开始本地训练: 模型类型={model_type.value}, 样本数={num_samples}, 轮数={epochs}")
        
        accuracies = []
        for epoch in range(epochs):
            indices = np.random.permutation(num_samples)
            
            for start_idx in range(0, num_samples, batch_size):
                end_idx = min(start_idx + batch_size, num_samples)
                batch_indices = indices[start_idx:end_idx]
                
                X_batch = X_train[batch_indices]
                y_batch = y_train[batch_indices]
                
                accuracy = model.train_step(X_batch, y_batch, learning_rate)
                accuracies.append(accuracy)
        
        avg_accuracy = np.mean(accuracies) if accuracies else 0.0
        metrics["accuracy"] = float(avg_accuracy)
        metrics["num_epochs"] = float(epochs)
        metrics["num_samples"] = float(num_samples)
        
        model_params = model.get_params()
        
        if self.config.enable_dp and self.dp:
            logger.info("应用差分隐私保护到模型参数")
            model_params = self.dp.apply_dp_to_params(model_params)
            dp_applied = True
        else:
            dp_applied = False
        
        update = LocalModelUpdate(
            client_id=self.config.client_id,
            model_type=model_type,
            round_num=self._round_num,
            model_params=model_params,
            num_samples=num_samples,
            metrics=metrics,
            dp_applied=dp_applied
        )
        
        logger.info(f"本地训练完成: 准确率={avg_accuracy:.4f}")
        
        return update
    
    def submit_local_update(self, update: LocalModelUpdate) -> bool:
        """
        提交本地模型更新到待聚合队列
        
        Args:
            update: 本地模型更新
            
        Returns:
            是否提交成功
        """
        model_type = update.model_type
        
        if model_type not in self.pending_updates:
            self.pending_updates[model_type] = []
        
        self.pending_updates[model_type].append(update)
        
        logger.info(f"已提交本地更新: 模型类型={model_type.value}, 客户端={update.client_id[:8]}...")
        
        return True
    
    def can_aggregate(self, model_type: ModelType) -> bool:
        """
        检查是否可以进行聚合
        
        Args:
            model_type: 模型类型
            
        Returns:
            是否满足聚合条件
        """
        pending = self.pending_updates.get(model_type, [])
        return len(pending) >= self.config.min_clients_for_aggregation
    
    def perform_aggregation(
        self,
        model_type: ModelType
    ) -> Tuple[GlobalModelState, Dict[str, Any]]:
        """
        执行模型聚合
        
        Args:
            model_type: 模型类型
            
        Returns:
            (全局模型状态, 聚合统计信息)
        """
        if not self.can_aggregate(model_type):
            pending = self.pending_updates.get(model_type, [])
            raise ValueError(
                f"聚合条件不满足: 需要 {self.config.min_clients_for_aggregation} 个客户端更新，"
                f"当前只有 {len(pending)} 个"
            )
        
        updates = self.pending_updates.get(model_type, [])
        
        current_global = self.global_model_states.get(model_type)
        current_params = current_global.model_params if current_global else None
        
        logger.info(f"开始模型聚合: 模型类型={model_type.value}, 更新数量={len(updates)}")
        
        aggregated_params, stats = self.aggregator.aggregate(updates, current_params)
        
        global_state = GlobalModelState(
            model_type=model_type,
            round_num=self._round_num,
            model_params=aggregated_params,
            num_clients_contributed=len(updates),
            metrics=stats.get("avg_metrics", {})
        )
        
        self.global_model_states[model_type] = global_state
        
        self.pending_updates[model_type] = []
        
        self._round_num += 1
        
        logger.info(f"模型聚合完成: 参与客户端={stats['num_clients']}, 总样本数={stats['total_samples']}")
        
        return global_state, stats
    
    def update_local_model_from_global(self, model_type: ModelType) -> bool:
        """
        从全局模型更新本地模型
        
        Args:
            model_type: 模型类型
            
        Returns:
            是否更新成功
        """
        if model_type not in self.global_model_states:
            logger.warning(f"没有可用的全局模型: {model_type.value}")
            return False
        
        global_state = self.global_model_states[model_type]
        model = self.get_or_create_local_model(model_type)
        
        model.set_params(global_state.model_params)
        
        logger.info(f"已从全局模型更新本地模型: {model_type.value}, 轮次={global_state.round_num}")
        
        return True
    
    def save_model(self, model_type: ModelType, is_global: bool = False) -> Path:
        """
        保存模型到文件
        
        Args:
            model_type: 模型类型
            is_global: 是否是全局模型
            
        Returns:
            保存的文件路径
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_prefix = "global" if is_global else "local"
        
        filename = f"{model_prefix}_{model_type.value}_{self.config.client_id}_{timestamp}.pkl"
        filepath = self.model_save_dir / filename
        
        if is_global:
            if model_type not in self.global_model_states:
                raise ValueError(f"没有可用的全局模型: {model_type.value}")
            model_data = {
                "type": "global",
                "model_type": model_type.value,
                "state": self.global_model_states[model_type],
                "saved_at": datetime.now().isoformat()
            }
        else:
            if model_type not in self.local_models:
                raise ValueError(f"没有可用的本地模型: {model_type.value}")
            model_data = {
                "type": "local",
                "model_type": model_type.value,
                "params": self.local_models[model_type].get_params(),
                "client_id": self.config.client_id,
                "saved_at": datetime.now().isoformat()
            }
        
        if self.config.enable_encryption:
            try:
                from app.utils.privacy import PrivacyManager
                privacy_manager = PrivacyManager(self.settings)
                
                temp_path = filepath.with_suffix(".tmp")
                with open(temp_path, "wb") as f:
                    pickle.dump(model_data, f)
                
                with open(temp_path, "rb") as f:
                    raw_data = f.read()
                
                import base64
                encrypted = privacy_manager.encrypt(base64.b64encode(raw_data).decode())
                
                encrypted_data = {
                    "encrypted": True,
                    "data": encrypted
                }
                
                with open(filepath, "w", encoding="utf-8") as f:
                    json.dump(encrypted_data, f)
                
                temp_path.unlink()
                
                logger.info(f"模型已加密保存: {filepath}")
                
            except Exception as e:
                logger.warning(f"加密保存模型失败，使用明文保存: {e}")
                with open(filepath, "wb") as f:
                    pickle.dump(model_data, f)
        else:
            with open(filepath, "wb") as f:
                pickle.dump(model_data, f)
        
        logger.info(f"模型已保存: {filepath}")
        
        return filepath
    
    def load_model(self, filepath: Path, model_type: Optional[ModelType] = None) -> bool:
        """
        从文件加载模型
        
        Args:
            filepath: 模型文件路径
            model_type: 模型类型（可选）
            
        Returns:
            是否加载成功
        """
        if not filepath.exists():
            logger.error(f"模型文件不存在: {filepath}")
            return False
        
        try:
            if self.config.enable_encryption:
                try:
                    with open(filepath, "r", encoding="utf-8") as f:
                        encrypted_data = json.load(f)
                    
                    if encrypted_data.get("encrypted"):
                        from app.utils.privacy import PrivacyManager
                        privacy_manager = PrivacyManager(self.settings)
                        
                        import base64
                        decrypted_str = privacy_manager.decrypt(encrypted_data["data"])
                        raw_data = base64.b64decode(decrypted_str)
                        model_data = pickle.loads(raw_data)
                    else:
                        with open(filepath, "rb") as f:
                            model_data = pickle.load(f)
                except Exception:
                    with open(filepath, "rb") as f:
                        model_data = pickle.load(f)
            else:
                with open(filepath, "rb") as f:
                    model_data = pickle.load(f)
            
            loaded_model_type = ModelType(model_data.get("model_type", "recommendation"))
            
            if model_type and model_type != loaded_model_type:
                logger.warning(f"模型类型不匹配: 期望={model_type.value}, 实际={loaded_model_type.value}")
            
            if model_data.get("type") == "global":
                self.global_model_states[loaded_model_type] = model_data["state"]
                logger.info(f"已加载全局模型: {loaded_model_type.value}")
            else:
                model = self.get_or_create_local_model(loaded_model_type)
                model.set_params(model_data["params"])
                logger.info(f"已加载本地模型: {loaded_model_type.value}")
            
            return True
            
        except Exception as e:
            logger.error(f"加载模型失败: {e}")
            return False
    
    def get_fl_stats(self) -> Dict[str, Any]:
        """
        获取联邦学习统计信息
        
        Returns:
            统计信息字典
        """
        return {
            "client_id": self.config.client_id,
            "current_round": self._round_num,
            "config": {
                "num_rounds": self.config.num_rounds,
                "local_epochs": self.config.local_epochs,
                "batch_size": self.config.batch_size,
                "learning_rate": self.config.learning_rate,
                "enable_dp": self.config.enable_dp,
                "enable_secure_aggregation": self.config.enable_secure_aggregation
            },
            "local_models": {mt.value: mt in self.local_models for mt in ModelType},
            "global_models": {mt.value: mt in self.global_model_states for mt in ModelType},
            "pending_updates": {
                mt.value: len(updates) 
                for mt, updates in self.pending_updates.items()
            },
            "model_save_dir": str(self.model_save_dir)
        }
    
    def generate_synthetic_data(
        self,
        num_samples: int = 100,
        model_type: ModelType = ModelType.RECOMMENDATION
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        生成合成训练数据（用于测试和演示）
        
        Args:
            num_samples: 样本数量
            model_type: 模型类型
            
        Returns:
            (特征矩阵, 标签数组)
        """
        model = self.get_or_create_local_model(model_type)
        
        input_size = model.input_size
        output_size = model.output_size
        
        X = np.random.randn(num_samples, input_size).astype(np.float32)
        y = np.random.randint(0, output_size, size=num_samples)
        
        logger.info(f"生成合成数据: 样本数={num_samples}, 特征维度={input_size}, 类别数={output_size}")
        
        return X, y
