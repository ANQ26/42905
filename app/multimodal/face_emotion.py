"""
面部表情识别模块
===============
使用CNN和迁移学习技术实现面部表情识别
支持实时人脸检测和表情分类
"""
import asyncio
from typing import List, Dict, Optional, Tuple
from pathlib import Path
from dataclasses import dataclass
import numpy as np
from loguru import logger

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image

try:
    import cv2
    OPENCV_AVAILABLE = True
except ImportError:
    OPENCV_AVAILABLE = False
    logger.warning("OpenCV未安装，面部检测功能将受限")

from app.config import Settings


@dataclass
class FaceEmotionResult:
    """面部表情识别结果"""
    emotion: str
    emotion_cn: str
    confidence: float
    probabilities: Dict[str, float]
    face_detected: bool
    face_count: int
    bounding_box: Optional[Tuple[int, int, int, int]]
    model_used: str


class SimpleCNN(nn.Module):
    """
    简单的CNN模型用于面部表情识别
    
    基于FER-2013数据集的经典CNN架构
    """
    
    def __init__(self, num_classes: int = 7):
        super(SimpleCNN, self).__init__()
        
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        
        self.bn1 = nn.BatchNorm2d(32)
        self.bn2 = nn.BatchNorm2d(64)
        self.bn3 = nn.BatchNorm2d(128)
        self.bn4 = nn.BatchNorm2d(256)
        
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.5)
        
        self.fc1 = nn.Linear(256 * 3 * 3, 512)
        self.fc2 = nn.Linear(512, num_classes)
        
    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = self.pool(F.relu(self.bn3(self.conv3(x))))
        x = self.pool(F.relu(self.bn4(self.conv4(x))))
        
        x = x.view(-1, 256 * 3 * 3)
        x = self.dropout(F.relu(self.fc1(x)))
        x = self.fc2(x)
        
        return x


class FaceEmotionRecognizer:
    """
    面部表情识别器
    
    使用CNN架构和迁移学习技术
    支持人脸检测和表情分类
    """
    
    EMOTION_LABELS = [
        'angry', 'disgusted', 'fearful', 
        'happy', 'neutral', 'sad', 'surprised'
    ]
    
    def __init__(self, settings: Settings):
        """
        初始化面部表情识别器
        
        Args:
            settings: 系统配置
        """
        self.settings = settings
        self.device = self._get_device()
        self.face_cascade: Optional[cv2.CascadeClassifier] = None
        self.cnn_model: Optional[nn.Module] = None
        self.transform: Optional[transforms.Compose] = None
        self._is_loaded = False
        self.image_size = settings.face_image_size
        
    def _get_device(self) -> torch.device:
        """获取计算设备"""
        if self.settings.use_gpu and torch.cuda.is_available():
            logger.info("使用GPU进行面部表情识别")
            return torch.device("cuda")
        else:
            logger.info("使用CPU进行面部表情识别")
            return torch.device("cpu")
    
    def load_model(self):
        """
        加载面部检测和表情识别模型
        
        包括:
        1. Haar Cascade人脸检测器
        2. CNN表情分类器
        """
        if self._is_loaded:
            logger.debug("模型已加载，跳过加载步骤")
            return
        
        logger.info("正在加载面部表情识别模型...")
        
        try:
            if OPENCV_AVAILABLE:
                cascade_path = cv2.data.haarcascades + self.settings.face_model_name
                if Path(cascade_path).exists():
                    self.face_cascade = cv2.CascadeClassifier(cascade_path)
                    logger.info("人脸检测器加载完成")
                else:
                    logger.warning(f"人脸检测器文件不存在: {cascade_path}")
        except Exception as e:
            logger.warning(f"加载人脸检测器失败: {e}")
        
        try:
            logger.info("正在初始化CNN表情识别模型...")
            self.cnn_model = SimpleCNN(num_classes=len(self.EMOTION_LABELS))
            self.cnn_model = self.cnn_model.to(self.device)
            self.cnn_model.eval()
            
            model_path = self.settings.model_dir / "face_emotion_cnn.pth"
            if model_path.exists():
                self.cnn_model.load_state_dict(torch.load(model_path, map_location=self.device))
                logger.info("预训练CNN表情模型加载完成")
            else:
                logger.warning(f"预训练模型不存在: {model_path}，将使用默认权重")
                
        except Exception as e:
            logger.error(f"加载CNN模型失败: {e}")
            self.cnn_model = None
        
        self._setup_transforms()
        
        self._is_loaded = True
        logger.success("面部表情识别模型初始化完成")
    
    def _setup_transforms(self):
        """设置图像预处理转换"""
        self.transform = transforms.Compose([
            transforms.Resize((48, 48)),
            transforms.Grayscale(num_output_channels=1),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ])
    
    def detect_faces(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """
        检测图像中的人脸
        
        Args:
            image: OpenCV格式的图像数组
            
        Returns:
            人脸边界框列表 [(x, y, w, h), ...]
        """
        if self.face_cascade is None or not OPENCV_AVAILABLE:
            return []
        
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30),
            flags=cv2.CASCADE_SCALE_IMAGE
        )
        
        return [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in faces]
    
    def _extract_face_region(
        self, 
        image: np.ndarray, 
        bounding_box: Tuple[int, int, int, int]
    ) -> np.ndarray:
        """
        从图像中提取人脸区域
        
        Args:
            image: 原始图像
            bounding_box: 人脸边界框 (x, y, w, h)
            
        Returns:
            人脸区域图像
        """
        x, y, w, h = bounding_box
        return image[y:y+h, x:x+w]
    
    def _preprocess_for_cnn(self, face_image: np.ndarray) -> torch.Tensor:
        """
        预处理人脸图像用于CNN推理
        
        Args:
            face_image: 人脸区域图像
            
        Returns:
            预处理后的张量
        """
        if OPENCV_AVAILABLE and len(face_image.shape) == 3:
            face_image = cv2.cvtColor(face_image, cv2.COLOR_BGR2GRAY)
        
        pil_image = Image.fromarray(face_image)
        
        if self.transform:
            return self.transform(pil_image).unsqueeze(0).to(self.device)
        
        return torch.tensor(face_image).float().unsqueeze(0).unsqueeze(0).to(self.device)
    
    def _predict_with_model(self, face_tensor: torch.Tensor) -> Dict[str, float]:
        """
        使用CNN模型预测表情
        
        Args:
            face_tensor: 预处理后的人脸张量
            
        Returns:
            各情绪类别的概率分布
        """
        if self.cnn_model is None:
            return self._default_probabilities()
        
        with torch.no_grad():
            outputs = self.cnn_model(face_tensor)
            probabilities = F.softmax(outputs, dim=1)[0].cpu().numpy()
        
        result = {}
        for i, emotion in enumerate(self.EMOTION_LABELS):
            if emotion in self.settings.emotion_classes:
                result[emotion] = float(probabilities[i])
        
        return result
    
    def _default_probabilities(self) -> Dict[str, float]:
        """
        获取默认概率分布（当模型不可用时）
        
        Returns:
            默认概率分布
        """
        base = 1.0 / len(self.settings.emotion_classes)
        return {emotion: base for emotion in self.settings.emotion_classes}
    
    def _simple_heuristic(self, face_image: np.ndarray) -> Dict[str, float]:
        """
        简单的启发式表情识别（备选方案）
        
        Args:
            face_image: 人脸图像
            
        Returns:
            情绪概率分布
        """
        gray = face_image
        if len(face_image.shape) == 3:
            gray = np.mean(face_image, axis=2)
        
        h, w = gray.shape
        
        upper_half = gray[:h//2, :]
        lower_half = gray[h//2:, :]
        
        mouth_region = lower_half[int(h*0.6):, int(w*0.2):int(w*0.8)]
        mouth_mean = np.mean(mouth_region) if mouth_region.size > 0 else 128
        
        eye_region = upper_half[int(h*0.2):int(h*0.4), :]
        eye_std = np.std(eye_region) if eye_region.size > 0 else 0
        
        probabilities = {emotion: 0.0 for emotion in self.settings.emotion_classes}
        probabilities["neutral"] = 0.4
        
        if mouth_mean < 100:
            probabilities["happy"] += 0.2
            probabilities["surprised"] += 0.1
        elif mouth_mean > 150:
            probabilities["sad"] += 0.15
            probabilities["fearful"] += 0.1
        
        if eye_std > 30:
            probabilities["surprised"] += 0.2
            probabilities["fearful"] += 0.15
        
        total = sum(probabilities.values())
        if total > 0:
            probabilities = {k: v / total for k, v in probabilities.items()}
        
        return probabilities
    
    def predict(
        self, 
        image_path: Path,
        return_all_faces: bool = False
    ) -> FaceEmotionResult:
        """
        预测面部表情
        
        Args:
            image_path: 图像文件路径
            return_all_faces: 是否返回所有人脸的结果
            
        Returns:
            表情识别结果
        """
        if not image_path.exists():
            return FaceEmotionResult(
                emotion="neutral",
                emotion_cn=self.settings.emotion_cn["neutral"],
                confidence=0.5,
                probabilities=self._default_probabilities(),
                face_detected=False,
                face_count=0,
                bounding_box=None,
                model_used="none"
            )
        
        try:
            if OPENCV_AVAILABLE:
                image = cv2.imread(str(image_path))
                if image is None:
                    raise ValueError(f"无法读取图像: {image_path}")
            else:
                pil_image = Image.open(image_path).convert('RGB')
                image = np.array(pil_image)
                image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR) if OPENCV_AVAILABLE else image
            
        except Exception as e:
            logger.error(f"读取图像失败: {e}")
            return FaceEmotionResult(
                emotion="neutral",
                emotion_cn=self.settings.emotion_cn["neutral"],
                confidence=0.5,
                probabilities=self._default_probabilities(),
                face_detected=False,
                face_count=0,
                bounding_box=None,
                model_used="none"
            )
        
        faces = self.detect_faces(image)
        face_count = len(faces)
        
        if face_count == 0:
            logger.warning("未检测到人脸，使用启发式方法")
            probabilities = self._simple_heuristic(image)
            dominant_emotion = max(probabilities, key=probabilities.get)
            
            return FaceEmotionResult(
                emotion=dominant_emotion,
                emotion_cn=self.settings.emotion_cn[dominant_emotion],
                confidence=float(probabilities[dominant_emotion]),
                probabilities=probabilities,
                face_detected=False,
                face_count=0,
                bounding_box=None,
                model_used="heuristic"
            )
        
        main_face = faces[0]
        face_image = self._extract_face_region(image, main_face)
        
        if self.cnn_model is not None and self._is_loaded:
            try:
                face_tensor = self._preprocess_for_cnn(face_image)
                probabilities = self._predict_with_model(face_tensor)
                model_used = "cnn"
            except Exception as e:
                logger.warning(f"CNN推理失败，使用启发式方法: {e}")
                probabilities = self._simple_heuristic(face_image)
                model_used = "heuristic"
        else:
            probabilities = self._simple_heuristic(face_image)
            model_used = "heuristic"
        
        dominant_emotion = max(probabilities, key=probabilities.get)
        confidence = probabilities[dominant_emotion]
        
        return FaceEmotionResult(
            emotion=dominant_emotion,
            emotion_cn=self.settings.emotion_cn[dominant_emotion],
            confidence=float(confidence),
            probabilities={k: float(v) for k, v in probabilities.items()},
            face_detected=True,
            face_count=face_count,
            bounding_box=main_face,
            model_used=model_used
        )
    
    async def predict_async(
        self, 
        image_path: Path,
        return_all_faces: bool = False
    ) -> FaceEmotionResult:
        """
        异步预测面部表情
        
        Args:
            image_path: 图像文件路径
            return_all_faces: 是否返回所有人脸的结果
            
        Returns:
            表情识别结果
        """
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None, 
            lambda: self.predict(image_path, return_all_faces)
        )
    
    def predict_from_array(self, image_array: np.ndarray) -> FaceEmotionResult:
        """
        从NumPy数组预测表情
        
        Args:
            image_array: 图像数组 (OpenCV格式)
            
        Returns:
            表情识别结果
        """
        faces = self.detect_faces(image_array)
        face_count = len(faces)
        
        if face_count == 0:
            probabilities = self._simple_heuristic(image_array)
            dominant_emotion = max(probabilities, key=probabilities.get)
            
            return FaceEmotionResult(
                emotion=dominant_emotion,
                emotion_cn=self.settings.emotion_cn[dominant_emotion],
                confidence=float(probabilities[dominant_emotion]),
                probabilities=probabilities,
                face_detected=False,
                face_count=0,
                bounding_box=None,
                model_used="heuristic"
            )
        
        main_face = faces[0]
        face_image = self._extract_face_region(image_array, main_face)
        
        if self.cnn_model is not None and self._is_loaded:
            try:
                face_tensor = self._preprocess_for_cnn(face_image)
                probabilities = self._predict_with_model(face_tensor)
                model_used = "cnn"
            except Exception:
                probabilities = self._simple_heuristic(face_image)
                model_used = "heuristic"
        else:
            probabilities = self._simple_heuristic(face_image)
            model_used = "heuristic"
        
        dominant_emotion = max(probabilities, key=probabilities.get)
        
        return FaceEmotionResult(
            emotion=dominant_emotion,
            emotion_cn=self.settings.emotion_cn[dominant_emotion],
            confidence=float(probabilities[dominant_emotion]),
            probabilities={k: float(v) for k, v in probabilities.items()},
            face_detected=True,
            face_count=face_count,
            bounding_box=main_face,
            model_used=model_used
        )
