"""
语音情绪识别模块
===============
使用LSTM和音频特征提取技术实现语音情绪识别
支持多种音频格式，提取MFCC、梅尔频谱等特征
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

try:
    import librosa
    import librosa.display
    LIBROSA_AVAILABLE = True
except ImportError:
    LIBROSA_AVAILABLE = False
    logger.warning("librosa未安装，语音特征提取功能将受限")

try:
    import soundfile as sf
    SOUNDFILE_AVAILABLE = True
except ImportError:
    SOUNDFILE_AVAILABLE = False

from app.config import Settings


@dataclass
class VoiceEmotionResult:
    """语音情绪识别结果"""
    emotion: str
    emotion_cn: str
    confidence: float
    probabilities: Dict[str, float]
    audio_features: Dict[str, float]
    duration: float
    sample_rate: int
    model_used: str


class LSTMEmotionModel(nn.Module):
    """
    LSTM语音情绪识别模型
    
    架构:
    - LSTM层: 用于捕获时序依赖
    - 全连接层: 用于分类
    - Dropout: 防止过拟合
    """
    
    def __init__(
        self,
        input_size: int = 40,
        hidden_size: int = 128,
        num_layers: int = 2,
        num_classes: int = 7,
        dropout: float = 0.5
    ):
        super(LSTMEmotionModel, self).__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=True
        )
        
        self.layer_norm = nn.LayerNorm(hidden_size * 2)
        
        self.fc1 = nn.Linear(hidden_size * 2, 64)
        self.fc2 = nn.Linear(64, num_classes)
        
        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU()
        
    def forward(self, x):
        h0 = torch.zeros(
            self.num_layers * 2, 
            x.size(0), 
            self.hidden_size
        ).to(x.device)
        c0 = torch.zeros(
            self.num_layers * 2, 
            x.size(0), 
            self.hidden_size
        ).to(x.device)
        
        out, _ = self.lstm(x, (h0, c0))
        
        out = out[:, -1, :]
        
        out = self.layer_norm(out)
        out = self.dropout(out)
        out = self.relu(self.fc1(out))
        out = self.dropout(out)
        out = self.fc2(out)
        
        return out


class VoiceEmotionRecognizer:
    """
    语音情绪识别器
    
    使用LSTM网络和音频特征提取技术
    支持提取MFCC、梅尔频谱、chroma等特征
    """
    
    EMOTION_LABELS = [
        'neutral', 'happy', 'sad', 'angry', 
        'fearful', 'disgusted', 'surprised'
    ]
    
    def __init__(self, settings: Settings):
        """
        初始化语音情绪识别器
        
        Args:
            settings: 系统配置
        """
        self.settings = settings
        self.device = self._get_device()
        self.lstm_model: Optional[LSTMEmotionModel] = None
        self._is_loaded = False
        self.sample_rate = settings.voice_sample_rate
        self.duration = settings.voice_duration
        self.n_mfcc = settings.voice_n_mfcc
        self.n_mels = settings.voice_n_mels
        
    def _get_device(self) -> torch.device:
        """获取计算设备"""
        if self.settings.use_gpu and torch.cuda.is_available():
            logger.info("使用GPU进行语音情绪识别")
            return torch.device("cuda")
        else:
            logger.info("使用CPU进行语音情绪识别")
            return torch.device("cpu")
    
    def load_model(self):
        """
        加载LSTM语音情绪识别模型
        """
        if self._is_loaded:
            logger.debug("模型已加载，跳过加载步骤")
            return
        
        logger.info("正在加载语音情绪识别模型...")
        
        try:
            self.lstm_model = LSTMEmotionModel(
                input_size=self.n_mfcc,
                hidden_size=128,
                num_layers=2,
                num_classes=len(self.settings.emotion_classes)
            )
            
            self.lstm_model = self.lstm_model.to(self.device)
            self.lstm_model.eval()
            
            model_path = self.settings.model_dir / "voice_emotion_lstm.pth"
            if model_path.exists():
                self.lstm_model.load_state_dict(torch.load(model_path, map_location=self.device))
                logger.info("预训练LSTM语音模型加载完成")
            else:
                logger.warning(f"预训练模型不存在: {model_path}，将使用默认权重")
                
        except Exception as e:
            logger.error(f"加载LSTM模型失败: {e}")
            self.lstm_model = None
        
        self._is_loaded = True
        logger.success("语音情绪识别模型初始化完成")
    
    def load_audio(self, audio_path: Path) -> Tuple[np.ndarray, int]:
        """
        加载音频文件
        
        Args:
            audio_path: 音频文件路径
            
        Returns:
            音频信号数组和采样率
        """
        if LIBROSA_AVAILABLE:
            audio, sr = librosa.load(audio_path, sr=self.sample_rate, duration=self.duration)
            return audio, sr
        elif SOUNDFILE_AVAILABLE:
            audio, sr = sf.read(audio_path)
            if len(audio.shape) > 1:
                audio = np.mean(audio, axis=1)
            if sr != self.sample_rate:
                logger.warning(f"采样率不匹配，期望 {self.sample_rate}，实际 {sr}")
            return audio, sr
        else:
            raise RuntimeError("需要安装librosa或soundfile来处理音频文件")
    
    def extract_mfcc(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """
        提取MFCC特征
        
        Args:
            audio: 音频信号
            sr: 采样率
            
        Returns:
            MFCC特征数组
        """
        if not LIBROSA_AVAILABLE:
            return self._simple_mfcc(audio, sr)
        
        mfccs = librosa.feature.mfcc(
            y=audio, 
            sr=sr, 
            n_mfcc=self.n_mfcc,
            n_fft=2048,
            hop_length=512
        )
        
        delta_mfccs = librosa.feature.delta(mfccs)
        delta2_mfccs = librosa.feature.delta(mfccs, order=2)
        
        combined = np.concatenate([mfccs, delta_mfccs, delta2_mfccs], axis=0)
        
        return combined
    
    def _simple_mfcc(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """
        简单的MFCC特征提取（当librosa不可用时）
        
        Args:
            audio: 音频信号
            sr: 采样率
            
        Returns:
            简化的MFCC特征
        """
        frame_size = 0.025
        frame_stride = 0.01
        
        frame_length = int(round(frame_size * sr))
        frame_step = int(round(frame_stride * sr))
        
        signal_length = len(audio)
        num_frames = int(np.ceil(float(np.abs(signal_length - frame_length)) / frame_step))
        
        pad_signal_length = num_frames * frame_step + frame_length
        pad_audio = np.pad(audio, (0, pad_signal_length - signal_length))
        
        indices = np.tile(np.arange(0, frame_length), (num_frames, 1)) + \
                  np.tile(np.arange(0, num_frames * frame_step, frame_step), (frame_length, 1)).T
        
        frames = pad_audio[indices]
        
        features = []
        for frame in frames:
            frame_fft = np.abs(np.fft.rfft(frame, 512))
            features.append(frame_fft[:self.n_mfcc])
        
        return np.array(features).T
    
    def extract_audio_features(self, audio: np.ndarray, sr: int) -> Dict[str, float]:
        """
        提取音频声学特征
        
        Args:
            audio: 音频信号
            sr: 采样率
            
        Returns:
            特征字典
        """
        features = {}
        
        if LIBROSA_AVAILABLE:
            features["rms_mean"] = float(np.mean(librosa.feature.rms(y=audio)))
            features["rms_std"] = float(np.std(librosa.feature.rms(y=audio)))
            
            zcr = librosa.feature.zero_crossing_rate(audio)
            features["zcr_mean"] = float(np.mean(zcr))
            features["zcr_std"] = float(np.std(zcr))
            
            spectral_centroid = librosa.feature.spectral_centroid(y=audio, sr=sr)
            features["spectral_centroid_mean"] = float(np.mean(spectral_centroid))
            features["spectral_centroid_std"] = float(np.std(spectral_centroid))
            
            spectral_bandwidth = librosa.feature.spectral_bandwidth(y=audio, sr=sr)
            features["spectral_bandwidth_mean"] = float(np.mean(spectral_bandwidth))
            features["spectral_bandwidth_std"] = float(np.std(spectral_bandwidth))
            
            spectral_rolloff = librosa.feature.spectral_rolloff(y=audio, sr=sr)
            features["spectral_rolloff_mean"] = float(np.mean(spectral_rolloff))
            features["spectral_rolloff_std"] = float(np.std(spectral_rolloff))
            
            chroma = librosa.feature.chroma_stft(y=audio, sr=sr)
            features["chroma_mean"] = float(np.mean(chroma))
            features["chroma_std"] = float(np.std(chroma))
            
            mel_spec = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=self.n_mels)
            features["mel_mean"] = float(np.mean(mel_spec))
            features["mel_std"] = float(np.std(mel_spec))
        else:
            features["rms_mean"] = float(np.sqrt(np.mean(audio ** 2)))
            features["rms_std"] = float(np.std(audio))
            
            zcr = np.sum(np.abs(np.diff(np.sign(audio)))) / (2 * len(audio))
            features["zcr_mean"] = float(zcr)
            features["zcr_std"] = 0.0
            
            fft_vals = np.fft.rfft(audio)
            fft_freqs = np.fft.rfftfreq(len(audio), 1/sr)
            magnitude = np.abs(fft_vals)
            
            features["spectral_centroid_mean"] = float(np.sum(fft_freqs * magnitude) / np.sum(magnitude)) if np.sum(magnitude) > 0 else 0.0
            features["spectral_centroid_std"] = 0.0
        
        return features
    
    def _preprocess_for_lstm(self, features: np.ndarray, max_len: int = 100) -> torch.Tensor:
        """
        预处理特征用于LSTM输入
        
        Args:
            features: 特征数组 (n_mfcc, time_steps)
            max_len: 最大时间步长
            
        Returns:
            预处理后的张量 (1, time_steps, n_mfcc)
        """
        features = features.T
        
        if features.shape[0] > max_len:
            features = features[:max_len, :]
        elif features.shape[0] < max_len:
            padding = np.zeros((max_len - features.shape[0], features.shape[1]))
            features = np.concatenate([features, padding], axis=0)
        
        return torch.tensor(features, dtype=torch.float32).unsqueeze(0).to(self.device)
    
    def _predict_with_model(self, features: torch.Tensor) -> Dict[str, float]:
        """
        使用LSTM模型预测情绪
        
        Args:
            features: 预处理后的特征张量
            
        Returns:
            各情绪类别的概率分布
        """
        if self.lstm_model is None:
            return self._default_probabilities()
        
        with torch.no_grad():
            outputs = self.lstm_model(features)
            probabilities = F.softmax(outputs, dim=1)[0].cpu().numpy()
        
        result = {}
        for i, emotion in enumerate(self.EMOTION_LABELS):
            if emotion in self.settings.emotion_classes:
                result[emotion] = float(probabilities[i])
        
        return result
    
    def _default_probabilities(self) -> Dict[str, float]:
        """
        获取默认概率分布
        
        Returns:
            默认概率分布
        """
        base = 1.0 / len(self.settings.emotion_classes)
        return {emotion: base for emotion in self.settings.emotion_classes}
    
    def _simple_audio_heuristic(
        self, 
        audio_features: Dict[str, float],
        mfcc_features: np.ndarray
    ) -> Dict[str, float]:
        """
        简单的音频情绪启发式识别（备选方案）
        
        Args:
            audio_features: 音频特征
            mfcc_features: MFCC特征
            
        Returns:
            情绪概率分布
        """
        probabilities = {emotion: 0.0 for emotion in self.settings.emotion_classes}
        probabilities["neutral"] = 0.3
        
        rms_mean = audio_features.get("rms_mean", 0.0)
        zcr_mean = audio_features.get("zcr_mean", 0.0)
        spectral_centroid = audio_features.get("spectral_centroid_mean", 0.0)
        
        if rms_mean > 0.05:
            probabilities["happy"] += 0.15
            probabilities["angry"] += 0.1
        
        if zcr_mean > 0.1:
            probabilities["happy"] += 0.1
            probabilities["surprised"] += 0.1
            probabilities["fearful"] += 0.05
        
        if spectral_centroid > 2000:
            probabilities["happy"] += 0.1
            probabilities["surprised"] += 0.15
            probabilities["fearful"] += 0.1
        elif spectral_centroid < 1000:
            probabilities["sad"] += 0.15
            probabilities["angry"] += 0.05
        
        if mfcc_features is not None:
            mfcc_mean = np.mean(mfcc_features, axis=1)
            if mfcc_mean[0] < -20:
                probabilities["sad"] += 0.1
            elif mfcc_mean[0] > 0:
                probabilities["happy"] += 0.1
        
        total = sum(probabilities.values())
        if total > 0:
            probabilities = {k: v / total for k, v in probabilities.items()}
        
        return probabilities
    
    def predict(self, audio_path: Path) -> VoiceEmotionResult:
        """
        预测语音情绪
        
        Args:
            audio_path: 音频文件路径
            
        Returns:
            语音情绪识别结果
        """
        if not audio_path.exists():
            return VoiceEmotionResult(
                emotion="neutral",
                emotion_cn=self.settings.emotion_cn["neutral"],
                confidence=0.5,
                probabilities=self._default_probabilities(),
                audio_features={},
                duration=0.0,
                sample_rate=self.sample_rate,
                model_used="none"
            )
        
        try:
            audio, sr = self.load_audio(audio_path)
        except Exception as e:
            logger.error(f"加载音频失败: {e}")
            return VoiceEmotionResult(
                emotion="neutral",
                emotion_cn=self.settings.emotion_cn["neutral"],
                confidence=0.5,
                probabilities=self._default_probabilities(),
                audio_features={},
                duration=0.0,
                sample_rate=self.sample_rate,
                model_used="none"
            )
        
        duration = len(audio) / sr if sr > 0 else 0.0
        
        try:
            audio_features = self.extract_audio_features(audio, sr)
        except Exception as e:
            logger.warning(f"提取音频特征失败: {e}")
            audio_features = {}
        
        try:
            mfcc_features = self.extract_mfcc(audio, sr)
        except Exception as e:
            logger.warning(f"提取MFCC特征失败: {e}")
            mfcc_features = None
        
        model_used = "heuristic"
        probabilities = None
        
        if self.lstm_model is not None and mfcc_features is not None and self._is_loaded:
            try:
                lstm_input = self._preprocess_for_lstm(mfcc_features)
                probabilities = self._predict_with_model(lstm_input)
                model_used = "lstm"
            except Exception as e:
                logger.warning(f"LSTM推理失败，使用启发式方法: {e}")
                probabilities = self._simple_audio_heuristic(audio_features, mfcc_features)
        else:
            probabilities = self._simple_audio_heuristic(audio_features, mfcc_features)
        
        dominant_emotion = max(probabilities, key=probabilities.get)
        confidence = probabilities[dominant_emotion]
        
        return VoiceEmotionResult(
            emotion=dominant_emotion,
            emotion_cn=self.settings.emotion_cn[dominant_emotion],
            confidence=float(confidence),
            probabilities={k: float(v) for k, v in probabilities.items()},
            audio_features=audio_features,
            duration=float(duration),
            sample_rate=int(sr),
            model_used=model_used
        )
    
    async def predict_async(self, audio_path: Path) -> VoiceEmotionResult:
        """
        异步预测语音情绪
        
        Args:
            audio_path: 音频文件路径
            
        Returns:
            语音情绪识别结果
        """
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.predict, audio_path)
    
    def predict_from_array(
        self, 
        audio: np.ndarray, 
        sr: int
    ) -> VoiceEmotionResult:
        """
        从NumPy数组预测语音情绪
        
        Args:
            audio: 音频信号数组
            sr: 采样率
            
        Returns:
            语音情绪识别结果
        """
        duration = len(audio) / sr if sr > 0 else 0.0
        
        try:
            audio_features = self.extract_audio_features(audio, sr)
        except Exception:
            audio_features = {}
        
        try:
            mfcc_features = self.extract_mfcc(audio, sr)
        except Exception:
            mfcc_features = None
        
        model_used = "heuristic"
        
        if self.lstm_model is not None and mfcc_features is not None and self._is_loaded:
            try:
                lstm_input = self._preprocess_for_lstm(mfcc_features)
                probabilities = self._predict_with_model(lstm_input)
                model_used = "lstm"
            except Exception:
                probabilities = self._simple_audio_heuristic(audio_features, mfcc_features)
        else:
            probabilities = self._simple_audio_heuristic(audio_features, mfcc_features)
        
        dominant_emotion = max(probabilities, key=probabilities.get)
        
        return VoiceEmotionResult(
            emotion=dominant_emotion,
            emotion_cn=self.settings.emotion_cn[dominant_emotion],
            confidence=float(probabilities[dominant_emotion]),
            probabilities={k: float(v) for k, v in probabilities.items()},
            audio_features=audio_features,
            duration=float(duration),
            sample_rate=int(sr),
            model_used=model_used
        )
