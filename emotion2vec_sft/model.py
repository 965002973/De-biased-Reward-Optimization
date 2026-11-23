"""
emotion2vec 微调模型 - 7 分类 v2
相比 v1 的改动:
  - JSONAudioDataset 新增 augment 参数和数据增强逻辑
  - __getitem__ 加了多声道转单声道(防数据脏)
其他完全保持 v1 一致
"""
import json
import os
import torch
import torch.nn as nn
import torchaudio
from torch.utils.data import Dataset
from funasr import AutoModel


class CustomMLP(nn.Module):
    def __init__(self, input_dim=1024, hidden_dims=(512, 256), output_dim=7, dropout=0.3):
        super().__init__()
        layers = []
        in_d = input_dim
        for h in hidden_dims:
            layers.append(nn.Linear(in_d, h))
            layers.append(nn.GELU())
            layers.append(nn.Dropout(dropout))
            in_d = h
        layers.append(nn.Linear(in_d, output_dim))
        self.mlp = nn.Sequential(*layers)

    def forward(self, x):
        return self.mlp(x)


class Emotion2VecEnd2EndModel(nn.Module):
    def __init__(self, model_path, num_classes=7, freeze_backbone=False):
        super().__init__()
        self.freeze_backbone = freeze_backbone
        print(f"emotion2vec embedding dir: {model_path}")
        auto_model = AutoModel(model=model_path, disable_update=True)
        self.backbone = auto_model.model

        self.hidden_dim = 1024 if "large" in model_path.lower() else 768
        self.classifier = CustomMLP(
            input_dim=self.hidden_dim,
            hidden_dims=(512, 256),
            output_dim=num_classes,
            dropout=0.3,
        )
        self.toggle_backbone_gradients(self.freeze_backbone)

    def toggle_backbone_gradients(self, freeze):
        for param in self.backbone.parameters():
            param.requires_grad = not freeze
        status = "Freeze Backbone" if freeze else "Backbone + MLP"
        print(status)

    def masked_mean_pooling(self, feats, lengths):
        device = feats.device
        mask = (
            torch.arange(feats.size(1), device=device)
            .unsqueeze(0)
            < lengths.unsqueeze(1)
        )
        mask = mask.unsqueeze(-1)
        feats = feats * mask
        pooled = feats.sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        return pooled

    def forward(self, waveforms, lengths):
        if self.freeze_backbone:
            with torch.no_grad():
                outputs = self.backbone.extract_features(
                    source=waveforms,
                    padding_mask=None,
                )
        else:
            outputs = self.backbone.extract_features(
                source=waveforms,
                padding_mask=None,
            )
        feats = outputs["x"]
        padding_mask = outputs["padding_mask"]

        if padding_mask is not None:
            feat_lengths = (~padding_mask).sum(dim=1)
            feats = self.masked_mean_pooling(feats, feat_lengths)
        else:
            feats = feats.mean(dim=1)

        logits = self.classifier(feats)
        return logits


class JSONAudioDataset(Dataset):
    def __init__(self, json_path, target_sr=16000, augment=False):
        """
        Args:
            json_path: JSON 文件路径
            target_sr: 目标采样率
            augment: True=训练集启用增强,False=验证/测试集
        """
        self.target_sr = target_sr
        self.augment = augment
        self.json_dir = os.path.dirname(os.path.abspath(json_path))

        # 7 分类
        self.label_map = {
            "angry":     0,
            "disgusted": 1,
            "fearful":   2,
            "happy":     3,
            "neutral":   4,
            "sad":       5,
            "surprised": 6,
        }

        if not os.path.exists(json_path):
            raise FileNotFoundError(f"未找到指定的 JSON 文件: {json_path}")

        with open(json_path, 'r', encoding='utf-8') as f:
            self.data_samples = json.load(f)

    def __len__(self):
        return len(self.data_samples)

    def _apply_augment(self, waveform):
        """情感保留的轻量增强:随机增益 + 30% 概率轻噪声。不破坏情感线索。"""
        # 随机增益 ±3dB,模拟麦克风音量差异
        gain_db = float(torch.empty(1).uniform_(-3, 3))
        waveform = waveform * (10 ** (gain_db / 20))

        # 30% 概率加高 SNR 的轻噪声(不影响情感)
        if torch.rand(1).item() < 0.3:
            snr_db = float(torch.empty(1).uniform_(20, 30))
            sig_power = waveform.pow(2).mean().clamp(min=1e-10)
            noise_power = sig_power / (10 ** (snr_db / 10))
            noise = torch.randn_like(waveform) * noise_power.sqrt()
            waveform = waveform + noise

        return waveform

    def __getitem__(self, idx):
        sample = self.data_samples[idx]
        wav_path = os.path.expanduser(sample['wav_path'])
        if not os.path.isabs(wav_path):
            wav_path = os.path.join(self.json_dir, wav_path)
        emotion_text = sample['emotion'].lower().strip()

        if emotion_text not in self.label_map:
            raise KeyError(
                f"There is no '{emotion_text}' in label map\n"
                f"Check data: {list(self.label_map.keys())}"
            )

        label_id = self.label_map[emotion_text]

        import soundfile as sf
        waveform, sr = sf.read(wav_path)
        waveform = torch.tensor(waveform).float()

        if waveform.ndim == 1:
            waveform = waveform.unsqueeze(0)
        else:
            waveform = waveform.transpose(0, 1)

        # 多声道转单声道(防数据里夹立体声)
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        if sr != self.target_sr:
            resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=self.target_sr)
            waveform = resampler(waveform)

        waveform = waveform.squeeze(0)

        # 训练集才做增强
        if self.augment:
            waveform = self._apply_augment(waveform)

        return waveform, label_id


def audio_collate_fn(batch):
    waveforms, labels = zip(*batch)
    lengths = torch.tensor([wave.shape[0] for wave in waveforms], dtype=torch.int32)
    padded_waveforms = nn.utils.rnn.pad_sequence(waveforms, batch_first=True, padding_value=0.0)
    labels = torch.tensor(labels, dtype=torch.long)
    return padded_waveforms, lengths, labels
