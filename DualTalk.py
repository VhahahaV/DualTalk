import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import copy
import math
from tqdm import tqdm
from wav2vec import Wav2Vec2Model

class DualSpeakerJointEncoder(nn.Module):
    def __init__(self, blendshape_dim=54, feature_dim=256, fps=30, audio_sr=16000, scale="large"):
        super(DualSpeakerJointEncoder, self).__init__()
        model_name = "facebook/wav2vec2-large-960h-lv60-self" if scale == "large" else "facebook/wav2vec2-base-960h"
        self.audio_encoder1 = Wav2Vec2Model.from_pretrained(model_name)
        self.audio_encoder1.feature_extractor._freeze_parameters()
        self.audio_encoder2 = Wav2Vec2Model.from_pretrained(model_name)
        self.audio_encoder2.feature_extractor._freeze_parameters()

        # Freeze wav2vec encoders to prevent collapse during training
        for p in self.audio_encoder1.parameters():
            p.requires_grad = False
        for p in self.audio_encoder2.parameters():
            p.requires_grad = False

        self.fps = fps
        self.audio_sr = audio_sr

        # wav2vec2-large has 1024 features, wav2vec2-base has 768 features
        audio_feature_dim = 1024 if scale == "large" else 768
        self.audio_projection = nn.Linear(audio_feature_dim, feature_dim)
        
        self.blendshape_encoder = nn.Sequential(
            nn.Linear(blendshape_dim, int(feature_dim // 2)),
            nn.ReLU(),
            nn.Linear(int(feature_dim // 2), feature_dim),
            nn.ReLU()
        )
    
    def forward(self, audio1, audio2, blendshape):
        frame_num = math.ceil(audio1.shape[1] / self.audio_sr * self.fps)

        audio_feat1 = self.audio_projection(self.audio_encoder1(audio1, dataset="vocaset", frame_num=frame_num).last_hidden_state)
        audio_feat2 = self.audio_projection(self.audio_encoder2(audio2, dataset="vocaset", frame_num=frame_num).last_hidden_state)
        blendshape_feat = self.blendshape_encoder(blendshape)

        return audio_feat1, audio_feat2, blendshape_feat
    
class CrossModalTemporalEnhancer(nn.Module):
    def __init__(self, feature_dim=256):
        super(CrossModalTemporalEnhancer, self).__init__()
        self.cross_attention = nn.MultiheadAttention(embed_dim=feature_dim, num_heads=4, batch_first=True)
        self.temporal_lstm = nn.LSTM(feature_dim, feature_dim // 2, num_layers=2, bidirectional=True, batch_first=True)

    
    def forward(self, audio_feat, blendshape_feat):
        cross_modal_feat, _ = self.cross_attention(audio_feat, blendshape_feat, blendshape_feat)
        temporal_feat, _ = self.temporal_lstm(cross_modal_feat)

        return temporal_feat

class DualSpeakerInteractionModule(nn.Module):
    def __init__(self, feature_dim=256):
        super(DualSpeakerInteractionModule, self).__init__()
        self.interaction_encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=feature_dim*2, nhead=4, batch_first=True), 
            num_layers=3
        )
        self.self_attention = nn.MultiheadAttention(embed_dim=feature_dim*2, num_heads=4, batch_first=True)
        self.dropout = nn.Dropout(0.0)
        
    def forward(self, audio_feat1, temporal_feat):
        combined_feat = torch.cat([audio_feat1, temporal_feat], dim=-1)
        
        encoded_feat = self.interaction_encoder(combined_feat)
        
        enhanced_feat, _ = self.self_attention(encoded_feat, encoded_feat, encoded_feat)
        return self.dropout(enhanced_feat)

class ExpressiveSynthesisModule(nn.Module):
    def __init__(self, feature_dim=256, blendshape_dim=54, mod_factor=0.1):
        super(ExpressiveSynthesisModule, self).__init__()
        self.synthesis_decoder = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(d_model=feature_dim, nhead=4, batch_first=True),
            num_layers=1
        )
        self.blendshape_predictor = nn.Linear(feature_dim, blendshape_dim)

        # Adaptive Expression Modulation integrated
        self.modulation_factor = mod_factor
        self.modulation_layer = nn.Linear(feature_dim, feature_dim)

    def forward(self, interaction_feat):
        decoded_feat = self.synthesis_decoder(interaction_feat, interaction_feat)

        # Modulate the expressions adaptively
        modulation = self.modulation_layer(decoded_feat)
        modulated_feat = decoded_feat + self.modulation_factor * modulation

        blendshape_output = self.blendshape_predictor(modulated_feat)
        return blendshape_output

class DualTalkModel(nn.Module):
    def __init__(self, args):
        super(DualTalkModel, self).__init__()
        blendshape_dim = args.blendshape_dim
        feature_dim = args.feature_dim 
        
        self.joint_encoder = DualSpeakerJointEncoder(
            blendshape_dim,
            feature_dim,
            fps=args.fps,
            audio_sr=args.audio_sr,
            scale=args.scale,
        )
        self.temporal_enhancer = CrossModalTemporalEnhancer(feature_dim)
        self.interaction_module = DualSpeakerInteractionModule(feature_dim)
        self.synthesis_module = ExpressiveSynthesisModule(feature_dim*2, blendshape_dim)
        
    def forward(self, audio1, audio2, blendshape):
        audio_feat1, audio_feat2, blendshape_feat = self.joint_encoder(audio1, audio2, blendshape)
        temporal_feat = self.temporal_enhancer(audio_feat2, blendshape_feat)
        interaction_feat = self.interaction_module(audio_feat1, temporal_feat)
        blendshape_output = self.synthesis_module(interaction_feat)

        # Debug: check intermediate outputs
        # print(f"DEBUG: audio_feat1 std: {audio_feat1.std().item():.6f}")
        # print(f"DEBUG: temporal_feat std: {temporal_feat.std().item():.6f}")
        # print(f"DEBUG: interaction_feat std: {interaction_feat.std().item():.6f}")
        # print(f"DEBUG: blendshape_output time_std: {blendshape_output.std(dim=1).mean().item():.6f}")

        return blendshape_output 
