#-*- coding : utf-8-*-

import numpy as np
import argparse
from scipy.signal import savgol_filter
import os
import torch
import json
import time
from dataset_test import get_loader
from DualTalk import DualTalkModel
import random
from pathlib import Path
from types import SimpleNamespace

# Import FLAME-related code from FlowTalker
FLAMEConfig = SimpleNamespace(
    flame_model_path="/home/caizhuoqiang/Code/experiment/FlowTalker/flowtalker/models/assets/FLAME2020/generic_model.pkl",
    flame_mask_path="/home/caizhuoqiang/Code/experiment/FlowTalker/flowtalker/models/assets/FLAME2020/FLAME_masks.pkl",
    n_shape=100,
    n_exp=50,
    n_tex=50,
    tex_type="BFM",
    tex_path="/home/caizhuoqiang/Code/experiment/FlowTalker/flowtalker/models/assets/FLAME2020/FLAME_albedo_from_BFM.npz",
    flame_lmk_embedding_path="/home/caizhuoqiang/Code/experiment/FlowTalker/flowtalker/models/assets/FLAME2020/landmark_embedding.npy",
)

# Import FLAME model from FlowTalker
import sys
sys.path.append('/home/caizhuoqiang/Code/experiment/FlowTalker')
from flowtalker.models.flame import FLAME
# export HF_ENDPOINT=https://hf-mirror.com
# os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

@torch.no_grad()
def test(args, model, test_loader, flame_model):
    result_path = args.result_path
    os.makedirs(result_path, exist_ok=True)
    ckpt_path = args.model_file
    if not os.path.isabs(ckpt_path):
        ckpt_path = os.path.join(args.save_path, ckpt_path)
    model.load_state_dict(torch.load(ckpt_path, map_location=torch.device('cpu')))
    model = model.to(args.device)
    model.eval()

    def _time_std(x):
        if x.dim() == 3:
            return x.std(dim=1, unbiased=False).mean().item()
        if x.dim() == 2:
            return x.std(dim=1, unbiased=False).mean().item()
        return x.std(unbiased=False).item()

    debug_cache = {}
    hooks = []

    def _register_debug_hooks():
        def _cache_hook(name):
            def hook(_module, _inputs, output):
                debug_cache[name] = output
            return hook

        hooks.append(model.joint_encoder.register_forward_hook(_cache_hook("joint_encoder")))
        hooks.append(model.temporal_enhancer.register_forward_hook(_cache_hook("temporal_enhancer")))
        hooks.append(model.interaction_module.register_forward_hook(_cache_hook("interaction_module")))
        hooks.append(model.interaction_module.interaction_encoder.register_forward_hook(_cache_hook("interaction_encoder")))
        hooks.append(model.interaction_module.self_attention.register_forward_hook(_cache_hook("interaction_self_attention")))
        hooks.append(model.synthesis_module.register_forward_hook(_cache_hook("synthesis_module")))

    def _clear_debug_hooks():
        for h in hooks:
            h.remove()
        hooks.clear()

    def _tensor_info(x):
        shape = tuple(x.shape)
        if x.is_floating_point():
            nan = torch.isnan(x).any().item()
            inf = torch.isinf(x).any().item()
        else:
            nan = False
            inf = False
        return shape, nan, inf

    def _print_debug_stats(tag, audio1, audio2, blendshape2):
        a1_shape, a1_nan, a1_inf = _tensor_info(audio1)
        a2_shape, a2_nan, a2_inf = _tensor_info(audio2)
        b2_shape, b2_nan, b2_inf = _tensor_info(blendshape2)
        print(
            f"  [debug] {tag} input audio1 shape={a1_shape} time_std={_time_std(audio1):.6f} nan={a1_nan} inf={a1_inf}, "
            f"audio2 shape={a2_shape} time_std={_time_std(audio2):.6f} nan={a2_nan} inf={a2_inf}"
        )
        print(f"  [debug] {tag} input blendshape2 shape={b2_shape} time_std={_time_std(blendshape2):.6f} nan={b2_nan} inf={b2_inf}")

        joint_out = debug_cache.get("joint_encoder")
        if isinstance(joint_out, (list, tuple)) and len(joint_out) == 3:
            audio_feat1, audio_feat2, blendshape_feat = joint_out
            print(f"  [debug] {tag} audio_feat1 time_std={_time_std(audio_feat1):.6f}")
            print(f"  [debug] {tag} audio_feat2 time_std={_time_std(audio_feat2):.6f}")
            print(f"  [debug] {tag} blendshape_feat time_std={_time_std(blendshape_feat):.6f}")

        temporal_feat = debug_cache.get("temporal_enhancer")
        if temporal_feat is not None:
            print(f"  [debug] {tag} temporal_feat time_std={_time_std(temporal_feat):.6f}")

        interaction_feat = debug_cache.get("interaction_module")
        if interaction_feat is not None:
            print(f"  [debug] {tag} interaction_feat time_std={_time_std(interaction_feat):.6f}")

        interaction_encoded = debug_cache.get("interaction_encoder")
        if interaction_encoded is not None:
            print(f"  [debug] {tag} interaction_encoded time_std={_time_std(interaction_encoded):.6f}")

        interaction_attn = debug_cache.get("interaction_self_attention")
        if interaction_attn is not None:
            if isinstance(interaction_attn, (list, tuple)):
                interaction_attn = interaction_attn[0]
            print(f"  [debug] {tag} interaction_attn time_std={_time_std(interaction_attn):.6f}")

        synthesis_out = debug_cache.get("synthesis_module")
        if synthesis_out is not None:
            print(f"  [debug] {tag} synthesis_out time_std={_time_std(synthesis_out):.6f}")

    if args.debug_stats:
        _register_debug_hooks()

    for file_name, audio1, audio2, exp2_gt, jawpose2_gt, neck2_gt in test_loader:
        start_time = time.time()
        audio1 = audio1.float().to(args.device)
        audio2 = audio2.float().to(args.device)
        exp2 = exp2_gt.float().to(args.device)
        jawpose2 = jawpose2_gt.float().to(args.device)
        neck2 = neck2_gt.float().to(args.device)
        blendshape2 = torch.cat((exp2, jawpose2, neck2), dim=2)

        # Run inference in chunks to match training segment length
        total_frames = blendshape2.shape[1]
        seg_frames = args.segment_frames if args.segment_frames > 0 else total_frames
        preds = []
        print(f"Processing {file_name}: total_frames={total_frames}, seg_frames={seg_frames}")

        # Check if the model can handle the full sequence
        try:
            debug_cache.clear()
            full_pred = model(audio1, audio2, blendshape2).detach()
            if args.debug_stats:
                _print_debug_stats("full", audio1, audio2, blendshape2)
            full_overall_std = full_pred.std().item()
            full_time_std = _time_std(full_pred)
            print(
                f"  Full sequence prediction: shape={full_pred.shape}, "
                f"overall_std={full_overall_std:.6f}, time_std={full_time_std:.6f}"
            )
            if full_time_std > 1e-6:  # Use time std to detect temporal variation
                preds = [full_pred]
            else:
                # Fall back to segment-based inference
                print("  Full prediction is near-constant over time, falling back to segment inference")
                for seg_start in range(0, total_frames, seg_frames):
                    seg_end = min(seg_start + seg_frames, total_frames)
                    audio_start = int(round(seg_start / args.fps * args.audio_sr))
                    audio_end = int(round(seg_end / args.fps * args.audio_sr))
                    if audio_end <= audio_start:
                        continue
                    audio1_seg = audio1[:, audio_start:audio_end]
                    audio2_seg = audio2[:, audio_start:audio_end]
                    blendshape2_seg = blendshape2[:, seg_start:seg_end, :]
                    debug_cache.clear()
                    pred_seg = model(audio1_seg, audio2_seg, blendshape2_seg).detach()
                    if args.debug_stats and seg_start == 0:
                        _print_debug_stats("seg0", audio1_seg, audio2_seg, blendshape2_seg)
                    print(f"    Segment {seg_start}-{seg_end}: pred_time_std={_time_std(pred_seg):.6f}")
                    seg_len = seg_end - seg_start
                    if pred_seg.shape[1] > seg_len:
                        pred_seg = pred_seg[:, :seg_len, :]
                    preds.append(pred_seg)
        except Exception as e:
            print(f"  Error with full sequence: {e}, using segment inference")
            for seg_start in range(0, total_frames, seg_frames):
                seg_end = min(seg_start + seg_frames, total_frames)
                audio_start = int(round(seg_start / args.fps * args.audio_sr))
                audio_end = int(round(seg_end / args.fps * args.audio_sr))
                if audio_end <= audio_start:
                    continue
                audio1_seg = audio1[:, audio_start:audio_end]
                audio2_seg = audio2[:, audio_start:audio_end]
                blendshape2_seg = blendshape2[:, seg_start:seg_end, :]
                debug_cache.clear()
                pred_seg = model(audio1_seg, audio2_seg, blendshape2_seg).detach()
                if args.debug_stats and seg_start == 0:
                    _print_debug_stats("seg0", audio1_seg, audio2_seg, blendshape2_seg)
                print(f"    Segment {seg_start}-{seg_end}: pred_time_std={_time_std(pred_seg):.6f}")
                seg_len = seg_end - seg_start
                if pred_seg.shape[1] > seg_len:
                    pred_seg = pred_seg[:, :seg_len, :]
                preds.append(pred_seg)

        if not preds:
            print(f"skip {file_name}: empty prediction")
            continue

        prediction = torch.cat(preds, dim=1)

        # Check if prediction has temporal variation (following original paper design)
        time_std = prediction.std(dim=1).mean().item()
        if time_std < 1e-6:
            print(f"warning: near-constant prediction over time for {file_name} (time_std={time_std:.2e})")

        # Convert DualTalk output (54-dim) to FLAME vertices (5023, 3)
        prediction_shape = prediction.shape
        if len(prediction_shape) == 3:
            seq_len = prediction_shape[1]
        else:
            # Handle case where batch_size=1 and dimensions are squeezed
            seq_len = prediction_shape[0]

        vertices_list = []

        for t in range(seq_len):
            # Extract parameters for this frame
            if len(prediction_shape) == 3:
                frame_params = prediction[0, t]  # shape: (54,)
            else:
                frame_params = prediction[t]  # shape: (54,)

            # Split into components (50 exp + 1 jaw + 3 neck)
            exp_params = frame_params[:50].unsqueeze(0)  # (1, 50)
            jaw_param = frame_params[50]  # scalar jaw parameter
            neck_params = frame_params[51:54].unsqueeze(0)  # (1, 3)

            # Create pose_params: global_rot(3) + jaw_rot(3) = 6 dims
            # We use zeros for global rotation, and expand jaw to 3 dims
            pose_params = torch.zeros((1, 6), device=args.device, dtype=frame_params.dtype)
            pose_params[0, 3] = jaw_param


            # Generate FLAME vertices
            flame_output = flame_model(
                shape_params=torch.zeros(1, 100, device=args.device),  # neutral shape
                expression_params=exp_params,
                pose_params=pose_params,  # 6 dims: global_rot(3) + jaw_rot(3)
                neck_pose=neck_params,    # 3 dims: neck rotation
                eye_pose_params=torch.zeros(1, 6, device=args.device),  # eye rotations
                return_lm2d=False,
                return_lm3d=False
            )
            vertices, _, _ = flame_output  # FLAME returns (vertices, landmarks2d, landmarks3d)
            vertices_list.append(vertices.squeeze(0))  # (5023, 3)

        # Stack all frames
        vertices_all = torch.stack(vertices_list, dim=0)  # (seq_len, 5023, 3)
        vertices_numpy = vertices_all.detach().cpu().numpy()

        # Parse filename to create directory structure
        # file_name format: "V00_S0038_I00000307__P0059A__seg0"
        file_name_str = file_name[0] if isinstance(file_name, list) else file_name
        parts = file_name_str.split('__')
        conv_id = parts[0]  # "V00_S0038_I00000307"
        speaker_id = parts[1]  # "P0059A"

        # Create directory structure
        conv_dir = os.path.join(result_path, conv_id)
        speaker_dir = os.path.join(conv_dir, speaker_id)
        os.makedirs(speaker_dir, exist_ok=True)

        # Save vertices as 0.npy
        np.save(os.path.join(speaker_dir, "0.npy"), vertices_numpy)

        # Generate timing.json
        total_seconds = time.time() - start_time
        timing_info = {
            "total_seconds": total_seconds,
            "per_rep_seconds": [total_seconds],
            "steps": 15,  # Default value from FlowTalker
            "n_repetitions": 1,
            "frames": vertices_numpy.shape[0],
            "audio_seconds": vertices_numpy.shape[0] / float(args.fps),
            "target_fps": args.fps
        }

        with open(os.path.join(speaker_dir, "timing.json"), 'w') as f:
            json.dump(timing_info, f, indent=2)

        print(f"Processed {file_name}: {vertices_numpy.shape[0]} frames in {total_seconds:.2f}s")

def main():
    # os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

    parser = argparse.ArgumentParser(description='DualTalk')
    parser.add_argument("--data_root", type=str, default="/home/caizhuoqiang/Data", help="dataset root")
    parser.add_argument("--data_json", type=str, default="dataset_jsons/seamless_mini.json", help="dataset json (relative to data_root unless absolute)")
    parser.add_argument("--test_json", type=str, default=None, help="test json path (overrides data_json)")
    parser.add_argument("--test_split", type=str, default=None, help="optional split filter for test")
    parser.add_argument("--fps", type=int, default=30, help="dataset fps")
    parser.add_argument("--audio_sr", type=int, default=16000, help="wav2vec input sample rate (audio will be resampled)")
    parser.add_argument("--segment_frames", type=int, default=200, help="segment length in frames (unused in infer)")
    parser.add_argument("--seed", type=int, default=6666, help='random seed')
    parser.add_argument("--scale",type=str, default="large",help="large or base")
    parser.add_argument("--blendshape_dim", type=int, default=54, help="number of blendshapes: 50 exp + 1 jaw + 3 neck")
    parser.add_argument("--feature_dim", type=int, default=256, help='64 for vocaset; 128 for BIWI')
    parser.add_argument("--period", type=int, default=30, help="period in PPE")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1, help='gradient accumulation')
    parser.add_argument("--last_train", type=int, default=0, help='last train')
    parser.add_argument("--device", type=str, default="cuda:0", help='cuda:0 or cuda:1')
    parser.add_argument("--save_path", type=str, default="model", help='path of the trained models')
    parser.add_argument("--model_file", type=str, default="DualTalk.pth", help='name of the model checkpoint file')
    parser.add_argument("--result_path", type=str, default="result_DualTalk", help='path to the predictions')
    parser.add_argument("--max_seq_len", type=int, default=5000, help='max_seq_len')
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--debug_stats", action="store_true", help="print time_std stats for inputs and intermediate features")
    # parser.add_argument("--model_path", type=str, default="/data1/pengziqiao/newdata/pretrained_models/chinese-hubert-large-fairseq-ckpt.pt")

    args = parser.parse_args()

    # Initialize DualTalk model
    model = DualTalkModel(args)

    # Initialize FLAME model for vertex generation
    flame_model = FLAME(FLAMEConfig)
    flame_model = flame_model.to(args.device)

    dataset = get_loader(args)
    test(args, model, dataset['test'], flame_model)

if __name__ == "__main__":
    # os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
    main()
