import os
import json
import random

import librosa
import numpy as np
import torch
import torch.utils.data as data
from torch.utils.data.dataloader import DataLoader
from torch.nn.utils.rnn import pad_sequence
from tqdm import tqdm
from transformers import Wav2Vec2Processor


class BSDataset(data.Dataset):
    def __init__(self, data, data_type='None'):
        self.data = data
        self.len = len(self.data)
        self.data_type = data_type  # train\test\val

    def __getitem__(self, index):
        file_name = self.data[index]['name']
        audio1 = self.data[index]['audio1']
        audio2 = self.data[index]['audio2']
        exp1 = self.data[index]['exp1']
        jawpose1 = self.data[index]['jawpose1']
        neck1 = self.data[index]['neck1']
        exp2 = self.data[index]['exp2']
        jawpose2 = self.data[index]['jawpose2']
        neck2 = self.data[index]['neck2']
        return file_name, audio1, audio2, exp1, jawpose1, neck1, exp2, jawpose2, neck2

    def __len__(self):
        return self.len


def collate_fn(batch):
    """
    Custom collate function to handle variable-length audio sequences
    """
    file_names = []
    audio1_list = []
    audio2_list = []
    exp1_list = []
    jawpose1_list = []
    neck1_list = []
    exp2_list = []
    jawpose2_list = []
    neck2_list = []

    for item in batch:
        file_names.append(item[0])
        audio1_list.append(torch.from_numpy(item[1]).float())
        audio2_list.append(torch.from_numpy(item[2]).float())
        exp1_list.append(item[3])
        jawpose1_list.append(item[4])
        neck1_list.append(item[5])
        exp2_list.append(item[6])
        jawpose2_list.append(item[7])
        neck2_list.append(item[8])

    # Pad audio sequences to the same length
    audio1_padded = pad_sequence(audio1_list, batch_first=True, padding_value=0.0)
    audio2_padded = pad_sequence(audio2_list, batch_first=True, padding_value=0.0)

    # Stack the fixed-length tensors
    exp1 = torch.stack(exp1_list)
    jawpose1 = torch.stack(jawpose1_list)
    neck1 = torch.stack(neck1_list)
    exp2 = torch.stack(exp2_list)
    jawpose2 = torch.stack(jawpose2_list)
    neck2 = torch.stack(neck2_list)

    return file_names, audio1_padded, audio2_padded, exp1, jawpose1, neck1, exp2, jawpose2, neck2


def _resolve_path(data_root, rel_path):
    if rel_path is None:
        return None
    if os.path.isabs(rel_path):
        return rel_path
    return os.path.join(data_root, rel_path)


def _load_json(json_path):
    with open(json_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def _squeeze_param(arr):
    arr = np.asarray(arr)
    if arr.ndim == 3 and arr.shape[1] == 1:
        arr = arr[:, 0, :]
    return arr


def _get_param(npz_data, keys):
    for key in keys:
        if key in npz_data:
            return npz_data[key]
    return None


def _load_flame_components(npz_path):
    params = np.load(npz_path)
    exp = _get_param(params, ["expression_params", "exp"])
    pose = _get_param(params, ["pose_params", "pose"])
    jaw = _get_param(params, ["jaw_params", "jaw"])
    shape = _get_param(params, ["shape_params", "shape"])
    if exp is None or pose is None or jaw is None:
        raise KeyError(f"Missing flame params in {npz_path}")

    exp = _squeeze_param(exp)
    pose = _squeeze_param(pose)
    jaw = _squeeze_param(jaw)
    shape = _squeeze_param(shape) if shape is not None else None

    exp = exp[:, :50]
    jaw = jaw[:, :1]
    neck = pose[:, :3]

    return exp, jaw, neck, shape


def get_metadata(json_path, data_root, scale, fps, audio_sr, segment_frames):
    data = []
    model_name = "facebook/wav2vec2-large-960h-lv60-self" if scale == "large" else "facebook/wav2vec2-base-960h"
    processor = Wav2Vec2Processor.from_pretrained(model_name)

    json_path = _resolve_path(data_root, json_path)
    if json_path is None or not os.path.exists(json_path):
        raise FileNotFoundError(f"JSON file not found: {json_path}")

    dataset = _load_json(json_path)

    for conv_id, conv_meta in tqdm(dataset.items()):
        speaker_items = [(sid, meta) for sid, meta in conv_meta.items()]
        if len(speaker_items) < 2:
            continue

        speaker_cache = {}
        for speaker_id, meta in speaker_items:
            flame_coeff_save_path = meta.get("flame_coeff_save_path")
            audio_path_raw = meta.get("audio_path")

            # Skip entries with empty or None paths
            if not flame_coeff_save_path or not audio_path_raw:
                continue

            flame_path = _resolve_path(data_root, flame_coeff_save_path)
            audio_path = _resolve_path(data_root, audio_path_raw)

            if flame_path is None or audio_path is None:
                continue
            if not (os.path.exists(flame_path) and os.path.exists(audio_path)):
                continue

            exp, jaw, neck, _ = _load_flame_components(flame_path)
            speech_array, _ = librosa.load(audio_path, sr=audio_sr)
            audio = np.asarray(processor(speech_array, sampling_rate=audio_sr).input_values, dtype=np.float32).squeeze()
            audio_frames = int(len(audio) / audio_sr * fps)

            valid_frames = meta.get("valid_frames_num") or meta.get("frames_num")
            max_frames = min(exp.shape[0], jaw.shape[0], neck.shape[0])
            if isinstance(valid_frames, (int, np.integer)):
                max_frames = min(max_frames, int(valid_frames))
                audio_frames = min(audio_frames, int(valid_frames))

            speaker_cache[speaker_id] = {
                "exp": exp,
                "jaw": jaw,
                "neck": neck,
                "audio": audio,
                "audio_frames": audio_frames,
                "max_frames": max_frames,
            }

        if len(speaker_cache) < 2:
            continue

        speaker_ids = sorted(speaker_cache.keys())
        for target_id in speaker_ids:
            for partner_id in speaker_ids:
                if target_id == partner_id:
                    continue
                target = speaker_cache[target_id]
                partner = speaker_cache[partner_id]
                n_frames = min(
                    target["max_frames"],
                    partner["max_frames"],
                    target["audio_frames"],
                    partner["audio_frames"],
                )
                if n_frames < segment_frames:
                    continue

                n_segments = n_frames // segment_frames
                for seg_idx in range(n_segments):
                    start = seg_idx * segment_frames
                    end = start + segment_frames
                    audio_start = int(round(start / fps * audio_sr))
                    audio_end = int(round(end / fps * audio_sr))
                    if audio_end > len(target["audio"]) or audio_end > len(partner["audio"]):
                        break

                    file_meta = {
                        "name": f"{conv_id}__{target_id}__seg{seg_idx}",
                        "audio1": target["audio"][audio_start:audio_end],
                        "audio2": partner["audio"][audio_start:audio_end],
                        "exp1": torch.from_numpy(target["exp"][start:end]),
                        "jawpose1": torch.from_numpy(target["jaw"][start:end]),
                        "neck1": torch.from_numpy(target["neck"][start:end]),
                        "exp2": torch.from_numpy(partner["exp"][start:end]),
                        "jawpose2": torch.from_numpy(partner["jaw"][start:end]),
                        "neck2": torch.from_numpy(partner["neck"][start:end]),
                    }
                    data.append(file_meta)

    return data


def read_data(args):
    print("Loading data...")
    random.seed(args.seed)

    train_json = args.train_json or args.data_json
    # Only set val_json/test_json if explicitly provided, otherwise None
    val_json = args.val_json if args.val_json is not None else None
    test_json = args.test_json if args.test_json is not None else None

    train_meta_list = get_metadata(
        train_json,
        args.data_root,
        args.scale,
        args.fps,
        args.audio_sr,
        args.segment_frames,
    )

    # Only load validation data if explicitly configured via val_json
    val_meta_list = []
    if val_json is not None:
        val_meta_list = get_metadata(
            val_json,
            args.data_root,
            args.scale,
            args.fps,
            args.audio_sr,
            args.segment_frames,
        )

    test_meta_list = []
    if test_json is not None and test_json != train_json:
        test_meta_list = get_metadata(
            test_json,
            args.data_root,
            args.scale,
            args.fps,
            args.audio_sr,
            args.segment_frames,
        )

    print(
        '{} sequences in train set; {} sequences in val set; {} sequences in test set'.format(
            len(train_meta_list), len(val_meta_list), len(test_meta_list)
        )
    )
    return train_meta_list, val_meta_list, test_meta_list


def get_loader(args):
    dataset = dict()
    train_data, val_data, test_data = read_data(args)
    train_data = BSDataset(train_data, "train")

    dataset['train'] = DataLoader(
        train_data,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        collate_fn=collate_fn,
    )

    # Only create validation loader if we have validation data
    if val_data:
        val_dataset = BSDataset(val_data, "val")
        dataset['val'] = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
            drop_last=True,
            collate_fn=collate_fn,
        )
    else:
        # Create an empty DataLoader that yields nothing
        dataset['val'] = None

    return dataset
