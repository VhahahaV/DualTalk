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
        exp2 = self.data[index]['exp2']
        jawpose2 = self.data[index]['jawpose2']
        neck2 = self.data[index]['neck2']
        return file_name, audio1, audio2, exp2, jawpose2, neck2

    def __len__(self):
        return self.len


def collate_fn(batch):
    """
    Custom collate function to handle variable-length audio sequences
    """
    file_names = []
    audio1_list = []
    audio2_list = []
    exp2_list = []
    jawpose2_list = []
    neck2_list = []

    for item in batch:
        file_names.append(item[0])
        audio1_list.append(torch.from_numpy(item[1]).float())
        audio2_list.append(torch.from_numpy(item[2]).float())
        exp2_list.append(item[3])
        jawpose2_list.append(item[4])
        neck2_list.append(item[5])

    audio1_padded = pad_sequence(audio1_list, batch_first=True, padding_value=0.0)
    audio2_padded = pad_sequence(audio2_list, batch_first=True, padding_value=0.0)

    exp2 = torch.stack(exp2_list)
    jawpose2 = torch.stack(jawpose2_list)
    neck2 = torch.stack(neck2_list)

    return file_names, audio1_padded, audio2_padded, exp2, jawpose2, neck2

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
    if exp is None or pose is None or jaw is None:
        raise KeyError(f"Missing flame params in {npz_path}")

    exp = _squeeze_param(exp)
    pose = _squeeze_param(pose)
    jaw = _squeeze_param(jaw)

    exp = exp[:, :50]
    jaw = jaw[:, :1]
    neck = pose[:, :3]

    return exp, jaw, neck


def get_metadata(json_path, data_root, scale, fps, audio_sr):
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
            flame_path = _resolve_path(data_root, meta.get("flame_coeff_save_path"))
            audio_path = _resolve_path(data_root, meta.get("audio_path"))
            if flame_path is None or audio_path is None:
                continue
            if not (os.path.exists(flame_path) and os.path.exists(audio_path)):
                continue

            exp, jaw, neck = _load_flame_components(flame_path)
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
                    partner["max_frames"],
                    target["audio_frames"],
                    partner["audio_frames"],
                )
                if n_frames <= 0:
                    continue

                audio_end = int(round(n_frames / fps * audio_sr))
                if audio_end > len(target["audio"]) or audio_end > len(partner["audio"]):
                    continue

                file_meta = {
                    "name": f"{conv_id}__{target_id}",
                    "audio1": target["audio"][:audio_end],
                    "audio2": partner["audio"][:audio_end],
                    "exp2": torch.from_numpy(partner["exp"][:n_frames]),
                    "jawpose2": torch.from_numpy(partner["jaw"][:n_frames]),
                    "neck2": torch.from_numpy(partner["neck"][:n_frames]),
                }
                data.append(file_meta)

    return data


def read_data(args):
    print("Loading data...")
    random.seed(args.seed)

    test_json = args.test_json or args.data_json
    test_meta_list = get_metadata(
        test_json,
        args.data_root,
        args.scale,
        args.fps,
        args.audio_sr,
    )

    print('{} sequences in test set'.format(len(test_meta_list)))
    return test_meta_list


def get_loader(args):
    dataset = dict()
    test_data = read_data(args)
    test_data = BSDataset(test_data, "test")

    dataset['test'] = DataLoader(
        test_data,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
        collate_fn=collate_fn,
    )

    return dataset
