import os
import subprocess
import numpy as np

input_path = "./result_DualTalk/"
output_path = "./result_DualTalk_stitching"

os.makedirs(output_path, exist_ok=True)


def _parse_name(filename, suffix):
    if not filename.endswith(suffix):
        return None
    base = filename[: -len(suffix)]
    if "__" not in base:
        return None
    conv_id, speaker_id = base.split("__", 1)
    return conv_id, speaker_id


videos = {}
for fname in os.listdir(input_path):
    parsed = _parse_name(fname, "_render.mp4")
    if parsed is None:
        continue
    conv_id, speaker_id = parsed
    videos.setdefault(conv_id, {})[speaker_id] = os.path.join(input_path, fname)

for conv_id, speakers in videos.items():
    if len(speakers) < 2:
        continue
    speaker_ids = sorted(speakers.keys())[:2]
    spk1, spk2 = speaker_ids[0], speaker_ids[1]

    npy1 = os.path.join(input_path, f"{conv_id}__{spk1}.npy")
    npy2 = os.path.join(input_path, f"{conv_id}__{spk2}.npy")
    if not (os.path.exists(npy1) and os.path.exists(npy2)):
        continue

    pred1 = np.load(npy1)
    pred2 = np.load(npy2)
    if pred1.ndim == 1:
        pred1 = pred1.reshape(1, -1)
    if pred2.ndim == 1:
        pred2 = pred2.reshape(1, -1)
    if pred1.shape[1] < 54 or pred2.shape[1] < 54:
        continue

    neck_pose1 = pred1[:, 51:54]
    neck_pose2 = pred2[:, 51:54]
    neck_pose1_mean = np.mean(neck_pose1, axis=0)
    neck_pose2_mean = np.mean(neck_pose2, axis=0)

    video1_path = speakers[spk1]
    video2_path = speakers[spk2]

    if neck_pose1_mean[1] > neck_pose2_mean[1]:
        left, right = video1_path, video2_path
        output_video = os.path.join(output_path, f"combined_{os.path.basename(video1_path)}")
    else:
        left, right = video2_path, video1_path
        output_video = os.path.join(output_path, f"combined_{os.path.basename(video2_path)}")

    ffmpeg_command = [
        "ffmpeg",
        "-i", left,
        "-i", right,
        "-filter_complex", "[0:v]pad=iw*2:ih[left];[left][1:v]overlay=w[video];[0:a][1:a]amix=inputs=2[audio]",
        "-map", "[video]",
        "-map", "[audio]",
        output_video,
        "-y",
    ]
    subprocess.run(ffmpeg_command, check=True)
    print(f"Output video: {output_video}")
