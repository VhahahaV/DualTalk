from transformers import Wav2Vec2Processor
import numpy as np
import librosa
import os
import torch
import cv2
import pyrender
import trimesh

import tempfile
import imageio

from tqdm import tqdm
try:
    from psbody.mesh import Mesh
except:
    Mesh = None
import os
import torch
import numpy as np
from pytorch3d.utils import opencv_from_cameras_projection
import numpy as np
import torch
import os
import sys
import json
from pytorch3d.renderer import RasterizationSettings, PointLights, MeshRenderer, MeshRasterizer, TexturesVertex, SoftPhongShader, look_at_view_transform, PerspectiveCameras, BlendParams
from flame.FLAME_fake import FLAME, FLAMETex
from pytorch3d.transforms import matrix_to_rotation_6d, rotation_6d_to_matrix, axis_angle_to_matrix
# from utils import util
from pytorch3d.structures import Meshes

from tqdm import tqdm
from configs.config import parse_args, get_cfg_defaults, update_cfg

from util import *
import argparse
import cv2
from scipy.signal import savgol_filter

import platform
if platform.system() == "Linux":
    # os.environ['PYOPENGL_PLATFORM'] = 'osmesa'
    os.environ['PYOPENGL_PLATFORM'] = 'egl'

def render_mesh_helper(mesh, t_center, rot=np.zeros(3), tex_img=None, z_offset=0, template_type: str = "flame", rgb_per_v = None):
    

    assert template_type in ["flame", "biwi"], "template_type should be one of ['flame', 'biwi'],but got {}".format(template_type)


    if template_type == "flame":
        camera_params = {'c': np.array([400, 400]),
                            'k': np.array([-0.19816071, 0.92822711, 0, 0, 0]),
                            'f': np.array([4754.97941935 / 2, 4754.97941935 / 2])}
    elif template_type == "biwi":
        camera_params = {'c': np.array([400, 400]),
                         'k': np.array([-0.19816071, 0.92822711, 0, 0, 0]),
                         'f': np.array([4754.97941935 / 8, 4754.97941935 / 8])}
        
    frustum = {'near': 0.01, 'far': 3.0, 'height': 800, 'width': 800}

    mesh_copy = Mesh(mesh.v, mesh.f)
    mesh_copy.v[:] = cv2.Rodrigues(rot)[0].dot((mesh_copy.v-t_center).T).T+t_center

    if rgb_per_v is None:
        intensity = 2.0
        primitive_material = pyrender.material.MetallicRoughnessMaterial(
                    alphaMode='BLEND',
                    baseColorFactor=[0.3, 0.3, 0.3, 1.0],
                    metallicFactor=0.8, 
                    roughnessFactor=0.8 
                )

        tri_mesh = trimesh.Trimesh(vertices=mesh_copy.v, faces=mesh_copy.f, vertex_colors=rgb_per_v)
        render_mesh = pyrender.Mesh.from_trimesh(tri_mesh, material=primitive_material,smooth=True)
    else:
        intensity = 0.5
        tri_mesh = trimesh.Trimesh(vertices=mesh_copy.v, faces=mesh_copy.f, vertex_colors=rgb_per_v)
        render_mesh = pyrender.Mesh.from_trimesh(tri_mesh, smooth=True)

    # scene = pyrender.Scene(ambient_light=[.2, .2, .2], bg_color=[0, 0, 0])
    scene = pyrender.Scene(ambient_light=[.2, .2, .2], bg_color=[255, 255, 255])

    camera = pyrender.IntrinsicsCamera(fx=camera_params['f'][0],
                                      fy=camera_params['f'][1],
                                      cx=camera_params['c'][0],
                                      cy=camera_params['c'][1],
                                      znear=frustum['near'],
                                      zfar=frustum['far'])

    scene.add(render_mesh, pose=np.eye(4))

    camera_pose = np.eye(4)
    camera_pose[:3,3] = np.array([0, 0, 1.0-z_offset])
    scene.add(camera, pose=[[1, 0, 0, 0],
                            [0, 1, 0, 0],
                            [0, 0, 1, 1],
                            [0, 0, 0, 1]])

    angle = np.pi / 6.0
    pos = camera_pose[:3,3]
    light_color = np.array([1., 1., 1.])
    light = pyrender.DirectionalLight(color=light_color, intensity=intensity)

    light_pose = np.eye(4)
    light_pose[:3,3] = pos
    scene.add(light, pose=light_pose.copy())
    
    light_pose[:3,3] = cv2.Rodrigues(np.array([angle, 0, 0]))[0].dot(pos)
    scene.add(light, pose=light_pose.copy())

    light_pose[:3,3] =  cv2.Rodrigues(np.array([-angle, 0, 0]))[0].dot(pos)
    scene.add(light, pose=light_pose.copy())

    light_pose[:3,3] = cv2.Rodrigues(np.array([0, -angle, 0]))[0].dot(pos)
    scene.add(light, pose=light_pose.copy())

    light_pose[:3,3] = cv2.Rodrigues(np.array([0, angle, 0]))[0].dot(pos)
    scene.add(light, pose=light_pose.copy())

    flags = pyrender.RenderFlags.SKIP_CULL_FACES
    # try:
    r = pyrender.OffscreenRenderer(viewport_width=frustum['width'], viewport_height=frustum['height'])
    color, _ = r.render(scene, flags=flags)
    # except:
    #     print('pyrender: Failed rendering frame')
    #     color = np.zeros((frustum['height'], frustum['width'], 3), dtype='uint8')

    return color[..., ::-1]

def render_frame(args):
    predicted_vertice, f, center,  template_type = args
    render_mesh = Mesh(predicted_vertice, f)
    pred_img = render_mesh_helper(render_mesh, center, template_type=template_type)
    pred_img = pred_img.astype(np.uint8)
    return pred_img

def animate(vertices: np.array, wav_path: str, file_name: str, ply: str, fps: int = 25, vertice_gt: np.array = None, use_tqdm: bool = False, multi_process = False):
    """
    Animate the predicted vertices with the synchronized audio and save the video to the output directory.
    Args:
        vertices: (num_frames, num_vertices*3)
        wav_path: path to wav file
        file_name: name of the output file
        ply: path to the ply file
        fps: frames per second
        use_tqdm: whether to use tqdm to show the progress
        vertice_gt: (num_frames, num_vertices*3)
        template: template to use, can be "flame" or "biwi"
    """
    # make output dir
    output_dir = os.path.dirname(file_name)
    os.makedirs(output_dir, exist_ok=True)

    template = Mesh(filename=ply)
    # determine biwi or flame
    if "FLAME" in ply:
        template_type = "flame"
    elif "BIWI" in ply:
        template_type = "biwi"
    else:
        raise ValueError("Template type not recognized, please use either BIWI or FLAME")

    # reshape vertices
    predicted_vertices = vertices.reshape(-1, vertices.shape[1]//3, 3) if vertices.ndim < 3 else vertices

    num_frames = predicted_vertices.shape[0]
    if vertice_gt is not None:
        vertice_gt = vertice_gt.reshape(-1, vertice_gt.shape[1]//3, 3) if vertice_gt.ndim < 3 else vertice_gt
        num_frames = np.where(np.sum(vertice_gt, axis=(1, 2)) != 0)[0][-1] + 1 # find the number of frames where the vertices are not all zeros

    tmp_video_file = tempfile.NamedTemporaryFile('w', suffix='.mp4', dir=output_dir)
    center = np.mean(predicted_vertices[0], axis=0)


    # make animation
    if multi_process:

        from multiprocessing import Pool, cpu_count
        from itertools import cycle
        # get maximum num of process
        frames = []
        max_processes = cpu_count()
        with Pool(processes=max_processes) as pool:
            args = [(
                predicted_vertice,
                template.f,
                center,
                template_type
            ) for predicted_vertice in predicted_vertices]

            for pred_img in pool.imap(render_frame, tqdm(args)):
                frames.append(pred_img)

        if vertice_gt is not None:
            frames_gt = []
            with Pool(processes=max_processes) as pool:
                args = [(
                    gt_vertice,
                    template.f,
                    center,
                    template_type
                ) for gt_vertice in vertice_gt]
                
                for gt_img in pool.imap(render_frame, tqdm(args)):
                    frames_gt.append(gt_img)

            # concat two videos
            frames_final = []
            for i in range(num_frames):
                frames_final.append(np.concatenate([frames_gt[i], frames[i]], axis=1))
            frames = frames_final

    else:
        frames = []
        for i_frame in tqdm(range(num_frames)) if use_tqdm else range(num_frames):
            render_mesh = Mesh(predicted_vertices[i_frame], template.f)
            pred_img = render_mesh_helper(render_mesh, center, template_type=template_type)
            pred_img = pred_img.astype(np.uint8)
            frames.append(pred_img)

        if vertice_gt is not None:
            frames_gt = []
            for i_frame in tqdm(range(num_frames)) if use_tqdm else range(num_frames):
                render_mesh = Mesh(vertice_gt[i_frame], template.f)
                pred_img = render_mesh_helper(render_mesh, center)
                pred_img = pred_img.astype(np.uint8)
                frames_gt.append(pred_img)
        
            # concat two videos
            frames_final = []
            for i in range(num_frames):
                frames_final.append(np.concatenate([frames_gt[i], frames[i]], axis=1))
            frames = frames_final

    imageio.mimsave(tmp_video_file.name, frames, fps = fps)

    cmd = " ".join(['ffmpeg', '-hide_banner -loglevel error', '-y', '-i', tmp_video_file.name, '-i', wav_path, '-c:v copy -c:a aac', '-pix_fmt yuv420p -qscale 0',file_name, ])
    cmd = " ".join(['ffmpeg', '-i', tmp_video_file.name, '-i', wav_path, '-c:v copy -c:a aac', '-pix_fmt yuv420p -qscale 0',file_name,'-y'])
    
    os.system(cmd)
    tmp_dir = tempfile.gettempdir() # check if the wav file is in the tmp dir
    if os.path.exists(wav_path) and tmp_dir in wav_path: 
        os.remove(wav_path)

    print(f"Video saved to {file_name}")


cfg = get_cfg_defaults()
config = cfg
flame = FLAME(cfg).to('cuda:0')
# mica = util.find_model_using_name(model_dir='micalib.models', model_name=config.model.name)(config, 'cuda:0')
raster_settings = RasterizationSettings(
            image_size=torch.tensor([512]),
            faces_per_pixel=1,
            cull_backfaces=True,
            perspective_correct=True
        )
lights = PointLights(
            device='cuda:0',
            location=((0.0, 0.0, 5.0),),
            ambient_color=((0.5, 0.5, 0.5),),
            diffuse_color=((0.5, 0.5, 0.5),)
        )
mesh_rasterizer = MeshRasterizer(raster_settings=raster_settings)
debug_renderer = MeshRenderer(
            rasterizer=mesh_rasterizer,
            shader=SoftPhongShader(device='cuda:0', lights=lights)
        )


def render_shape(vertices, faces=None, white=True,cameras=None):
    B = vertices.shape[0]
    V = vertices.shape[1]
    if faces is None:
        faces = flame.faces
        faces = faces.cuda().repeat(B, 1, 1)
    if not white:
        verts_rgb = torch.from_numpy(np.array([80, 140, 200]) / 255.).cuda().float()[None, None, :].repeat(B, V, 1)
    else:
        verts_rgb = torch.from_numpy(np.array([1.0, 1.0, 1.0])).cuda().float()[None, None, :].repeat(B, V, 1)
    textures = TexturesVertex(verts_features=verts_rgb.cuda())
    meshes_world = Meshes(verts=[vertices[i] for i in range(B)], faces=[faces[i] for i in range(B)], textures=textures)

    blend = BlendParams(background_color=(1.0, 1.0, 1.0))

    fragments = mesh_rasterizer(meshes_world, cameras=cameras)
    rendering = debug_renderer.shader(fragments, meshes_world, cameras=cameras, blend_params=blend)
    rendering = rendering.permute(0, 3, 1, 2).detach()
    return rendering[:, 0:3, :, :]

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


def _load_shape_params(npz_path):
    params = np.load(npz_path)
    shape = _get_param(params, ["shape_params", "shape"])
    if shape is None:
        raise KeyError(f"Missing shape params in {npz_path}")
    shape = _squeeze_param(shape)
    shape_100 = shape[0, :100]
    pad = 200 if shape_100.shape[0] >= 100 else max(0, 300 - shape_100.shape[0])
    shape_300 = np.concatenate([shape_100, np.zeros((pad,), dtype=shape_100.dtype)], axis=0)
    if shape_300.shape[0] < 300:
        shape_300 = np.pad(shape_300, (0, 300 - shape_300.shape[0]), mode='constant')
    return shape_300[:300]


def _safe_savgol(seq, window=7, poly=2):
    if seq.shape[0] < window:
        return seq
    return savgol_filter(seq, window, poly, axis=0)


def _parse_pred_name(file_name):
    base = os.path.splitext(os.path.basename(file_name))[0]
    if "__" not in base:
        return None, None
    conv_id, speaker_id = base.split("__", 1)
    return conv_id, speaker_id


def main():
    parser = argparse.ArgumentParser(description="Render DualTalk predictions")
    parser.add_argument("--data_root", type=str, default="/home/caizhuoqiang/Data", help="dataset root")
    parser.add_argument("--data_json", type=str, default="dataset_jsons/seamless_mini.json", help="dataset json (relative to data_root unless absolute)")
    parser.add_argument("--result_path", type=str, default="./result_DualTalk", help="prediction folder")
    parser.add_argument("--ply_path", type=str, default="./render/flame/FLAME_sample.ply", help="template ply path")
    parser.add_argument("--fps", type=int, default=30, help="render fps")
    args = parser.parse_args()

    json_path = _resolve_path(args.data_root, args.data_json)
    dataset = _load_json(json_path)
    meta_index = {}
    for conv_id, conv_meta in dataset.items():
        for speaker_id, meta in conv_meta.items():
            meta_index[(conv_id, speaker_id)] = meta

    os.makedirs(args.result_path, exist_ok=True)

    for fname in os.listdir(args.result_path):
        if not fname.endswith(".npy"):
            continue
        conv_id, speaker_id = _parse_pred_name(fname)
        if conv_id is None:
            print("skip", fname, "unexpected name")
            continue
        meta = meta_index.get((conv_id, speaker_id))
        if meta is None:
            print("skip", fname, "not found in dataset json")
            continue

        npy_path = os.path.join(args.result_path, fname)
        pred = np.load(npy_path)
        if pred.ndim == 1:
            pred = pred.reshape(1, -1)
        if pred.shape[1] < 54:
            print("skip", fname, "unexpected blendshape dim", pred.shape[1])
            continue

        wav_path = _resolve_path(args.data_root, meta.get("audio_path"))
        flame_path = _resolve_path(args.data_root, meta.get("flame_coeff_save_path"))
        if wav_path is None or flame_path is None:
            print("skip", fname, "missing audio or flame path")
            continue
        if not (os.path.exists(wav_path) and os.path.exists(flame_path)):
            print("skip", fname, "missing files on disk")
            continue

        file_name = os.path.join(args.result_path, f"{conv_id}__{speaker_id}_render.mp4")
        if os.path.exists(file_name):
            print("skip", file_name)
            continue

        shape_300 = _load_shape_params(flame_path)
        num_frames = pred.shape[0]
        shape_params = torch.from_numpy(shape_300).float().cuda().unsqueeze(0).repeat(num_frames, 1)

        exp = pred[:, :50]
        exp = np.hstack((exp, np.zeros((exp.shape[0], 50), dtype=exp.dtype)))
        jaw_1d = pred[:, 50:51]
        jaw = np.concatenate([jaw_1d, np.zeros((jaw_1d.shape[0], 2), dtype=jaw_1d.dtype)], axis=1)
        neck = _safe_savgol(pred[:, 51:54], 7, 2)

        exp = torch.from_numpy(exp).float().cuda()
        jaw = torch.from_numpy(jaw).float().cuda()
        jaw = matrix_to_rotation_6d(axis_angle_to_matrix(jaw))
        neck = torch.from_numpy(neck).float().cuda()
        neck = matrix_to_rotation_6d(axis_angle_to_matrix(neck))

        vertices, _, _ = flame(
            shape_params=shape_params,
            expression_params=exp,
            neck_pose_params=neck,
            eye_pose_params=None,
            jaw_pose_params=jaw,
            eyelid_params=None
        )

        animate(vertices.cpu().numpy(), wav_path, file_name, args.ply_path, fps=args.fps, vertice_gt=None, use_tqdm=True, multi_process=True)


if __name__ == "__main__":
    main()
