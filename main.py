#-*- coding : utf-8-*-
import time
import numpy as np
import argparse
from tqdm import tqdm
import os, shutil
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
from dataset_train import get_loader
from DualTalk import DualTalkModel

def _frames_to_audio_samples(num_frames, fps, audio_sr):
    return int(round(num_frames / fps * audio_sr))

def trainer(args, train_loader, dev_loader, model, optimizer, criterion, epoch, last_train, writer=None):
    save_path = args.save_path
    os.makedirs(save_path, exist_ok=True)
    
    log_file = os.path.join(save_path, 'training_log.txt')
    iteration = 0
    lr_list = []
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size = 50, gamma=0.8) #TODO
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
        hooks.append(model.synthesis_module.register_forward_hook(_cache_hook("synthesis_module")))

    def _log_debug(iteration, audio1, audio2, blendshape2, log_file, pbar=None):
        if not args.debug_stats:
            return
        if args.debug_interval <= 0:
            return
        if iteration % args.debug_interval != 0:
            return

        audio1_std = _time_std(audio1)
        audio2_std = _time_std(audio2)
        blendshape2_std = _time_std(blendshape2)

        joint_out = debug_cache.get("joint_encoder")
        audio_feat1_std = audio_feat2_std = blendshape_feat_std = None
        if isinstance(joint_out, (list, tuple)) and len(joint_out) == 3:
            audio_feat1, audio_feat2, blendshape_feat = joint_out
            audio_feat1_std = _time_std(audio_feat1)
            audio_feat2_std = _time_std(audio_feat2)
            blendshape_feat_std = _time_std(blendshape_feat)

        temporal_feat = debug_cache.get("temporal_enhancer")
        temporal_std = _time_std(temporal_feat) if temporal_feat is not None else None

        interaction_feat = debug_cache.get("interaction_module")
        interaction_std = _time_std(interaction_feat) if interaction_feat is not None else None

        synthesis_out = debug_cache.get("synthesis_module")
        synthesis_std = _time_std(synthesis_out) if synthesis_out is not None else None

        msg = (
            f"[debug] iter={iteration} "
            f"audio1_std={audio1_std:.6f} audio2_std={audio2_std:.6f} "
            f"blendshape2_std={blendshape2_std:.6f} "
            f"audio_feat1_std={audio_feat1_std:.6f} audio_feat2_std={audio_feat2_std:.6f} "
            f"blendshape_feat_std={blendshape_feat_std:.6f} "
            f"temporal_std={temporal_std:.6f} interaction_std={interaction_std:.6f} "
            f"synthesis_std={synthesis_std:.6f}"
        )
        if pbar is not None:
            pbar.write(msg)
        else:
            print(msg)
        if log_file:
            with open(log_file, 'a') as f:
                f.write(msg + "\n")

        if writer is not None:
            writer.add_scalar("debug/audio1_time_std", audio1_std, iteration)
            writer.add_scalar("debug/audio2_time_std", audio2_std, iteration)
            writer.add_scalar("debug/blendshape2_time_std", blendshape2_std, iteration)
            if audio_feat1_std is not None:
                writer.add_scalar("debug/audio_feat1_time_std", audio_feat1_std, iteration)
                writer.add_scalar("debug/audio_feat2_time_std", audio_feat2_std, iteration)
                writer.add_scalar("debug/blendshape_feat_time_std", blendshape_feat_std, iteration)
            if temporal_std is not None:
                writer.add_scalar("debug/temporal_time_std", temporal_std, iteration)
            if interaction_std is not None:
                writer.add_scalar("debug/interaction_time_std", interaction_std, iteration)
                writer.add_scalar("debug/interaction_feat_time_std", interaction_std, iteration)
            if synthesis_std is not None:
                writer.add_scalar("debug/synthesis_time_std", synthesis_std, iteration)

    debug_header = f"[debug] stats enabled={args.debug_stats} (interval={args.debug_interval})"
    print(debug_header)
    if log_file:
        with open(log_file, 'a') as f:
            f.write(debug_header + "\n")
    if args.debug_stats:
        _register_debug_hooks()

    for e in range(epoch):
        loss_log = []
        model.train()
        # Keep wav2vec encoders in eval mode when frozen
        model.joint_encoder.audio_encoder1.eval()
        model.joint_encoder.audio_encoder2.eval()
        pbar = tqdm(enumerate(train_loader),total=len(train_loader))
        optimizer.zero_grad()

        for i, (file_name, audio1, audio2, exp1, jawpose1, neck1, exp2, jawpose2, neck2) in pbar:
            iteration += 1
            audio1 = audio1.float().to(args.device)
            audio2 = audio2.float().to(args.device)
            exp1 = exp1.float().to(args.device) #[bs,frames,52]
            jawpose1 = jawpose1.float().to(args.device)
            neck1 = neck1.float().to(args.device)
            exp2 = exp2.float().to(args.device)
            jawpose2 = jawpose2.float().to(args.device)
            neck2 = neck2.float().to(args.device)
            if exp1.shape[1] > args.max_seq_len:
                exp1 = exp1[:,:args.max_seq_len,:]
                jawpose1 = jawpose1[:,:args.max_seq_len,:]
                neck1 = neck1[:,:args.max_seq_len,:]
                audio1 = audio1[:, :_frames_to_audio_samples(args.max_seq_len, args.fps, args.audio_sr)]
            if exp2.shape[1] > args.max_seq_len:
                exp2 = exp2[:,:args.max_seq_len,:]
                jawpose2 = jawpose2[:,:args.max_seq_len,:]
                neck2 = neck2[:,:args.max_seq_len,:]
                audio2 = audio2[:, :_frames_to_audio_samples(args.max_seq_len, args.fps, args.audio_sr)]
            blendshape1 = torch.cat((exp1, jawpose1, neck1), dim=2)
            blendshape2 = torch.cat((exp2, jawpose2, neck2), dim=2)
            debug_cache.clear()
            bs_output = model(audio1,audio2,blendshape2)
            length = min(bs_output.shape[1],blendshape1.shape[1])
            bs_output = bs_output[:,:length,:]
            blendshape1 = blendshape1[:,:length,:]
            _log_debug(iteration, audio1, audio2, blendshape2, log_file, pbar=pbar)
            loss1 = criterion(bs_output[:,:,:50], blendshape1[:,:,:50])
            loss_jaw = criterion(bs_output[:, :, 50:51], blendshape1[:, :, 50:51])
            loss_neck = criterion(bs_output[:, :, 51:54], blendshape1[:, :, 51:54])
            gt_vel = blendshape1[:,1:, :] - blendshape1[:,:-1, :]
            pred_vel = bs_output[:,1:, :] - bs_output[:,:-1, :]
            loss3 = criterion(pred_vel, gt_vel)
            loss = torch.mean(loss1+loss_jaw+loss_neck+loss3)
            optimizer.zero_grad()
            loss.backward()
            loss_log.append(loss.item())
            if writer is not None:
                writer.add_scalar("train/loss_iter", loss.item(), iteration)
                writer.add_scalar("train/exp_loss_iter", loss1.item(), iteration)
                writer.add_scalar("train/jaw_loss_iter", loss_jaw.item(), iteration)
                writer.add_scalar("train/neck_loss_iter", loss_neck.item(), iteration)
                writer.add_scalar("train/vel_loss_iter", loss3.item(), iteration)
            if i % args.gradient_accumulation_steps == 0:
                if args.grad_clip and args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()
                optimizer.zero_grad()
            pbar.set_description("(Epoch {}, iteration {}) TRAIN LOSS:{:.7f} EXP LOSS:{:.4f} JAW LOSS:{:.4f} NECK LOSS:{:.4f} VELOCITY LOSS:{:.4f} LR:{:.7f}".format((e+1+last_train), iteration ,np.mean(loss_log),loss1.item(),loss_jaw.item(),loss_neck.item(),loss3.item(),scheduler.get_last_lr()[0]))

        epoch_train_loss = float(np.mean(loss_log)) if loss_log else 0.0
        if dev_loader is not None:
            val_loss_log = []
            model.eval()
            with torch.no_grad():
                for file_name, audio1, audio2, exp1, jawpose1, neck1, exp2, jawpose2, neck2 in dev_loader:
                    audio1 = audio1.float().to(args.device)
                    audio2 = audio2.float().to(args.device)
                    exp1 = exp1.float().to(args.device)
                    jawpose1 = jawpose1.float().to(args.device)
                    neck1 = neck1.float().to(args.device)
                    exp2 = exp2.float().to(args.device)
                    jawpose2 = jawpose2.float().to(args.device)
                    neck2 = neck2.float().to(args.device)
                    if exp1.shape[1] > args.max_seq_len:
                        exp1 = exp1[:,:args.max_seq_len,:]
                        jawpose1 = jawpose1[:,:args.max_seq_len,:]
                        neck1 = neck1[:,:args.max_seq_len,:]
                        audio1 = audio1[:, :_frames_to_audio_samples(args.max_seq_len, args.fps, args.audio_sr)]
                    if exp2.shape[1] > args.max_seq_len:
                        exp2 = exp2[:,:args.max_seq_len,:]
                        jawpose2 = jawpose2[:,:args.max_seq_len,:]
                        neck2 = neck2[:,:args.max_seq_len,:]
                        audio2 = audio2[:, :_frames_to_audio_samples(args.max_seq_len, args.fps, args.audio_sr)]
                    blendshape1 = torch.cat((exp1, jawpose1, neck1), dim=2)
                    blendshape2 = torch.cat((exp2, jawpose2, neck2), dim=2)
                    bs_output = model(audio1,audio2,blendshape2)
                    length = min(bs_output.shape[1],blendshape1.shape[1])
                    bs_output = bs_output[:,:length,:]
                    blendshape1 = blendshape1[:,:length,:]
                    val_exp = criterion(bs_output[:,:,:50], blendshape1[:,:,:50])
                    val_jaw = criterion(bs_output[:, :, 50:51], blendshape1[:, :, 50:51])
                    val_neck = criterion(bs_output[:, :, 51:54], blendshape1[:, :, 51:54])
                    val_loss_log.append(val_exp.item()+val_jaw.item()+val_neck.item())

            epoch_val_loss = float(np.mean(val_loss_log)) if val_loss_log else 0.0
            print("epoch {} val all loss:{:.7f}, exp loss: {:.7f}, jaw loss: {:.7f}, neck loss: {:.7f}".format(e+1, epoch_val_loss, val_exp.item(), val_jaw.item(), val_neck.item()))
            if writer is not None:
                writer.add_scalar("train/loss_epoch", epoch_train_loss, e + 1 + last_train)
                writer.add_scalar("val/loss_epoch", epoch_val_loss, e + 1 + last_train)
                writer.add_scalar("val/exp_loss_epoch", val_exp.item(), e + 1 + last_train)
                writer.add_scalar("val/jaw_loss_epoch", val_jaw.item(), e + 1 + last_train)
                writer.add_scalar("val/neck_loss_epoch", val_neck.item(), e + 1 + last_train)
                writer.add_scalar("lr", scheduler.get_last_lr()[0], e + 1 + last_train)
        else:
            print("epoch {}: no validation data".format(e+1))

        scheduler.step()
        lr_list.append(scheduler.get_last_lr())
        if (e%50 ==0 and e>=1):
        # if (e%1 ==0 and e>=1):

            torch.save(model.state_dict(), os.path.join(save_path, "model_{}.pth".format(e+last_train)))
            print("Model saved at epoch {}".format(e+last_train))
        
        with open(log_file, 'a') as f:
            log_str = f"Epoch {e+1+last_train}, " \
                      f"Train Loss: {epoch_train_loss:.7f}, " \
                      f"Train Exp Loss: {loss1.item():.7f}, " \
                      f"Train Jaw Loss: {loss_jaw.item():.7f}, " \
                      f"Train Neck Loss: {loss_neck.item():.7f}, "
            if dev_loader is not None:
                log_str += f"Val Loss: {epoch_val_loss:.7f}, " \
                          f"Val Exp Loss: {val_exp.item():.7f}, " \
                          f"Val Jaw Loss: {val_jaw.item():.7f}, " \
                          f"Val Neck Loss: {val_neck.item():.7f}, "
            log_str += f"Learning Rate: {scheduler.get_last_lr()[0]:.7f}\n"
            f.write(log_str)
    
    # Save the final model
    torch.save(model.state_dict(), os.path.join(save_path, "DualTalk.pth"))
    print("Final model saved at {}".format(os.path.join(save_path, "DualTalk.pth")))

    return model


def main():
    parser = argparse.ArgumentParser(description='DualTalk: Dual-Speaker Interaction for 3D Talking Head Conversations')
    parser.add_argument("--lr", type=float, default=0.0001, help='learning rate')
    parser.add_argument("--data_root", type=str, default="/home/caizhuoqiang/Data", help="dataset root")
    parser.add_argument("--data_json", type=str, default="dataset_jsons/seamless_mini.json", help="dataset json (relative to data_root unless absolute)")
    parser.add_argument("--train_json", type=str, default=None, help="train json path (overrides data_json)")
    parser.add_argument("--val_json", type=str, default=None, help="val json path (overrides data_json)")
    parser.add_argument("--test_json", type=str, default=None, help="test json path (overrides data_json)")
    parser.add_argument("--train_split", type=str, default=None, help="optional split filter for train")
    parser.add_argument("--val_split", type=str, default=None, help="optional split filter for val")
    parser.add_argument("--test_split", type=str, default=None, help="optional split filter for test")
    parser.add_argument("--fps", type=int, default=30, help="dataset fps")
    parser.add_argument("--audio_sr", type=int, default=16000, help="wav2vec input sample rate (audio will be resampled)")
    parser.add_argument("--segment_frames", type=int, default=200, help="segment length in frames for training")
    parser.add_argument("--seed", type=int, default=6666, help='random seed')
    parser.add_argument("--scale",type=str, default="large",help="large or base")
    parser.add_argument("--blendshape_dim", type=int, default=54, help="number of blendshapes: 50 exp + 1 jaw + 3 neck")
    parser.add_argument("--feature_dim", type=int, default=256, help='64 for vocaset; 128 for BIWI')
    parser.add_argument("--period", type=int, default=30, help="period in PPE")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1, help='gradient accumulation')
    parser.add_argument("--max_epoch", type=int, default=1000, help='number of epochs')
    parser.add_argument("--last_train", type=int, default=0, help='last train')
    parser.add_argument("--device", type=str, default="cuda:1", help='cuda:0 or cuda:1')
    parser.add_argument("--save_path", type=str, default="save_DualTalk", help='path of the trained models')
    parser.add_argument("--tb_log_dir", type=str, default=None, help="tensorboard log dir (default: save_path/tb)")
    parser.add_argument("--result_path", type=str, default="result_DualTalk", help='path to the predictions')
    parser.add_argument("--load_path", type=str, default=None, help='path to the trained models')
    parser.add_argument("--max_seq_len", type=int, default=1800, help='max_seq_len')
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--debug_stats", action="store_true", help="print/debug time_std stats during training")
    parser.add_argument("--debug_interval", type=int, default=100, help="log debug stats every N iterations")
    parser.add_argument("--grad_clip", type=float, default=0.0, help="max grad norm (0 to disable)")

    args = parser.parse_args()
    tb_log_dir = args.tb_log_dir or os.path.join(args.save_path, "tb")
    os.makedirs(tb_log_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=tb_log_dir)

    model = DualTalkModel(args)
    model = model.to(args.device)
    dataset = get_loader(args)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr)
    model = trainer(args, dataset['train'], dataset['val'], model, optimizer, criterion, args.max_epoch, args.last_train, writer=writer)
    writer.close()

if __name__ == "__main__":
    main()
