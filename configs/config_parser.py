#!/usr/bin/env python3
"""
Configuration parser for DualTalk training and inference scripts.
This script provides a reliable way to parse YAML configuration files.
"""

import yaml
import argparse
import sys
import os

def load_config(config_path):
    """Load YAML configuration file."""
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    return config

def get_train_command_args(config):
    """Extract training command arguments from config."""
    args = []

    # Data settings
    data_config = config.get('data', {})
    if 'data_root' in data_config:
        args.extend(['--data_root', data_config['data_root']])

    # For training, we need to disable val/test if not configured
    # by setting data_json to None (empty string) to prevent fallback to default
    if 'train_jsons' in data_config and data_config['train_jsons']:
        args.extend(['--train_json', data_config['train_jsons'][0]])
    else:
        # If no train_jsons, use data_json as train
        args.extend(['--data_json', ''])

    if 'val_jsons' in data_config and data_config['val_jsons']:
        args.extend(['--val_json', data_config['val_jsons'][0]])
    # If no val_jsons, don't set val_json to disable validation

    if 'test_jsons' in data_config and data_config['test_jsons']:
        args.extend(['--test_json', data_config['test_jsons'][0]])
    # If no test_jsons, don't set test_json to disable testing


    # Model settings
    model_config = config.get('model', {})
    if 'scale' in model_config:
        args.extend(['--scale', model_config['scale']])
    if 'blendshape_dim' in model_config:
        args.extend(['--blendshape_dim', str(model_config['blendshape_dim'])])
    if 'feature_dim' in model_config:
        args.extend(['--feature_dim', str(model_config['feature_dim'])])

    # Training settings
    training_config = config.get('training', {})
    if 'max_epoch' in training_config:
        args.extend(['--max_epoch', str(training_config['max_epoch'])])
    if 'batch_size' in training_config:
        args.extend(['--batch_size', str(training_config['batch_size'])])
    if 'lr' in training_config:
        args.extend(['--lr', str(training_config['lr'])])
    if 'fps' in training_config:
        args.extend(['--fps', str(training_config['fps'])])
    if 'audio_sr' in training_config:
        args.extend(['--audio_sr', str(training_config['audio_sr'])])
    if 'segment_frames' in training_config:
        args.extend(['--segment_frames', str(training_config['segment_frames'])])
    if 'max_seq_len' in training_config:
        args.extend(['--max_seq_len', str(training_config['max_seq_len'])])
    if 'num_workers' in training_config:
        args.extend(['--num_workers', str(training_config['num_workers'])])
    if 'grad_clip' in training_config:
        args.extend(['--grad_clip', str(training_config['grad_clip'])])
    if training_config.get('debug_stats'):
        args.append('--debug_stats')
    if 'debug_interval' in training_config:
        args.extend(['--debug_interval', str(training_config['debug_interval'])])

    # Device settings
    if 'device' in config:
        args.extend(['--device', config['device']])

    # Experiment settings
    experiment_config = config.get('experiment', {})
    if 'save_path' in experiment_config:
        args.extend(['--save_path', experiment_config['save_path']])
    if 'tb_log_dir' in experiment_config:
        args.extend(['--tb_log_dir', experiment_config['tb_log_dir']])

    return args

def get_infer_command_args(config):
    """Extract inference command arguments from config."""
    args = []

    # Data settings
    data_config = config.get('data', {})
    if 'data_root' in data_config:
        args.extend(['--data_root', data_config['data_root']])

    if 'test_jsons' in data_config and data_config['test_jsons']:
        args.extend(['--test_json', data_config['test_jsons'][0]])

    # Model settings
    model_config = config.get('model', {})
    if 'scale' in model_config:
        args.extend(['--scale', model_config['scale']])
    if 'blendshape_dim' in model_config:
        args.extend(['--blendshape_dim', str(model_config['blendshape_dim'])])
    if 'feature_dim' in model_config:
        args.extend(['--feature_dim', str(model_config['feature_dim'])])
    if 'save_path' in model_config:
        args.extend(['--save_path', model_config['save_path']])
    if 'model_file' in model_config:
        args.extend(['--model_file', model_config['model_file']])
    if 'model_file' in model_config:
        args.extend(['--model_file', model_config['model_file']])

    # Inference settings
    inference_config = config.get('inference', {})
    if 'device' in inference_config:
        args.extend(['--device', inference_config['device']])
    if 'fps' in inference_config:
        args.extend(['--fps', str(inference_config['fps'])])
    if 'audio_sr' in inference_config:
        args.extend(['--audio_sr', str(inference_config['audio_sr'])])
    if 'segment_frames' in inference_config:
        args.extend(['--segment_frames', str(inference_config['segment_frames'])])
    if 'num_workers' in inference_config:
        args.extend(['--num_workers', str(inference_config['num_workers'])])
    if inference_config.get('debug_stats'):
        args.append('--debug_stats')

    # Experiment settings
    experiment_config = config.get('experiment', {})
    if 'result_path' in experiment_config:
        args.extend(['--result_path', experiment_config['result_path']])

    return args

def main():
    parser = argparse.ArgumentParser(description='Parse DualTalk configuration files')
    parser.add_argument('--config', type=str, required=True, help='Path to YAML config file')
    parser.add_argument('--mode', type=str, choices=['train', 'infer'], required=True,
                       help='Mode: train or infer')
    parser.add_argument('--print', action='store_true', help='Print parsed configuration')

    args = parser.parse_args()

    try:
        config = load_config(args.config)

        if args.print:
            print("Loaded configuration:")
            print(yaml.dump(config, default_flow_style=False, indent=2))

        if args.mode == 'train':
            cmd_args = get_train_command_args(config)
        else:  # infer
            cmd_args = get_infer_command_args(config)

        # Print command arguments
        print(' '.join(cmd_args))

    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

if __name__ == '__main__':
    main()
