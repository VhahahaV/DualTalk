# DualTalk Training and Inference Configuration

This directory contains configuration files and scripts for training and running inference with the DualTalk model.

## Configuration Files

### `train_config.yaml`
Contains all hyperparameters and settings for training the DualTalk model. Key sections:

- **experiment**: Experiment name, random seed, save paths
- **data**: Data root directory and JSON file paths for training/validation
- **model**: Model architecture settings (scale, dimensions, etc.)
- **training**: Training hyperparameters (epochs, batch size, learning rate, etc.)
- **loss**: Loss function settings
- **device**: GPU device specification
- **flame**: FLAME model settings for inference

### `infer_config.yaml`
Contains settings for running inference with a trained DualTalk model. Key sections:

- **experiment**: Experiment name and result output path
- **data**: Data root directory and JSON file paths for testing
- **model**: Model architecture settings and checkpoint path
- **inference**: Inference-specific settings
- **flame**: FLAME model settings for vertex generation

## Usage

### Training

To start training, run:

```bash
./train.sh
```

This script will:
1. Load configuration from `configs/train_config.yaml`
2. Activate the conda environment
3. Run training with specified parameters
4. Save model checkpoints and training logs

### Inference

To run inference, run:

```bash
./infer.sh
```

This script will:
1. Load configuration from `configs/infer_config.yaml`
2. Check if trained model exists
3. Activate the conda environment
4. Run inference and generate FlowTalker-compatible outputs

## Output Formats

### Training Output
- Model checkpoints: `save_DualTalk/DualTalk.pth`
- Training logs: `save_DualTalk/training_log.txt`

### Inference Output
FlowTalker-compatible format:
```
result_DualTalk/
├── V00_S0038_I00000307/
│   ├── P0059A/
│   │   ├── 0.npy          # (frames, 5023, 3) 3D vertex animation
│   │   └── timing.json    # Inference timing statistics
│   └── P0060/
│       ├── 0.npy
│       └── timing.json
```

## Customization

### Changing Data Configuration

Edit the data section in the YAML files:

```yaml
data:
  data_root: "/path/to/your/data"
  train_jsons:
    - "dataset_jsons/your_training_data.json"
```

### Changing Model Settings

Modify model parameters in the YAML files:

```yaml
model:
  scale: "large"  # or "base"
  blendshape_dim: 54
  feature_dim: 256
```

### Changing Training Parameters

Adjust training hyperparameters:

```yaml
training:
  max_epoch: 1000
  batch_size: 2
  lr: 0.0001
  device: "cuda:1"
```

## Environment Requirements

- Conda environment: `diffposetalk_cu128`
- Python packages as specified in `requirements.txt`
- FLAME model files from FlowTalker project

## Troubleshooting

1. **CUDA out of memory**: Reduce batch_size or use CPU for inference
2. **Model not found**: Ensure training completed successfully and checkpoints exist
3. **FLAME model errors**: Check FLAME file paths in config
4. **Data loading errors**: Verify data_root and JSON file paths
