#!/bin/bash

# DualTalk Inference Script
# This script sets up the environment and runs inference with the specified configuration

set -e  # Exit on any error

# Configuration
CONFIG_FILE="configs/infer_config.yaml"
CONDA_ENV="diffposetalk_cu128"
VERBOSE=${VERBOSE:-false}  # Set to true to show detailed output

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Function to print colored output
print_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Check if config file exists
if [ ! -f "$CONFIG_FILE" ]; then
    print_error "Configuration file $CONFIG_FILE not found!"
    exit 1
fi

print_info "Starting DualTalk inference..."
print_info "Configuration file: $CONFIG_FILE"
print_info "Conda environment: $CONDA_ENV"

# Activate conda environment
print_info "Activating conda environment: $CONDA_ENV"
eval "$(conda shell.bash hook)" >/dev/null 2>&1
conda activate "$CONDA_ENV" >/dev/null 2>&1

# Check if activation was successful
if [ "$CONDA_DEFAULT_ENV" != "$CONDA_ENV" ]; then
    print_error "Failed to activate conda environment: $CONDA_ENV"
    exit 1
fi

print_success "Conda environment activated successfully"

# Parse YAML config file using Python script
if [ "$VERBOSE" = true ]; then
    print_info "Parsing configuration file: $CONFIG_FILE"
    CMD_ARGS=$(python configs/config_parser.py --config "$CONFIG_FILE" --mode infer)
else
    CMD_ARGS=$(python configs/config_parser.py --config "$CONFIG_FILE" --mode infer 2>/dev/null)
fi

if [ $? -ne 0 ]; then
    print_error "Failed to parse configuration file"
    exit 1
fi

if [ "$VERBOSE" = true ]; then
    print_info "Parsed command arguments: $CMD_ARGS"
else
    print_info "Configuration parsed successfully"
fi

# Resolve paths from config for checks and logging
SAVE_PATH=$(python - <<PY
import yaml
cfg = yaml.safe_load(open("$CONFIG_FILE"))
print(cfg.get("model", {}).get("save_path", "save_DualTalk"))
PY
)

MODEL_FILE=$(python - <<PY
import yaml
cfg = yaml.safe_load(open("$CONFIG_FILE"))
print(cfg.get("model", {}).get("model_file", "DualTalk.pth"))
PY
)

RESULT_PATH=$(python - <<PY
import yaml
cfg = yaml.safe_load(open("$CONFIG_FILE"))
print(cfg.get("experiment", {}).get("result_path", "result_DualTalk"))
PY
)

# Check if model exists
if [[ "$MODEL_FILE" = /* ]]; then
    CKPT_PATH="$MODEL_FILE"
else
    CKPT_PATH="$SAVE_PATH/$MODEL_FILE"
fi

if [ ! -f "$CKPT_PATH" ]; then
    print_error "Model checkpoint not found: $CKPT_PATH"
    print_error "Please run training first or check the save_path and model_file in config."
    exit 1
fi

print_info "Found model checkpoint: $CKPT_PATH"

# Set environment variables for better PyTorch performance
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Run inference
print_info "Starting inference..."
python test.py $CMD_ARGS

# Check exit code
if [ $? -eq 0 ]; then
    print_success "Inference completed successfully!"
else
    print_error "Inference failed!"
    exit 1
fi

print_info "Inference results saved to: $RESULT_PATH"
print_info "Output format: FlowTalker-compatible (conversation_id/speaker_id/0.npy + timing.json)"
