# OpenPI - Physical Intelligence Open Source Robotics Models

## Project Overview

OpenPI is an open-source repository developed by the Physical Intelligence team that contains vision-language-action (VLA) models for robotics applications. The project includes three main models:

- **π₀ model**: A flow-based vision-language-action model
- **π₀-FAST model**: An autoregressive VLA based on the FAST action tokenizer
- **π₀.₅ model**: An upgraded version of π₀ with better open-world generalization using knowledge insulation

The models are pre-trained on 10k+ hours of robot data and can be used out-of-the-box or fine-tuned on custom datasets. The project provides support for JAX and PyTorch implementations, with PyTorch support added in September 2025.

## Architecture

The project is organized into several core modules:

- **models**: Contains model implementations (JAX and PyTorch versions)
- **models_pytorch**: PyTorch implementations of the models
- **policies**: Robot-specific policy implementations (ALOHA, DROID, LIBERO, etc.)
- **training**: Training configurations and utilities
- **transforms**: Data transformation pipeline for preprocessing and postprocessing
- **serving**: Policy serving infrastructure
- **shared**: Shared utilities and common components

### Key Components:

1. **Model Interface**: `BaseModel` and `BaseModelConfig` define the core interface with methods for loss computation and action sampling
2. **Data Processing**: Transform pipeline handles normalization, tokenization, and data repacking
3. **Policy System**: `Policy` class orchestrates the entire inference pipeline with input/output transforms
4. **Training Pipeline**: Comprehensive training infrastructure with FSDP support and checkpointing

## Building and Running

### Installation

Prerequisites:
- Ubuntu 22.04
- NVIDIA GPU (requirements vary by mode - 8GB for inference, 22.5GB+ for fine-tuning)
- uv for dependency management

```bash
# Clone with submodules
git clone --recurse-submodules git@github.com:Physical-Intelligence/openpi.git

# Install dependencies
GIT_LFS_SKIP_SMUDGE=1 uv sync
GIT_LFS_SKIP_SMUDGE=1 uv pip install -e .
```

### Running Inference

```python
from openpi.training import config as _config
from openpi.policies import policy_config
from openpi.shared import download

config = _config.get_config("pi05_droid")
checkpoint_dir = download.maybe_download("gs://openpi-assets/checkpoints/pi05_droid")

# Create a trained policy
policy = policy_config.create_trained_policy(config, checkpoint_dir)

# Run inference
example = {
    "observation/exterior_image_1_left": ...,
    "observation/wrist_image_left": ...,
    ...
    "prompt": "pick up the fork"
}
action_chunk = policy.infer(example)["actions"]
```

### Fine-tuning

1. Convert data to LeRobot format (example provided for LIBERO)
2. Define training configuration
3. Compute normalization statistics
4. Run training

```bash
# Compute normalization statistics
uv run scripts/compute_norm_stats.py --config-name pi05_libero

# Run training
XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 uv run scripts/train.py pi05_libero --exp-name=my_experiment --overwrite

# Serve trained policy
uv run scripts/serve_policy.py policy:checkpoint --policy.config=pi05_libero --policy.dir=checkpoints/pi05_libero/my_experiment/20000
```

## Development Conventions

- **Code Style**: Uses Ruff linter with line-length of 120
- **Type Checking**: Extensive use of type hints and jaxtyping for array shapes
- **Configuration**: Uses tyro for command-line interfaces with predefined configs
- **Testing**: Includes pytest with manual markers for tests that should be run manually
- **Dependencies**: Managed via uv with specific version constraints

## Key Features

1. **Multi-framework Support**: JAX and PyTorch implementations
2. **Robot Agnostic**: Support for various robot platforms (ALOHA, DROID, Panda, UR5)
3. **Flexible Training**: Full fine-tuning, LoRA, and knowledge insulation capabilities
4. **Scalable Training**: FSDP support for large-scale training
5. **Remote Inference**: Websocket-based remote inference for deployment on resource-constrained robots
6. **Comprehensive Examples**: Multiple example configurations for different robots and tasks

## PyTorch Support

Added in September 2025, PyTorch implementations provide:
- π₀ and π₀.₅ model support (π₀-FAST not supported yet)
- Single and multi-GPU training with DDP
- Model conversion utilities from JAX to PyTorch
- Same API interface as JAX versions

## Notable Files

- `src/openpi/training/config.py`: Contains all training configurations
- `src/openpi/policies/policy_config.py`: Policy creation interface
- `src/openpi/transforms.py`: Data transformation pipeline
- `scripts/train.py`: Training script implementation
- `examples/libero/convert_libero_data_to_lerobot.py`: Example data conversion script

## Model Checkpoints

The project provides several pre-trained checkpoints:
- Base models for fine-tuning (π₀, π₀-FAST, π₀.₅)
- Expert models for direct inference (DROID, ALOHA tasks, LIBERO)
- Automatically downloaded from Google Cloud Storage and cached locally