<system-reminder>
This file provides guidance for CodeBuddy Code instances working in the openpi repository.
</system-reminder>

# openpi Codebase Guide

## Key Commands

### Setup
```bash
# Clone with submodules
GIT_LFS_SKIP_SMUDGE=1 uv sync
GIT_LFS_SKIP_SMUDGE=1 uv pip install -e .

# Install development dependencies
uv sync --all-extras --dev
```

### Linting & Formatting
```bash
# Run ruff linter and formatter
ruff check .
ruff format .

# Run pre-commit hooks
pre-commit install  # First time setup
pre-commit run --all-files
```

### Testing
```bash
# Run all tests (excluding manual tests)
uv run pytest --strict-markers -m "not manual"

# Run specific test file
uv run pytest src/openpi/models/model_test.py

# Run single test with debug config
uv run pytest scripts/train_test.py::test_train -v
```

### Training (JAX)
```bash
# Single GPU training with memory optimization
XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 uv run scripts/train.py <config_name> --exp-name=<experiment_name> --overwrite

# Example: Train π₀.₅ on LIBERO
XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 uv run scripts/train.py pi05_libero --exp-name=my_experiment

# Compute normalization stats first
uv run scripts/compute_norm_stats.py --config-name <config_name>
```

### Training (PyTorch)
```bash
# Single GPU training
uv run scripts/train_pytorch.py <config_name> --exp_name <run_name>

# Multi-GPU training (single node)
uv run torchrun --standalone --nnodes=1 --nproc_per_node=<num_gpus> scripts/train_pytorch.py <config_name> --exp_name <run_name>

# Resume training
uv run scripts/train_pytorch.py <config_name> --exp_name <run_name> --resume
```

### Inference & Serving
```bash
# Run policy server
uv run scripts/serve_policy.py policy:checkpoint --policy.config=<config_name> --policy.dir=<checkpoint_dir>

# Convert JAX model to PyTorch
uv run examples/convert_jax_model_to_pytorch.py --checkpoint_dir <jax_dir> --config_name <config_name> --output_path <pytorch_dir>
```

## Architecture Overview

### Core Components
- **Models**: JAX and PyTorch implementations of π₀, π₀-FAST, and π₀.₅ vision-language-action models
- **Policies**: Robot-specific policy implementations (ALOHA, DROID, LIBERO, UR5)
- **Training**: Data loading, config system, and training loops
- **Serving**: Policy server for remote inference

### Key Files & Directories
- `src/openpi/models/`: Core model implementations (JAX)
- `src/openpi/models_pytorch/`: PyTorch model implementations  
- `src/openpi/policies/`: Robot-specific policy configurations
- `src/openpi/training/`: Training infrastructure and config system
- `src/openpi/shared/`: Common utilities and data processing
- `scripts/`: Main entry points for training and serving

### Configuration System
Configuration is managed through `src/openpi/training/config.py` with predefined configs:
- `pi0_*`: Flow-based π₀ models
- `pi0_fast_*`: Autoregressive π₀-FAST models  
- `pi05_*`: Upgraded π₀.₅ models with knowledge insulation

Configs specify model architecture, data processing, and training hyperparameters.

### Data Processing
Uses LeRobot dataset format with:
- Custom data loaders in `src/openpi/training/data_loader.py`
- Normalization statistics computed per dataset
- Support for multiple robot platforms

### Memory Management
- JAX training requires `XLA_PYTHON_CLIENT_MEM_FRACTION=0.9` for optimal GPU memory usage
- FSDP support for multi-GPU training
- PyTorch supports both bfloat16 and float32 precision

## Development Notes

- Uses `uv` for dependency management instead of pip
- Requires NVIDIA GPU with CUDA 12 support
- Pre-commit hooks enforce code style with ruff
- Tests use pytest with manual markers for long-running tests
- Both JAX and PyTorch implementations available (feature parity varies)

## Common Workflows

1. **Fine-tuning**: Start with base model, compute norm stats, run training
2. **Inference**: Load trained model, run policy server, connect robot client
3. **Conversion**: Convert JAX checkpoints to PyTorch for different deployment scenarios
4. **Evaluation**: Use platform-specific evaluation scripts in `examples/`