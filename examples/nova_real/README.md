# Nova Real Robot Integration

This directory contains examples for working with the Nova real robot, including data collection and processing.

## ROS2 Dataset Collection

The `ros2_dataset_collector.py` script allows you to collect real robot data from ROS2 topics and store it in LeRobot format for training with OpenPI models.

### Requirements

- ROS2 (Humble Hawksbill or newer)
- Python packages: `rclpy`, `cv_bridge`, `lerobot`, `numpy`, `opencv-python`
- Access to ROS2 topics from your Nova robot:
  - `/camera/d435i_head/color/image_raw` - Main camera images
  - `/camera/left_wrist/color/image_raw` - Wrist camera images
  - `/joint_states` - Joint state information
  - `/action` - Action commands (optional)
  - `/task_description` - Task description (optional)

### Installation

First, make sure you have the OpenPI environment set up:

```bash
# Install dependencies
uv sync

# Install ROS2 Python packages if not already installed
pip install opencv-python cv-bridge
```

### Usage

To collect data and save it as a LeRobot dataset:

```bash
# Basic usage
python -m examples.nova_real.ros2_dataset_collector --dataset_name my_nova_dataset --fps 10

# With custom parameters
python -m examples.nova_real.ros2_dataset_collector \
    --dataset_name my_dataset \
    --fps 15 \
    --topics /camera/d435i_head/color/image_raw /camera/left_wrist/color/image_raw /joint_states
```

### Data Format

The collected data follows the LeRobot format required by OpenPI:

- `image`: Main camera image (224x224x3, dtype: image)
- `wrist_image`: Wrist camera image (224x224x3, dtype: image)
- `state`: Robot state (joint positions, gripper position, etc.)
- `actions`: Action commands (joint position targets, gripper commands)
- `task`: Task description (string)

### Parameters

- `--dataset_name`: Name for the output dataset (default: "nova_dataset")
- `--fps`: Frames per second to sample (default: 10)
- `--topics`: List of ROS2 topics to subscribe to

## ROS2 Policy Client

The `ros_client.py` script receives real-time ROS2 topic messages (images, joint states), processes them, and communicates with the policy server for inference. It then returns the actions to control the robot.

### Requirements

- Running policy server (see the serving documentation)
- Access to ROS2 topics from your Nova robot:
  - `/camera/d435i_head/color/image_raw` - Main camera images
  - `/camera/left_wrist/color/image_raw` - Wrist camera images
  - `/joint_states` - Current joint states
  - `/task_prompt` - Task prompt
  - `/robot_actions` - Output topic for actions

### Usage

First, start the policy server:

```bash
uv run scripts/serve_policy.py --env NOVA
```

Then run the ROS client:

```bash
# Basic usage
python -m examples.nova_real.ros_client --host 0.0.0.0 --port 8000

# With custom parameters
python -m examples.nova_real.ros_client --host 192.168.1.100 --port 8000 --api_key my_api_key
```

### Parameters

- `--host`: Host address of the policy server (default: "0.0.0.0")
- `--port`: Port of the policy server (default: 8000)
- `--api_key`: API key if the server requires authentication
- `--node_name`: Name of the ROS2 node (default: "ros_policy_client")

## Converting ROS bags to LeRobot dataset

If you have existing ROS bags, you can use the `read_rosbag.py` script to extract data and convert it to LeRobot format:

```bash
python -m examples.nova_real.read_rosbag /path/to/bagfile.bag
```

## Training with Collected Data

Once you've collected your dataset in LeRobot format, you can use it to fine-tune OpenPI models:

```bash
# Create a new data config for your dataset
python -c "
from openpi.training.config import TrainConfig, LeRobotNovaDataConfig, get_config
from openpi.models.pi0_config import Pi0Config

config = TrainConfig(
    name='pi05_nova_custom',
    model=Pi0Config(pi05=True, action_horizon=15, discrete_state_input=False),
    data=LeRobotNovaDataConfig(
        repo_id='my_hf_username/my_nova_dataset',
        base_config=get_config('pi05_nova_lora').data.base_config,
    ),
    batch_size=256,
    num_train_steps=30000,
)
"
```

For complete training instructions, see the main README.md.