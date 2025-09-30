#!/usr/bin/env python3
"""
ROS2 dataset collector that subscribes to topics and stores data in LeRobot format.

This script receives real-time ROS2 topics (images, joint states, actions) and stores
the collected data as a LeRobot dataset for training with OpenPI models.
"""

import atexit
from collections import deque
from dataclasses import dataclass
from pathlib import Path
import time

from cv_bridge import CvBridge
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
import numpy as np
import rclpy
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import Image
from sensor_msgs.msg import JointState
from std_msgs.msg import String
import tyro

from openpi.training.config import LeRobotNovaDataConfig


class ROS2DatasetCollector(Node):
    """
    ROS2 node that collects data from various topics and stores in LeRobot format.
    """

    def __init__(self, dataset_name: str, fps: int = 10, max_queue_size: int = 100):
        super().__init__("ros2_dataset_collector")

        self.dataset_name = dataset_name
        self.fps = fps
        self.sample_interval = 1.0 / fps
        self.max_queue_size = max_queue_size

        # Create dataset storage
        self.bridge = CvBridge()
        self.latest_data = {}
        self.data_buffer = deque(maxlen=1000)  # Buffer to store synchronized data
        self.dataset = None
        self.episode_id = 0
        self.frame_count = 0
        self.last_sample_time = time.time()

        # ROS2 subscribers
        self.image_sub = self.create_subscription(Image, "/camera/d435i_head/color/image_raw", self.image_callback, 10)

        self.wrist_image_sub = self.create_subscription(
            Image,
            "/camera/left_wrist/color/image_raw",  # Adjust topic name as needed
            self.wrist_image_callback,
            10,
        )

        self.joint_state_sub = self.create_subscription(JointState, "/joint_states", self.joint_state_callback, 10)

        self.action_sub = self.create_subscription(
            JointState,  # Using JointState for actions, but could be custom message
            "/action",
            self.action_callback,
            10,
        )

        self.task_sub = self.create_subscription(
            String,
            "/task_description",  # For language descriptions of the task
            self.task_callback,
            10,
        )

        # Spin at the desired frequency
        self.timer = self.create_timer(self.sample_interval, self.sample_data)

        # Initialize dataset when first data arrives
        self.dataset_initialized = False

        # Register cleanup function
        atexit.register(self.cleanup)

    def image_callback(self, msg):
        """Callback for receiving images from the main camera."""
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
            # Store the latest image (resize if necessary)
            if cv_image.shape[0] != 224 or cv_image.shape[1] != 224:
                import cv2

                cv_image = cv2.resize(cv_image, (224, 224))
            self.latest_data["image"] = cv_image
        except Exception as e:
            self.get_logger().error(f"Error processing image: {e}")

    def wrist_image_callback(self, msg):
        """Callback for receiving wrist camera images."""
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
            # Store the latest image (resize if necessary)
            if cv_image.shape[0] != 224 or cv_image.shape[1] != 224:
                import cv2

                cv_image = cv2.resize(cv_image, (224, 224))
            self.latest_data["wrist_image"] = cv_image
        except Exception as e:
            self.get_logger().error(f"Error processing wrist image: {e}")

    def joint_state_callback(self, msg):
        """Callback for receiving joint states."""
        # Extract joint positions
        try:
            # Assuming we need specific joints for the robot state
            # Adjust the joint names according to your robot
            joint_positions = []
            target_joints = ["joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6", "gripper_joint"]

            for target_joint in target_joints:
                if target_joint in msg.name:
                    idx = msg.name.index(target_joint)
                    joint_positions.append(msg.position[idx])
                else:
                    # Default value if joint not found
                    joint_positions.append(0.0)

            self.latest_data["state"] = np.array(joint_positions, dtype=np.float32)
        except Exception as e:
            self.get_logger().error(f"Error processing joint states: {e}")

    def action_callback(self, msg):
        """Callback for receiving actions."""
        try:
            # Extract action values (assuming they are joint position targets)
            # Adjust according to your action representation
            action_values = np.array(
                msg.position[:7], dtype=np.float32
            )  # Assuming first 7 are joint actions, last is gripper
            self.latest_data["actions"] = action_values
        except Exception as e:
            self.get_logger().error(f"Error processing actions: {e}")

    def task_callback(self, msg):
        """Callback for receiving task descriptions."""
        self.latest_data["task"] = msg.data

    def sample_data(self):
        """Sample synchronized data at the specified frequency."""
        current_time = time.time()

        # Only sample if we have all required data
        required_keys = ["image", "wrist_image", "state", "actions"]
        if all(key in self.latest_data for key in required_keys):
            # Create a copy of the current data to avoid race conditions
            data_copy = {}
            for key, value in self.latest_data.items():
                if isinstance(value, np.ndarray):
                    data_copy[key] = value.copy()
                else:
                    data_copy[key] = value

            # Add timestamp
            data_copy["timestamp"] = current_time

            # Add to buffer
            self.data_buffer.append(data_copy)
            self.frame_count += 1

            # Initialize dataset if not done yet
            if not self.dataset_initialized:
                self.initialize_dataset()

        # Log status periodically
        if self.frame_count % (self.fps * 10) == 0:  # Every 10 seconds
            self.get_logger().info(f"Collected {self.frame_count} frames")

    def initialize_dataset(self):
        """Initialize the LeRobot dataset."""
        if self.dataset_initialized:
            return

        try:
            # Define features for the LeRobot dataset based on Nova data config
            features = {
                "image": {
                    "dtype": "image",
                    "shape": (224, 224, 3),
                    "names": ["height", "width", "channel"],
                },
                "wrist_image": {
                    "dtype": "image",
                    "shape": (224, 224, 3),
                    "names": ["height", "width", "channel"],
                },
                "state": {
                    "dtype": "float32",
                    "shape": (8,),  # Adjust based on your state dimension
                    "names": ["state"],
                },
                "actions": {
                    "dtype": "float32",
                    "shape": (7,),  # Adjust based on your action dimension
                    "names": ["actions"],
                },
            }

            # Create LeRobot dataset
            import os

            os.makedirs(f"~/data/lerobot_datasets/{self.dataset_name}", exist_ok=True)

            self.dataset = LeRobotDataset.create(
                repo_id=self.dataset_name,
                robot_type="nova",  # Adjust based on your robot
                fps=self.fps,
                features=features,
                image_writer_threads=5,
                image_writer_processes=2,
            )

            self.dataset_initialized = True
            self.get_logger().info(f"Dataset initialized: {self.dataset_name}")

        except Exception as e:
            self.get_logger().error(f"Error initializing dataset: {e}")

    def save_episode(self):
        """Save the current episode to the dataset."""
        if not self.dataset_initialized or not self.data_buffer:
            return

        # Process and save all buffered frames
        for data in self.data_buffer:
            # Prepare the frame data in the format expected by LeRobot
            frame_data = {
                "image": data["image"],
                "wrist_image": data["wrist_image"],
                "state": data["state"],
                "actions": data["actions"],
                "task": data.get("task", "unknown task"),
            }

            # Add the frame to the dataset
            self.dataset.add_frame(frame_data)

        # Save the episode
        self.dataset.save_episode()
        self.get_logger().info(f"Episode {self.episode_id} saved with {len(self.data_buffer)} frames")

        # Clear the buffer
        self.data_buffer.clear()

        # Increment episode counter
        self.episode_id += 1

    def start_new_episode(self):
        """Start a new episode by saving the current one and resetting."""
        self.save_episode()
        self.get_logger().info("Started new episode")

    def cleanup(self):
        """Cleanup function called on exit."""
        if self.dataset_initialized and self.data_buffer:
            self.get_logger().info("Saving remaining data...")
            self.save_episode()


@dataclass
class Args:
    dataset_name: str = "nova_dataset"
    fps: int = 10
    # Note: tyro doesn't directly support default mutable arguments in the same way as argparse,
    # so we handle the default in the main function
    topics: list[str] | None = None


def get_default_topics() -> list[str]:
    return [
        "/camera/d435i_head/color/image_raw",
        "/camera/left_wrist/color/image_raw",
        "/joint_states",
        "/action",
        "/task_description",
    ]


def main():
    # Use tyro to parse command line arguments
    args = tyro.cli(Args)
    if args.topics is None:
        args.topics = get_default_topics()

    # Initialize ROS2
    rclpy.init()

    # Create the dataset collector node
    collector = ROS2DatasetCollector(dataset_name=args.dataset_name, fps=args.fps)

    # Set up executor with multiple threads to handle callbacks
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(collector)

    try:
        collector.get_logger().info("Starting dataset collection...")
        # Start the ROS2 spin
        executor.spin()
    except KeyboardInterrupt:
        collector.get_logger().info("Interrupted, saving data...")
    finally:
        # Cleanup
        collector.cleanup()
        collector.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
