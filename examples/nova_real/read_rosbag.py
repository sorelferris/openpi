from dataclasses import dataclass
from pathlib import Path

import cv2
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
import numpy as np
from rosbags.highlevel import AnyReader
from rosbags.typesys import Stores
from rosbags.typesys import get_typestore
import tyro


class RosbagReader:
    def __init__(self, bag_path: Path, typestore=None):
        self.bag_path = bag_path
        self.typestore = get_typestore(Stores.ROS2_HUMBLE) if typestore is None else typestore
        self.reader = AnyReader([self.bag_path])
        self.reader.open()

        self.topics = self.reader.topics

    def deserialize(self, rawdata, msgtype):
        return self.typestore.deserialize_cdr(rawdata, msgtype)

    def read_messages(self, topic_name):
        if topic_name not in self.topics:
            raise ValueError(f"Topic {topic_name} not found in the bag.")
        for connection, timestamp, rawdata in self.reader.messages():
            if connection.topic == topic_name:
                yield timestamp, rawdata, connection.msgtype

    def close(self):
        self.reader.close()


def convert_rosbag_to_lerobot(bag_path: Path, dataset_name: str, fps: int = 10):
    """
    Convert a ROS bag file to a LeRobot dataset format.

    Args:
        bag_path: Path to the ROS bag file
        dataset_name: Name of the output LeRobot dataset
        fps: Frames per second to sample from the bag
    """
    print(f"Converting ROS bag {bag_path} to LeRobot dataset {dataset_name}")

    bag_reader = RosbagReader(bag_path)

    # Define dataset features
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

    os.makedirs(f"data/lerobot_datasets/{dataset_name}", exist_ok=True)

    dataset = LeRobotDataset.create(
        repo_id=dataset_name,
        robot_type="nova",  # Adjust based on your robot
        fps=fps,
        features=features,
        image_writer_threads=5,
        image_writer_processes=2,
    )

    # Topic mappings
    image_topic = "/camera/d435i_head/color/image_raw"
    wrist_image_topic = "/camera/d435i_head/color/camera_info"  # Adjust as needed
    joint_state_topic = "/dual_arm_robot/joint_states"
    action_topic = "/action"  # If actions are available in the bag

    # Synchronize data from multiple topics
    image_msgs = {}
    wrist_image_msgs = {}
    joint_state_msgs = {}
    action_msgs = {}

    # Read all messages and store with timestamps
    print("Reading messages from topics...")
    for topic in bag_reader.topics:
        print(f"Processing topic: {topic}")
        for timestamp, rawdata, msgtype in bag_reader.read_messages(topic):
            msg = bag_reader.deserialize(rawdata, msgtype)

            if topic == image_topic:
                image_msgs[timestamp] = (msg, msgtype)
            elif topic == wrist_image_topic:
                wrist_image_msgs[timestamp] = (msg, msgtype)
            elif topic == joint_state_topic:
                joint_state_msgs[timestamp] = (msg, msgtype)
            elif topic == action_topic:
                action_msgs[timestamp] = (msg, msgtype)

    print(
        f"Collected {len(image_msgs)} images, {len(wrist_image_msgs)} wrist images, "
        f"{len(joint_state_msgs)} joint states, and {len(action_msgs)} actions"
    )

    # Sample data at specified FPS
    if image_msgs:
        timestamps = sorted(image_msgs.keys())
        interval_ns = int(1e9 / fps)  # Convert FPS to nanoseconds

        frame_count = 0
        last_sample_time = timestamps[0] - interval_ns  # Start with a time that ensures first frame is captured

        for timestamp in timestamps:
            # Sample at specified FPS
            if timestamp - last_sample_time >= interval_ns:
                last_sample_time = timestamp

                # Find closest joint state
                closest_joint_time = min(joint_state_msgs.keys(), key=lambda t: abs(t - timestamp))

                # Find closest wrist image
                if wrist_image_msgs:
                    closest_wrist_time = min(wrist_image_msgs.keys(), key=lambda t: abs(t - timestamp))

                # Process image
                img_msg, img_msgtype = image_msgs[timestamp]
                img = np.array(img_msg.data).reshape(img_msg.height, img_msg.width, -1)

                # Resize image to 224x224
                img = cv2.resize(img, (224, 224))

                # Process wrist image
                if wrist_image_msgs:
                    wrist_msg, wrist_msgtype = wrist_image_msgs[closest_wrist_time]
                    wrist_img = np.array(wrist_msg.data).reshape(wrist_msg.height, wrist_msg.width, -1)
                    wrist_img = cv2.resize(wrist_img, (224, 224))
                else:
                    # Create dummy wrist image if not available
                    wrist_img = np.zeros((224, 224, 3), dtype=np.uint8)

                # Process joint state
                joint_msg, _ = joint_state_msgs[closest_joint_time]
                # Extract joint positions (adjust based on your robot)
                joint_positions = []
                target_joints = ["joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6", "gripper_joint"]

                for target_joint in target_joints:
                    if target_joint in joint_msg.name:
                        idx = joint_msg.name.index(target_joint)
                        joint_positions.append(joint_msg.position[idx])
                    else:
                        # Default value if joint not found
                        joint_positions.append(0.0)

                state = np.array(joint_positions, dtype=np.float32)

                # Process action if available
                if action_msgs:
                    closest_action_time = min(action_msgs.keys(), key=lambda t: abs(t - timestamp))
                    action_msg, _ = action_msgs[closest_action_time]
                    # Extract action values
                    action_values = np.array(action_msg.position[:7], dtype=np.float32)  # Assuming first 7 are actions
                else:
                    # Create dummy action if not available
                    action_values = np.zeros(7, dtype=np.float32)

                # Add frame to dataset
                frame_data = {
                    "image": img,
                    "wrist_image": wrist_img,
                    "state": state,
                    "actions": action_values,
                    "task": "unknown task",  # Add appropriate task information if available
                }

                dataset.add_frame(frame_data)
                frame_count += 1

    # Save the episode
    dataset.save_episode()
    dataset.push_to_hub()  # Optional: push to Hugging Face Hub
    print(f"Conversion complete! Saved {frame_count} frames to dataset {dataset_name}")
    bag_reader.close()


@dataclass
class Args:
    """Command line arguments."""

    # Path to the ROS bag file
    bag_path: Path
    # Name of the output LeRobot dataset
    dataset_name: str = "nova_dataset"
    # Frames per second to sample from the bag
    fps: int = 10


def main(args: Args) -> None:
    convert_rosbag_to_lerobot(args.bag_path, args.dataset_name, args.fps)


if __name__ == "__main__":
    main(tyro.cli(Args))
