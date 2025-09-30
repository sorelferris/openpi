#!/usr/bin/env python3
"""
ROS2 client that receives topics and communicates with the policy server.

This script receives real-time ROS2 topics (images, joint states) and sends
the processed data to the policy server for inference, then returns the actions
to control the robot.
"""

import dataclasses
import logging
from pathlib import Path

import cv2
import numpy as np
import rclpy
import tyro
from cv_bridge import CvBridge
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import String

# Import the websocket client policy from openpi_client
from openpi_client import websocket_client_policy


class ROSPolicyClient(Node):
    """
    ROS2 node that receives sensor data, sends to policy server for inference, and returns actions.
    """
    
    def __init__(self, host: str = "0.0.0.0", port: int | None = 8000, api_key: str | None = None):
        super().__init__('ros_policy_client')
        
        # Initialize the policy client
        self.policy = websocket_client_policy.WebsocketClientPolicy(
            host=host,
            port=port,
            api_key=api_key
        )
        
        # Get server metadata
        self.server_metadata = self.policy.get_server_metadata()
        self.get_logger().info(f"Connected to server with metadata: {self.server_metadata}")
        
        # Create dataset storage
        self.bridge = CvBridge()
        self.latest_data = {}
        
        # ROS2 subscribers for robot data
        self.image_sub = self.create_subscription(
            Image,
            '/camera/d435i_head/color/image_raw',
            self.image_callback,
            10
        )
        
        self.wrist_image_sub = self.create_subscription(
            Image,
            '/camera/left_wrist/color/image_raw',
            self.wrist_image_callback,
            10
        )
        
        self.joint_state_sub = self.create_subscription(
            JointState,
            '/joint_states',
            self.joint_state_callback,
            10
        )
        
        self.prompt_sub = self.create_subscription(
            String,
            '/task_prompt',  # Topic for receiving task prompts
            self.prompt_callback,
            10
        )
        
        # Publisher for actions
        self.action_pub = self.create_publisher(JointState, '/robot_actions', 10)
        
        # Timer to periodically run inference
        self.inference_timer = self.create_timer(0.1, self.run_inference)  # Run inference every 100ms
        
        # Store latest prompt
        self.latest_prompt = "do something"
    
    def image_callback(self, msg):
        """Callback for receiving images from the main camera."""
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')
            # Store the latest image (resize if necessary)
            if cv_image.shape[0] != 224 or cv_image.shape[1] != 224:
                cv_image = cv2.resize(cv_image, (224, 224))
            self.latest_data['image'] = cv_image
        except Exception as e:
            self.get_logger().error(f'Error processing image: {e}')
    
    def wrist_image_callback(self, msg):
        """Callback for receiving wrist camera images."""
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')
            # Store the latest image (resize if necessary)
            if cv_image.shape[0] != 224 or cv_image.shape[1] != 224:
                cv_image = cv2.resize(cv_image, (224, 224))
            self.latest_data['wrist_image'] = cv_image
        except Exception as e:
            self.get_logger().error(f'Error processing wrist image: {e}')
    
    def joint_state_callback(self, msg):
        """Callback for receiving joint states."""
        try:
            # Extract joint positions
            # Adjust the joint names according to your robot
            joint_positions = []
            target_joints = ['joint_1', 'joint_2', 'joint_3', 'joint_4', 'joint_5', 'joint_6', 'gripper_joint']
            
            for target_joint in target_joints:
                if target_joint in msg.name:
                    idx = msg.name.index(target_joint)
                    joint_positions.append(msg.position[idx])
                else:
                    # Default value if joint not found
                    joint_positions.append(0.0)
            
            self.latest_data['state'] = np.array(joint_positions, dtype=np.float32)
        except Exception as e:
            self.get_logger().error(f'Error processing joint states: {e}')
    
    def prompt_callback(self, msg):
        """Callback for receiving task prompts."""
        self.latest_prompt = msg.data
        self.get_logger().info(f'New prompt received: {self.latest_prompt}')
    
    def run_inference(self):
        """Run inference on the latest data and publish the action."""
        # Only run inference if we have all required data
        required_keys = ['image', 'wrist_image', 'state']
        if all(key in self.latest_data for key in required_keys):
            try:
                # Prepare observation in the expected format
                obs = {
                    "observation/state": self.latest_data['state'],
                    "observation/image": self.latest_data['image'],
                    "observation/wrist_image": self.latest_data['wrist_image'],
                    "prompt": self.latest_prompt,
                }
                
                # Run inference
                action_result = self.policy.infer(obs)
                
                # Extract actions from the result
                actions = action_result.get('actions', np.zeros(7, dtype=np.float32))
                
                # Publish the action as a JointState message
                action_msg = JointState()
                action_msg.name = ['joint_1', 'joint_2', 'joint_3', 'joint_4', 'joint_5', 'joint_6', 'gripper_joint']
                action_msg.position = actions.flatten()[:7].tolist()  # Take first 7 actions
                
                self.action_pub.publish(action_msg)
                
                self.get_logger().info(f'Published action: {actions[:7]}')
                
            except Exception as e:
                self.get_logger().error(f'Error during inference: {e}')
        else:
            missing_keys = [key for key in required_keys if key not in self.latest_data]
            self.get_logger().warn(f'Missing data for inference: {missing_keys}')


@dataclasses.dataclass
class Args:
    """Command line arguments."""
    # Host and port to connect to the server
    host: str = "0.0.0.0"
    port: int | None = 8000
    # API key to use for the server
    api_key: str | None = None
    # ROS2 node name
    node_name: str = "ros_policy_client"


def main(args: Args) -> None:
    logging.basicConfig(level=logging.INFO)
    
    # Initialize ROS2
    rclpy.init()
    
    # Create the ROS policy client node
    client = ROSPolicyClient(
        host=args.host,
        port=args.port,
        api_key=args.api_key
    )
    
    # Set up executor with multiple threads to handle callbacks
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(client)
    
    try:
        client.get_logger().info("Starting ROS policy client...")
        # Start the ROS2 spin
        executor.spin()
    except KeyboardInterrupt:
        client.get_logger().info("Interrupted, shutting down...")
    finally:
        # Cleanup
        client.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main(tyro.cli(Args))