from pathlib import Path

from rosbags.highlevel import AnyReader


class RosbagReader:
    def __init__(self, bag_path: Path):
        self.bag_path = bag_path
        self.reader = AnyReader([self.bag_path])
        self.reader.open()
        self.topics = self.reader.topics

    def deserialize(self, rawdata, msgtype):
        return self.reader.deserialize(rawdata, msgtype)

    def read_messages(self, topic_name):
        if topic_name not in self.topics:
            raise ValueError(f"Topic {topic_name} not found in the bag.")
        for connection, timestamp, rawdata in self.reader.messages():
            if connection.topic == topic_name:
                yield timestamp, rawdata, connection.msgtype

    def close(self):
        self.reader.close()


# Example usage
if __name__ == "__main__":
    example_bag_path = Path("/home/bao/workspace/openpi/data/rosbag")

    bag_reader = RosbagReader(example_bag_path)

    # Print available topics
    print("Available topics in the bag:")
    for topic in bag_reader.topics:
        print(topic)

    # Read messages from a specific topic
    topic_to_read = "/camera/d435i_head/color/image_raw"
    print(f"\nReading messages from topic: {topic_to_read}")
    for timestamp, rawdata, msgtype in bag_reader.read_messages(topic_to_read):
        print(f"Timestamp: {timestamp}, Raw Data Length: {len(rawdata)} bytes, Message Type: {msgtype}")
        # Process the rawdata as needed, e.g., decode image if it's an image topic
        msg = bag_reader.deserialize(rawdata, msgtype)
        print(f"Deserialized Message: {msg}")

        # For demonstration, we break after reading the first message
        break
