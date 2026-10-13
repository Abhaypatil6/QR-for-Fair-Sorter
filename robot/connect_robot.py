import sys

# Add FAIRINO SDK to Python path
sys.path.insert(0, "robot/sdk")

import Robot

ROBOT_IP = "192.168.58.2"

print("Connecting to FAIRINO robot...")
print(f"Robot IP: {ROBOT_IP}")

robot = Robot.RPC(ROBOT_IP)

print("Connection command completed.")
print("Robot object:", robot)
