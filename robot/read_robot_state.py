import sys

# Add FAIRINO SDK to Python path
sys.path.insert(0, "robot/sdk")

import Robot

ROBOT_IP = "192.168.58.2"

print("Connecting to FAIRINO robot...")
robot = Robot.RPC(ROBOT_IP)

print("\nReading robot state...")

# Read current joint positions
error, joint_pos = robot.GetActualJointPosDegree()

print("\nJoint Position:")
print("Error code:", error)
print("Joint angles:", joint_pos)

# Read current TCP pose
error, tcp_pose = robot.GetActualTCPPose()

print("\nTCP Pose:")
print("Error code:", error)
print("TCP pose:", tcp_pose)

print("\nRobot state reading completed.")
