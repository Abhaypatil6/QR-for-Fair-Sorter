import sys
import time

sys.path.insert(0, "sdk")

import Robot


ROBOT_IP = "192.168.58.2"

print("================================")
print("       MOVEJ SMALL TEST")
print("================================")

# Connect to robot
robot = Robot.RPC(ROBOT_IP)

# Set automatic mode
print("\nSetting automatic mode...")
print("Mode result:", robot.Mode(0))

# Enable robot
print("Enabling robot...")
print("Enable result:", robot.RobotEnable(1))

time.sleep(1)

# Read current joint position
error, current_joints = robot.GetActualJointPosDegree()

print("\nCurrent joint error:", error)
print("Current joints:")
print(current_joints)

# ------------------------------------------------
# Create a VERY SMALL movement
# ------------------------------------------------

target_joints = list(current_joints)

# Move only J1 by +2 degrees
target_joints[0] += 2.0

print("\nTarget joints:")
print(target_joints)

print("\nMoving J1 +2 degrees...")

result = robot.MoveJ(
    target_joints,
    tool=0,
    user=0,
    vel=20
)

print("\nMoveJ result:", result)

if result == 0:
    print("\nSUCCESS: MoveJ accepted.")
else:
    print("\nMoveJ failed.")

time.sleep(2)

# Read final position
error, final_joints = robot.GetActualJointPosDegree()

print("\nFinal joint error:", error)
print("Final joints:")
print(final_joints)
