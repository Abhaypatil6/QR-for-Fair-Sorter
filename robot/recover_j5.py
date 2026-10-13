import sys
import time

sys.path.insert(0, "robot/sdk")

import Robot


ROBOT_IP = "192.168.58.2"

print("========================================")
print("          J5 RECOVERY TEST")
print("========================================")

print("\nConnecting to robot...")

robot = Robot.RPC(ROBOT_IP)

print("Robot connected.")


# ========================================
# READ CURRENT POSITION
# ========================================

error, joints = robot.GetActualJointPosDegree()

if error != 0:
    print("Could not read joint position.")
    sys.exit(1)

initial_j5 = joints[4]

print(f"\nCurrent J5: {initial_j5:.3f} degrees")


# ========================================
# J5 NEGATIVE MOVEMENT
# ========================================

STEP_DEG = 5.0

# Your measured calibration:
# 10 degrees ≈ 3.7 seconds
MOVE_TIME = 1.85


print("\n========================================")
print("       J5 NEGATIVE MOVEMENT")
print("========================================")

print(f"Movement: -{STEP_DEG} degrees")
print(f"Time    : {MOVE_TIME} seconds")


# ref = 0  -> joint
# nb  = 5  -> J5
# dir = 0  -> negative direction

error = robot.StartJOG(
    0,
    5,
    0,
    STEP_DEG,
    20.0,
    100.0
)

print("\nStartJOG returned:", error)


if error != 0:

    print("\nJOG failed.")
    print("Error code:", error)

    sys.exit(1)


print("\nJ5 is moving negative...")

time.sleep(MOVE_TIME)


# ========================================
# STOP JOG
# ========================================

error = robot.StopJOG(0)

print("StopJOG returned:", error)


# ========================================
# READ FINAL POSITION
# ========================================

time.sleep(0.5)

error, joints = robot.GetActualJointPosDegree()

if error != 0:

    print("Could not read final J5.")
    sys.exit(1)


final_j5 = joints[4]


# ========================================
# RESULT
# ========================================

print("\n========================================")
print("             RESULT")
print("========================================")

print(f"Initial J5 : {initial_j5:.3f}°")
print(f"Final J5   : {final_j5:.3f}°")
print(f"Change     : {final_j5 - initial_j5:.3f}°")

print("========================================")
