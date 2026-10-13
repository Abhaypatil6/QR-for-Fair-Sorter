import sys
import time

sys.path.insert(0, "robot/sdk")

import Robot


ROBOT_IP = "192.168.58.2"


print("========================================")
print("       J5 JOG DIAGNOSTIC TEST")
print("========================================")


# ----------------------------------------
# CONNECT
# ----------------------------------------

print("\nConnecting to robot...")

robot = Robot.RPC(ROBOT_IP)

print("Robot connected.")


# ----------------------------------------
# READ ROBOT STATE
# ----------------------------------------

error, joints = robot.GetActualJointPosDegree()

print("\nJoint read error:", error)

if error != 0:
    print("Could not read robot position.")
    sys.exit(1)


print("\nCurrent joints:")

for i, angle in enumerate(joints, start=1):
    print(f"J{i}: {angle:.3f} degrees")


current_j5 = joints[4]

print(f"\nCurrent J5: {current_j5:.3f} degrees")


# ----------------------------------------
# READ REAL-TIME ROBOT STATE
# ----------------------------------------

error, state = robot.GetRobotRealTimeState()

print("\nReal-time state error:", error)

if error == 0:

    print("Robot state     :", state.robot_state)
    print("Robot mode      :", state.robot_mode)
    print("Enable state    :", state.rbtEnableState)
    print("Emergency stop  :", state.EmergencyStop)
    print("Safety stop 0   :", state.safety_stop0_state)
    print("Safety stop 1   :", state.safety_stop1_state)
    print("Motion done     :", state.motion_done)
    print("Collision state :", state.collisionState)


# ----------------------------------------
# SAFETY CODE
# ----------------------------------------

safety_code = robot.GetSafetyCode()

print("\nSafety code:", safety_code)


if safety_code != 0:

    print("\nRobot safety code is not zero.")
    print("JOG will NOT be attempted.")

    sys.exit(1)


# ----------------------------------------
# J5 JOG TEST
# ----------------------------------------

print("\n========================================")
print("        STARTING J5 JOG TEST")
print("========================================")

print("\nMoving J5 in POSITIVE direction.")
print("Movement requested: 5 degrees maximum.")


# ref = 0  -> joint coordinate
# nb  = 5  -> J5
# dir = 1  -> positive
# max_dis = 5 degrees
# vel = 20
# acc = 100

error = robot.StartJOG(
    0,
    5,
    1,
    5.0,
    20.0,
    100.0
)


print("\nStartJOG returned:", error)


if error != 0:

    print("\n========================================")
    print("             JOG ERROR")
    print("========================================")

    print("JOG error code:", error)

    print("\nNo movement was continued.")

    sys.exit(1)


# ----------------------------------------
# MOVE FOR SHORT TIME
# ----------------------------------------

print("\nJ5 JOG started.")

print("Waiting 2 seconds...")

time.sleep(2)


# ----------------------------------------
# STOP JOG
# ----------------------------------------

print("\nStopping JOG...")

error = robot.StopJOG(0)

print("StopJOG returned:", error)


# ----------------------------------------
# READ FINAL POSITION
# ----------------------------------------

time.sleep(0.5)

error, joints = robot.GetActualJointPosDegree()

if error == 0:

    final_j5 = joints[4]

    print("\n========================================")
    print("             TEST RESULT")
    print("========================================")

    print(f"Initial J5: {current_j5:.3f} degrees")
    print(f"Final J5  : {final_j5:.3f} degrees")

    print(
        f"J5 change : "
        f"{final_j5 - current_j5:.3f} degrees"
    )

else:

    print("Could not read final J5.")


print("\n========================================")
print("          DIAGNOSTIC COMPLETE")
print("========================================")