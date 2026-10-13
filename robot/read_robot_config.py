import sys

# Add FAIRINO SDK to Python path
sys.path.insert(0, "robot/sdk")

import Robot

ROBOT_IP = "192.168.58.2"

print("Connecting to FAIRINO robot...")
robot = Robot.RPC(ROBOT_IP)

print("\n========== ROBOT CONFIGURATION ==========")

# Current tool coordinate
error, tool_coord = robot.GetCurToolCoord()
print("\nCurrent Tool Coordinate:")
print("Error code:", error)
print("Tool coordinate:", tool_coord)

# Current work-object coordinate
error, wobj_coord = robot.GetCurWObjCoord()
print("\nCurrent Work Object Coordinate:")
print("Error code:", error)
print("Work object coordinate:", wobj_coord)

# Actual flange pose
error, flange_pose = robot.GetActualToolFlangePose()
print("\nActual Tool Flange Pose:")
print("Error code:", error)
print("Flange pose:", flange_pose)

# Current joint configuration
error, joint_config = robot.GetRobotCurJointsConfig()
print("\nCurrent Joint Configuration:")
print("Error code:", error)
print("Joint configuration:", joint_config)

print("\n========== ROBOT STATUS ==========")

# Motion status
error, motion_done = robot.GetRobotMotionDone()
print("\nMotion Done:")
print("Error code:", error)
print("Motion done:", motion_done)

# Robot error code
error, robot_error = robot.GetRobotErrorCode()
print("\nRobot Error Code:")
print("Error code:", error)
print("Robot error:", robot_error)

# Emergency stop state
error, emergency_stop = robot.GetRobotEmergencyStopState()
print("\nEmergency Stop:")
print("Error code:", error)
print("Emergency stop state:", emergency_stop)

# Safety stop state
error, safety_stop = robot.GetSafetyStopState()
print("\nSafety Stop:")
print("Error code:", error)
print("Safety stop state:", safety_stop)

# SDK communication state
error, sdk_state = robot.GetSDKComState()
print("\nSDK Communication:")
print("Error code:", error)
print("SDK communication state:", sdk_state)

print("\n========== COMPLETE ==========")
