import sys
import time

sys.path.insert(0, "robot/sdk")
import Robot

ROBOT_IP = "192.168.58.2"

print("Connecting to FAIRINO robot...")
robot = Robot.RPC(ROBOT_IP)

time.sleep(1)

error, state = robot.GetRobotRealTimeState()

print("\n========== ROBOT STATUS ==========")
print("Read error:", error)

print("\nProgram:")
print("  Program state:", state.program_state)

print("\nRobot:")
print("  Robot state:", state.robot_state)
print("  Robot mode:", state.robot_mode)
print("  Enable state:", state.rbtEnableState)

print("\nFaults:")
print("  Main code:", state.main_code)
print("  Sub code:", state.sub_code)

print("\nSafety:")
print("  Emergency stop:", state.EmergencyStop)
print("  Safety stop 0:", state.safety_stop0_state)
print("  Safety stop 1:", state.safety_stop1_state)
print("  Collision:", state.collisionState)

print("\nMotion:")
print("  Motion done:", state.motion_done)
print("  Motion queue:", state.mc_queue_len)

print("\nJoint positions:")
for i, angle in enumerate(state.jt_cur_pos, start=1):
    print(f"  J{i}: {angle:.3f} deg")

print("\nTCP:")
print("  ", [round(x, 3) for x in state.tl_cur_pos])

print("\n==================================")
