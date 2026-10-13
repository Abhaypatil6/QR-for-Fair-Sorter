import sys
import time

sys.path.insert(0, "robot/sdk")
import Robot

ROBOT_IP = "192.168.58.2"

STEP_DEG = 10.0
TOTAL_DEG = 90.0
VELOCITY = 5.0
ACCELERATION = 20.0

print("Connecting to FAIRINO robot...")
robot = Robot.RPC(ROBOT_IP)

# Read current robot state
error, state = robot.GetRobotRealTimeState()

if error != 0:
    print(f"Failed to read robot state. Error: {error}")
    sys.exit(1)

print("\n========== ROBOT STATUS ==========")
print(f"Mode: {state.robot_mode}")
print(f"Enable: {state.rbtEnableState}")
print(f"Main fault: {state.main_code}")
print(f"Sub fault: {state.sub_code}")
print(f"Emergency stop: {state.EmergencyStop}")
print(f"Safety stop 0: {state.safety_stop0_state}")
print(f"Safety stop 1: {state.safety_stop1_state}")

current_j6 = state.jt_cur_pos[5]

print("\nCurrent Joints:")
for i, angle in enumerate(state.jt_cur_pos, start=1):
    print(f"  J{i}: {angle:.3f}°")

print(f"\nCurrent J6: {current_j6:.3f}°")

print("\nSelect J6 rotation:")
print("1. +90°")
print("2. -90°")
print("3. Cancel")

choice = input("\nEnter choice: ").strip()

if choice == "1":
    direction = 1
    direction_name = "+90°"
elif choice == "2":
    direction = 0
    direction_name = "-90°"
else:
    print("Movement cancelled.")
    sys.exit(0)

print("\n========== MOTION PLAN ==========")
print(f"Direction: {direction_name}")
print(f"Total J6 movement: 90°")
print(f"Step size: {STEP_DEG}°")
print(f"Velocity: {VELOCITY}%")
print(f"Acceleration: {ACCELERATION}%")

expected_j6 = current_j6 + (TOTAL_DEG if direction == 1 else -TOTAL_DEG)

print(f"\nStarting J6: {current_j6:.3f}°")
print(f"Expected J6: {expected_j6:.3f}°")

confirmation = input(
    "\nWARNING: Robot will physically rotate J6 by 90°.\n"
    "Make sure the robot/tool area is completely clear.\n"
    "Type MOVE90 to continue: "
)

if confirmation != "MOVE90":
    print("Movement cancelled.")
    sys.exit(0)

print("\nStarting 90° J6 movement...")

steps = int(TOTAL_DEG / STEP_DEG)

for step in range(1, steps + 1):

    print(f"\n--- Step {step}/{steps} ---")
    print(f"Commanding {STEP_DEG:.0f}° J6 movement...")

    error = robot.StartJOG(
        0,                  # Joint reference
        6,                  # J6
        direction,          # 1 = positive, 0 = negative
        STEP_DEG,            # Maximum distance
        VELOCITY,            # Velocity
        ACCELERATION         # Acceleration
    )

    print(f"StartJOG error: {error}")

    if error != 0:
        print("JOG command failed.")
        print("Stopping movement.")
        robot.ImmStopJOG()
        sys.exit(1)

    # Allow the robot to complete this small movement
    time.sleep(1.0)

    stop_error = robot.StopJOG(1)

    print(f"StopJOG error: {stop_error}")

    if stop_error != 0:
        print("StopJOG returned an error.")
        robot.ImmStopJOG()
        sys.exit(1)

    time.sleep(0.2)

    # Read actual position
    error, current_state = robot.GetRobotRealTimeState()

    if error != 0:
        print("Could not read robot state.")
        robot.ImmStopJOG()
        sys.exit(1)

    current_j6 = current_state.jt_cur_pos[5]

    print(f"Actual J6: {current_j6:.3f}°")

print("\n===================================")
print("90° J6 movement completed.")
print("===================================")

error, final_state = robot.GetRobotRealTimeState()

if error == 0:
    final_j6 = final_state.jt_cur_pos[5]

    print(f"\nInitial J6: {state.jt_cur_pos[5]:.3f}°")
    print(f"Final J6:   {final_j6:.3f}°")
    print(
        f"Actual movement: "
        f"{final_j6 - state.jt_cur_pos[5]:+.3f}°"
    )

print("\nTest completed.")
