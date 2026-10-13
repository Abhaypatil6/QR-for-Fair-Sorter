import sys
import time

sys.path.insert(0, "robot/sdk")

import Robot


# ============================================================
# ROBOT CONFIGURATION
# ============================================================

ROBOT_IP = "192.168.58.2"

# ------------------------------------------------------------
# TILT SETTINGS
# ------------------------------------------------------------

NUMBER_OF_STEPS = 9

# Change this value if you want a larger movement per step.
#
# 10.0  -> 10 degrees per step
# 15.0  -> 15 degrees per step
# 20.0  -> 20 degrees per step
#
STEP_DEG = 10.0

# Time required for one step.
# Your tested value for approximately 10 degrees is 3.7 sec.
MOVE_TIME = 3.7

# JOG velocity and acceleration
VEL = 5.0
ACC = 20.0

# Small pause between steps
PAUSE_TIME = 0.3


# ============================================================
# CONNECT TO ROBOT
# ============================================================

print("==============================================")
print("          J5 TILT CONTROL")
print("==============================================")

print(f"\nConnecting to robot: {ROBOT_IP}")

robot = Robot.RPC(ROBOT_IP)

time.sleep(1)


# ============================================================
# READ ROBOT STATE
# ============================================================

error, state = robot.GetRobotRealTimeState()

if error != 0:
    print("Failed to read robot state:", error)
    sys.exit(1)


print("\nCurrent joints:")

for i, angle in enumerate(state.jt_cur_pos, start=1):
    print(f"J{i}: {angle:.3f}°")


initial_j5 = state.jt_cur_pos[4]


# ============================================================
# SHOW SETTINGS
# ============================================================

print("\n==============================================")
print("              J5 TILT SETTINGS")
print("==============================================")

print(f"Initial J5       : {initial_j5:.3f}°")
print(f"Number of steps  : {NUMBER_OF_STEPS}")
print(f"Degrees / step   : {STEP_DEG:.1f}°")
print(f"Maximum total    : {NUMBER_OF_STEPS * STEP_DEG:.1f}°")
print(f"Movement time    : {MOVE_TIME:.1f} sec/step")


# ============================================================
# SELECT DIRECTION
# ============================================================

print("\n==============================================")
print("              SELECT DIRECTION")
print("==============================================")

print("\n1. RIGHT")
print("2. LEFT")

direction_choice = input("\nEnter RIGHT or LEFT: ").strip().upper()


if direction_choice == "RIGHT":

    direction = 1
    direction_name = "RIGHT"

elif direction_choice == "LEFT":

    direction = 0
    direction_name = "LEFT"

else:

    print("\nInvalid direction.")
    print("Please enter RIGHT or LEFT.")
    sys.exit(1)


# ============================================================
# CALCULATE EXPECTED FINAL POSITION
# ============================================================

total_requested = NUMBER_OF_STEPS * STEP_DEG

if direction == 1:
    expected_j5 = initial_j5 + total_requested
else:
    expected_j5 = initial_j5 - total_requested


print("\n==============================================")
print("              MOVEMENT PLAN")
print("==============================================")

print(f"Direction       : {direction_name}")
print(f"J5 movement     : {STEP_DEG:.1f}° / step")
print(f"Number of steps : {NUMBER_OF_STEPS}")
print(f"Total movement  : {total_requested:.1f}°")
print(f"Starting J5     : {initial_j5:.3f}°")
print(f"Expected J5     : {expected_j5:.3f}°")


# ============================================================
# CONFIRMATION
# ============================================================

print("\nIMPORTANT:")
print("- Make sure the robot workspace is clear.")
print("- Make sure the box/tool will not collide.")
print("- Keep the emergency stop accessible.")
print("- Robot joint limits must not be exceeded.")

confirmation = input(
    f"\nType START {direction_name} to continue: "
).strip().upper()

if confirmation != f"START {direction_name}":

    print("\nMovement cancelled.")
    sys.exit(0)


# ============================================================
# PERFORM MOVEMENT
# ============================================================

initial_j5 = state.jt_cur_pos[4]

print("\n==============================================")
print("              STARTING TILT")
print("==============================================")


for step_number in range(1, NUMBER_OF_STEPS + 1):

    print("\n----------------------------------------------")
    print(f"STEP {step_number}/{NUMBER_OF_STEPS}")
    print(f"Direction : {direction_name}")
    print(f"J5 move   : {STEP_DEG:+.1f}°")
    print("----------------------------------------------")


    # --------------------------------------------------------
    # Read current J5
    # --------------------------------------------------------

    error, state = robot.GetRobotRealTimeState()

    if error != 0:

        print("ERROR: Cannot read robot state.")
        robot.ImmStopJOG()
        sys.exit(1)

    before_j5 = state.jt_cur_pos[4]

    print(f"J5 before: {before_j5:.3f}°")


    # --------------------------------------------------------
    # Start JOG
    # --------------------------------------------------------

    error = robot.StartJOG(
        0,          # Joint reference
        5,          # J5
        direction,  # 1 = positive / 0 = negative
        STEP_DEG,   # JOG distance
        VEL,        # Velocity
        ACC         # Acceleration
    )

    print("StartJOG error:", error)


    # --------------------------------------------------------
    # Check JOG command
    # --------------------------------------------------------

    if error != 0:

        print("\n==============================================")
        print("              JOG ERROR")
        print("==============================================")

        print(f"Error code: {error}")
        print(f"J5 position: {before_j5:.3f}°")

        print("\nStopping movement.")

        robot.ImmStopJOG()

        sys.exit(1)


    # --------------------------------------------------------
    # Allow movement
    # --------------------------------------------------------

    print(f"Moving for {MOVE_TIME:.1f} seconds...")

    time.sleep(MOVE_TIME)


    # --------------------------------------------------------
    # Stop JOG
    # --------------------------------------------------------

    stop_error = robot.StopJOG(1)

    print("StopJOG error:", stop_error)


    if stop_error != 0:

        print("WARNING: StopJOG returned an error.")

        robot.ImmStopJOG()

        sys.exit(1)


    # --------------------------------------------------------
    # Read actual J5 position
    # --------------------------------------------------------

    time.sleep(0.2)

    error, state = robot.GetRobotRealTimeState()

    if error != 0:

        print("ERROR: Cannot read robot state.")

        robot.ImmStopJOG()

        sys.exit(1)


    after_j5 = state.jt_cur_pos[4]

    actual_step = after_j5 - before_j5

    total_actual = after_j5 - initial_j5


    # --------------------------------------------------------
    # Display result
    # --------------------------------------------------------

    print(f"J5 after : {after_j5:.3f}°")
    print(f"This step: {actual_step:+.3f}°")
    print(f"Total    : {total_actual:+.3f}°")


    # --------------------------------------------------------
    # Pause before next step
    # --------------------------------------------------------

    if step_number < NUMBER_OF_STEPS:

        time.sleep(PAUSE_TIME)


# ============================================================
# FINAL RESULT
# ============================================================

error, final_state = robot.GetRobotRealTimeState()

if error != 0:

    print("\nUnable to read final robot state.")
    sys.exit(1)


final_j5 = final_state.jt_cur_pos[4]

actual_total = final_j5 - initial_j5


# ============================================================
# COMPLETE
# ============================================================

print("\n==============================================")
print("              TILT COMPLETE")
print("==============================================")

print(f"Direction        : {direction_name}")
print(f"Initial J5       : {initial_j5:.3f}°")
print(f"Final J5         : {final_j5:.3f}°")
print(f"Requested total  : {total_requested:+.3f}°")
print(f"Actual movement  : {actual_total:+.3f}°")

print("==============================================")