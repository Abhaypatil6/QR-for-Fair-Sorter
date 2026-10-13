import sys
import time

# ============================================================
# FAIRINO SDK
# ============================================================

sys.path.insert(0, "sdk")

import Robot


# ============================================================
# ROBOT CONFIGURATION
# ============================================================

ROBOT_IP = "192.168.58.2"

MOVE_VELOCITY = 20


# ============================================================
# J5 TILT CONFIGURATION
# ============================================================

# Positive J5 = RIGHT tilt
TILT_DEG = 80.0

# Maximum allowed J5 angle
MAX_J5_ANGLE = 173.0

# Wait while the box is tilted
WAIT_AFTER_TILT = 3.0

# J5 angle tolerance
J5_TOLERANCE = 0.8

# Maximum time allowed for J5 movement
J5_TIMEOUT = 25.0


# ============================================================
# P1 — HOME
# ============================================================

P1_HOME = [
    166.087,
    -52.175,
    456.948,
    178.878,
    1.346,
    -0.634,
]


# ============================================================
# P2 — FORWARD / ABOVE PICK
# ============================================================

P2_FORWARD = [
    471.249,
    445.039,
    861.059,
    176.839,
    10.288,
    7.116,
]


# ============================================================
# P3 — DOWN / PICK
# ============================================================

P3_PICK = [
    469.267,
    419.224,
    294.476,
    177.709,
    0.179,
    -1.103,
]


# ============================================================
# P4 — UP AFTER PICK
# ============================================================

P4_UP = [
    492.199,
    461.359,
    758.278,
    179.608,
    1.575,
    -1.118,
]


# ============================================================
# P5 — FIRST POSITION AFTER J5 RESTORE
# ============================================================

P5_FIRST = [
    513.365,
    -560.149,
    664.592,
    173.579,
    2.045,
    -92.889,
]


# ============================================================
# P6 — SECOND POSITION
# ============================================================

P6_SECOND = [
    -141.698,
    -716.429,
    584.309,
    168.107,
    5.475,
    -146.435,
]


# ============================================================
# P7 — THIRD POSITION
# ============================================================

P7_THIRD = [
    -570.659,
    -387.607,
    474.976,
    176.969,
    -0.106,
    170.119,
]


# ============================================================
# P8 — DOWN / DROP
# ============================================================

P8_DROP = [
    -511.976,
    -403.754,
    -123.369,
    174.279,
    7.725,
    173.419,
]


# ============================================================
# CONNECT TO ROBOT
# ============================================================

print()
print("========================================")
print("       FAIRINO ROBOT CONNECTION")
print("========================================")

robot = Robot.RPC(ROBOT_IP)

print()
print("Robot connected.")
print("Robot IP:", ROBOT_IP)


# ============================================================
# READ CURRENT JOINTS
# ============================================================

def get_current_joints():

    error, joints = robot.GetActualJointPosDegree()

    if error != 0:

        print()
        print("ERROR: Unable to read current joint positions.")
        print("Error code:", error)

        return None

    return joints


# ============================================================
# READ CURRENT J5
# ============================================================

def get_current_j5():

    joints = get_current_joints()

    if joints is None:
        return None

    return joints[4]


# ============================================================
# PRINT CURRENT JOINTS
# ============================================================

def print_current_joints():

    joints = get_current_joints()

    if joints is None:
        return False

    print()
    print("Current joint positions:")

    for index, value in enumerate(joints, start=1):

        print(f"J{index}: {value:.3f}°")

    return True


# ============================================================
# CHECK ROBOT STATUS
# ============================================================

def check_robot_status():

    print()
    print("========================================")
    print("       CHECKING ROBOT STATUS")
    print("========================================")

    error, state = robot.GetRobotRealTimeState()

    if error != 0:

        print()
        print("ERROR: Could not read robot status.")
        print("Error code:", error)

        return False

    print()
    print("Robot mode   :", state.robot_mode)
    print("Enable state :", state.rbtEnableState)
    print("Emergency    :", state.EmergencyStop)
    print("Safety stop0 :", state.safety_stop0_state)
    print("Safety stop1 :", state.safety_stop1_state)
    print("Collision    :", state.collisionState)
    print("Motion done  :", state.motion_done)

    if state.EmergencyStop != 0:

        print()
        print("ERROR: Emergency stop is active.")

        return False

    if state.safety_stop0_state != 0:

        print()
        print("ERROR: Safety stop 0 is active.")

        return False

    if state.safety_stop1_state != 0:

        print()
        print("ERROR: Safety stop 1 is active.")

        return False

    if state.collisionState != 0:

        print()
        print("ERROR: Collision state is active.")

        return False

    return True


# ============================================================
# MOVE TO A TAUGHT CARTESIAN POINT
#
# We calculate IK immediately before the movement.
# This avoids calculating all points from one old robot state.
# ============================================================

def move_to_point(point_name, pose):

    print()
    print()
    print("########################################")
    print(f"# MOVING TO {point_name}")
    print("########################################")

    print()
    print("Cartesian coordinates:")

    print(f"X  = {pose[0]:.3f}")
    print(f"Y  = {pose[1]:.3f}")
    print(f"Z  = {pose[2]:.3f}")
    print(f"RX = {pose[3]:.3f}")
    print(f"RY = {pose[4]:.3f}")
    print(f"RZ = {pose[5]:.3f}")

    # --------------------------------------------------------
    # CALCULATE IK
    # --------------------------------------------------------

    print()
    print("Calculating IK...")

    error, joints = robot.GetInverseKin(
        0,
        pose,
        -1
    )

    print("IK error:", error)

    if error != 0:

        print()
        print("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
        print(f"ERROR: IK FAILED FOR {point_name}")
        print("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")

        return False

    print()
    print("IK joint solution:")

    for index, value in enumerate(joints, start=1):

        print(f"J{index}: {value:.3f}°")

    # --------------------------------------------------------
    # MOVE USING PTP / MOVEJ
    # --------------------------------------------------------

    print()
    print(f"Moving to {point_name}...")
    print(f"Velocity: {MOVE_VELOCITY}")

    result = robot.MoveJ(
        joints,
        tool=0,
        user=0,
        vel=MOVE_VELOCITY,
        acc=0.0,
        ovl=100.0,
        blendT=-1.0
    )

    print("MoveJ result:", result)

    if result != 0:

        print()
        print("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
        print(f"ERROR: MOVEMENT FAILED FOR {point_name}")
        print("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")

        return False

    # --------------------------------------------------------
    # WAIT A LITTLE FOR STATE UPDATE
    # --------------------------------------------------------

    time.sleep(1.0)

    print()
    print(f"SUCCESS: {point_name} reached.")

    print_current_joints()

    return True


# ============================================================
# J5 RIGHT TILT
#
# This is angle-controlled.
# We do NOT simply wait 15 seconds.
# ============================================================

def tilt_j5_right():

    print()
    print()
    print("########################################")
    print("# J5 RIGHT TILT +80°")
    print("########################################")

    # --------------------------------------------------------
    # READ CURRENT J5
    # --------------------------------------------------------

    normal_j5 = get_current_j5()

    if normal_j5 is None:

        print()
        print("ERROR: Could not read J5.")

        return None

    print()
    print(f"Normal J5 : {normal_j5:.3f}°")
    print(f"Tilt      : +{TILT_DEG:.3f}°")

    target_j5 = normal_j5 + TILT_DEG

    print(f"Target J5 : {target_j5:.3f}°")
    print(f"Safety limit: {MAX_J5_ANGLE:.3f}°")

    # --------------------------------------------------------
    # SAFETY CHECK
    # --------------------------------------------------------

    if target_j5 > MAX_J5_ANGLE:

        print()
        print("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
        print("J5 TILT SAFETY LIMIT")
        print("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")

        print(f"Current J5 : {normal_j5:.3f}°")
        print(f"Target J5  : {target_j5:.3f}°")

        print()
        print("Tilt cancelled.")

        return None

    # --------------------------------------------------------
    # START J5 POSITIVE / RIGHT
    # --------------------------------------------------------

    print()
    print("Starting J5 positive movement...")
    print("Direction: RIGHT")

    result = robot.StartJOG(
        0,              # Joint coordinate
        5,              # J5
        1,              # Positive direction
        TILT_DEG,       # Maximum movement
        20,             # Velocity
        100             # Acceleration
    )

    print("StartJOG result:", result)

    if result != 0:

        print()
        print("ERROR: Could not start J5 tilt.")

        return None

    # --------------------------------------------------------
    # MONITOR ACTUAL J5
    # --------------------------------------------------------

    start_time = time.time()

    while True:

        current_j5 = get_current_j5()

        if current_j5 is None:

            print()
            print()
            print("ERROR: Lost J5 position feedback.")

            robot.StopJOG(0)

            return None

        movement = current_j5 - normal_j5

        print(
            f"\rJ5 = {current_j5:.3f}°   "
            f"Movement = {movement:+.3f}°",
            end="",
            flush=True
        )

        # ----------------------------------------------------
        # TARGET REACHED
        # ----------------------------------------------------

        if current_j5 >= target_j5 - J5_TOLERANCE:

            break

        # ----------------------------------------------------
        # TIMEOUT
        # ----------------------------------------------------

        if time.time() - start_time > J5_TIMEOUT:

            print()
            print()
            print("ERROR: J5 tilt timeout.")

            robot.StopJOG(0)

            return None

        time.sleep(0.1)

    print()
    print()
    print("J5 target reached.")

    # --------------------------------------------------------
    # STOP JOG
    # --------------------------------------------------------

    stop_result = robot.StopJOG(0)

    print("StopJOG result:", stop_result)

    time.sleep(1.0)

    final_j5 = get_current_j5()

    if final_j5 is None:

        return None

    print()
    print("J5 tilt result:")
    print(f"Before : {normal_j5:.3f}°")
    print(f"After  : {final_j5:.3f}°")
    print(f"Change : {final_j5 - normal_j5:+.3f}°")

    return normal_j5


# ============================================================
# RESTORE J5
# ============================================================

def restore_j5(normal_j5):

    print()
    print()
    print("########################################")
    print("# RESTORING J5 TO NORMAL")
    print("########################################")

    current_j5 = get_current_j5()

    if current_j5 is None:

        print()
        print("ERROR: Could not read current J5.")

        return False

    difference = current_j5 - normal_j5

    print()
    print(f"Current J5 : {current_j5:.3f}°")
    print(f"Normal J5  : {normal_j5:.3f}°")
    print(f"Difference : {difference:+.3f}°")

    # --------------------------------------------------------
    # ALREADY NORMAL
    # --------------------------------------------------------

    if abs(difference) <= J5_TOLERANCE:

        print()
        print("J5 is already at normal position.")

        return True

    # --------------------------------------------------------
    # WE EXPECT CURRENT J5 TO BE ABOVE NORMAL
    # --------------------------------------------------------

    if difference < 0:

        print()
        print("ERROR: Current J5 is below the saved normal angle.")

        return False

    # --------------------------------------------------------
    # START NEGATIVE JOG
    # --------------------------------------------------------

    return_distance = abs(difference)

    print()
    print("Starting J5 negative movement...")
    print("Direction: RETURN TO NORMAL")
    print(f"Return distance: {return_distance:.3f}°")

    result = robot.StartJOG(
        0,                  # Joint coordinate
        5,                  # J5
        0,                  # Negative direction
        return_distance,    # Maximum distance
        20,                 # Velocity
        100                 # Acceleration
    )

    print("StartJOG result:", result)

    if result != 0:

        print()
        print("ERROR: Could not start J5 restore.")

        return False

    # --------------------------------------------------------
    # MONITOR J5
    # --------------------------------------------------------

    start_time = time.time()

    while True:

        current_j5 = get_current_j5()

        if current_j5 is None:

            print()
            print()
            print("ERROR: Lost J5 position feedback.")

            robot.StopJOG(0)

            return False

        difference = current_j5 - normal_j5

        print(
            f"\rJ5 = {current_j5:.3f}°   "
            f"Difference = {difference:+.3f}°",
            end="",
            flush=True
        )

        # ----------------------------------------------------
        # NORMAL POSITION REACHED
        # ----------------------------------------------------

        if abs(difference) <= J5_TOLERANCE:

            break

        # ----------------------------------------------------
        # TIMEOUT
        # ----------------------------------------------------

        if time.time() - start_time > J5_TIMEOUT:

            print()
            print()
            print("ERROR: J5 restore timeout.")

            robot.StopJOG(0)

            return False

        time.sleep(0.1)

    print()
    print()
    print("Normal J5 angle reached.")

    # --------------------------------------------------------
    # STOP JOG
    # --------------------------------------------------------

    stop_result = robot.StopJOG(0)

    print("StopJOG result:", stop_result)

    time.sleep(1.0)

    # --------------------------------------------------------
    # VERIFY
    # --------------------------------------------------------

    final_j5 = get_current_j5()

    if final_j5 is None:

        return False

    final_difference = final_j5 - normal_j5

    print()
    print("J5 restore result:")
    print(f"Normal J5 : {normal_j5:.3f}°")
    print(f"Final J5  : {final_j5:.3f}°")
    print(f"Difference: {final_difference:+.3f}°")

    if abs(final_difference) > J5_TOLERANCE:

        print()
        print("ERROR: J5 did not return accurately.")

        return False

    print()
    print("SUCCESS: J5 restored.")

    return True


# ============================================================
# MAIN PROGRAM
# ============================================================

print()
print("========================================")
print("       FAIRINO TAUGHT POINT SEQUENCE")
print("========================================")

print()
print("Sequence:")
print()
print("P1 HOME")
print("  ↓")
print("P2 FORWARD")
print("  ↓")
print("P3 DOWN / PICK")
print("  ↓")
print("P4 UP")
print("  ↓")
print("J5 RIGHT +80°")
print("  ↓")
print("WAIT")
print("  ↓")
print("J5 RESTORE")
print("  ↓")
print("P5 FIRST POSITION")
print("  ↓")
print("P6 SECOND POSITION")
print("  ↓")
print("P7 THIRD POSITION")
print("  ↓")
print("P8 DOWN / DROP")
print("  ↓")
print("DONE")


# ============================================================
# SAFETY STATUS CHECK
# ============================================================

if not check_robot_status():

    print()
    print("Sequence stopped.")

    sys.exit(1)


# ============================================================
# AUTOMATIC MODE
# ============================================================

print()
print("========================================")
print("       ROBOT SETUP")
print("========================================")

print()
print("Switching robot to AUTOMATIC mode...")

result = robot.Mode(0)

print("Mode result:", result)

if result != 0:

    print()
    print("ERROR: Could not switch to automatic mode.")

    sys.exit(1)


# ============================================================
# ENABLE ROBOT
# ============================================================

print()
print("Enabling robot...")

result = robot.RobotEnable(1)

print("Enable result:", result)

if result != 0:

    print()
    print("ERROR: Could not enable robot.")

    sys.exit(1)

time.sleep(1)


# ============================================================
# STEP 1 — HOME
# ============================================================

print()
print("========================================")
print("STEP 1 — P1 HOME")
print("========================================")

if not move_to_point(
    "P1 HOME",
    P1_HOME
):

    print()
    print("Sequence stopped at P1.")

    sys.exit(1)


# ============================================================
# STEP 2 — FORWARD
# ============================================================

print()
print("========================================")
print("STEP 2 — P2 FORWARD")
print("========================================")

if not move_to_point(
    "P2 FORWARD",
    P2_FORWARD
):

    print()
    print("Sequence stopped at P2.")

    sys.exit(1)


# ============================================================
# STEP 3 — DOWN / PICK
#
# NO GRIPPER ACTION YET.
# This only moves to the taught position.
# ============================================================

print()
print("========================================")
print("STEP 3 — P3 DOWN / PICK")
print("========================================")

if not move_to_point(
    "P3 DOWN / PICK",
    P3_PICK
):

    print()
    print("Sequence stopped at P3.")

    sys.exit(1)


# ============================================================
# STEP 4 — UP
#
# NO GRIPPER ACTION YET.
# ============================================================

print()
print("========================================")
print("STEP 4 — P4 UP")
print("========================================")

if not move_to_point(
    "P4 UP",
    P4_UP
):

    print()
    print("Sequence stopped at P4.")

    sys.exit(1)


# ============================================================
# STEP 5 — J5 RIGHT TILT
# ============================================================

print()
print("========================================")
print("STEP 5 — J5 RIGHT +80°")
print("========================================")

normal_j5 = tilt_j5_right()

if normal_j5 is None:

    print()
    print("Sequence stopped during J5 tilt.")

    sys.exit(1)


# ============================================================
# STEP 6 — WAIT WHILE TILTED
# ============================================================

print()
print("========================================")
print("STEP 6 — WAIT")
print("========================================")

print()
print(f"Waiting {WAIT_AFTER_TILT:.1f} seconds...")

time.sleep(WAIT_AFTER_TILT)

print("Wait complete.")


# ============================================================
# STEP 7 — RESTORE J5
# ============================================================

print()
print("========================================")
print("STEP 7 — RESTORE J5")
print("========================================")

if not restore_j5(normal_j5):

    print()
    print("Sequence stopped because J5")
    print("could not be restored.")

    sys.exit(1)


# ============================================================
# STEP 8 — P5 FIRST POSITION
# ============================================================

print()
print("========================================")
print("STEP 8 — P5 FIRST POSITION")
print("========================================")

if not move_to_point(
    "P5 FIRST POSITION",
    P5_FIRST
):

    print()
    print("Sequence stopped at P5.")

    sys.exit(1)


# ============================================================
# STEP 9 — P6 SECOND POSITION
# ============================================================

print()
print("========================================")
print("STEP 9 — P6 SECOND POSITION")
print("========================================")

if not move_to_point(
    "P6 SECOND POSITION",
    P6_SECOND
):

    print()
    print("Sequence stopped at P6.")

    sys.exit(1)


# ============================================================
# STEP 10 — P7 THIRD POSITION
# ============================================================

print()
print("========================================")
print("STEP 10 — P7 THIRD POSITION")
print("========================================")

if not move_to_point(
    "P7 THIRD POSITION",
    P7_THIRD
):

    print()
    print("Sequence stopped at P7.")

    sys.exit(1)


# ============================================================
# STEP 11 — P8 DOWN / DROP
#
# NO GRIPPER ACTION YET.
# This only moves to the taught drop position.
# ============================================================

print()
print("========================================")
print("STEP 11 — P8 DOWN / DROP")
print("========================================")

if not move_to_point(
    "P8 DOWN / DROP",
    P8_DROP
):

    print()
    print("Sequence stopped at P8.")

    sys.exit(1)


# ============================================================
# COMPLETE
# ============================================================

print()
print()
print("========================================")
print("       SEQUENCE COMPLETE")
print("========================================")

print()
print("P1 HOME")
print("  ↓")
print("P2 FORWARD")
print("  ↓")
print("P3 DOWN")
print("  ↓")
print("P4 UP")
print("  ↓")
print("J5 RIGHT +80°")
print("  ↓")
print("J5 RESTORE")
print("  ↓")
print("P5 FIRST")
print("  ↓")
print("P6 SECOND")
print("  ↓")
print("P7 THIRD")
print("  ↓")
print("P8 DOWN / DROP")
print("  ↓")
print("DONE")

print()
print("Final robot joint position:")

print_current_joints()

print()
print("Program finished.")