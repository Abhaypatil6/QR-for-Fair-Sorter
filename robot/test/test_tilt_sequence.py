import sys
import time

# FAIRINO SDK
sys.path.insert(0, "robot/sdk")
import Robot


# ============================================================
# ROBOT CONNECTION
# ============================================================

ROBOT_IP = "192.168.58.2"

robot = Robot.RPC(ROBOT_IP)

print("\n========================================")
print("        QR FAIR SORTER - MOTION TEST")
print("========================================")
print(f"Robot IP: {ROBOT_IP}")


# ============================================================
# POSITIONS
# ============================================================

first_pos = [
    455.6266174316406,
    -766.5277709960938,
    662.4684448242188,
    -179.971435546875,
    0.024833673611283302,
    6.191387910803314e-06,
]

second_pos = [
    -411.1393127441406,
    -435.54498291015625,
    268.0972900390625,
    177.53306579589844,
    1.9420628547668457,
    166.4110565185547,
]

third_pos = [
    -411.1390686035156,
    -435.5445251464844,
    -210.62852478027344,
    177.53305053710938,
    1.9420535564422607,
    166.4108428955078,
]


# ============================================================
# J5 TILT SETTINGS
# ============================================================

TILT_DEG = 40.0

# Your calibration:
# 10 degrees ≈ 3.7 seconds
TIME_PER_DEGREE = 3.7 / 10.0

TILT_TIME = TILT_DEG * TIME_PER_DEGREE

# Conservative J5 positive limit.
# Actual observed limit was approximately +175 degrees.
MAX_SAFE_J5 = 170.0


print("\nTilt configuration:")
print(f"J5 tilt angle : {TILT_DEG} degrees")
print(f"Tilt time     : {TILT_TIME:.2f} seconds")


# ============================================================
# CONVERT CARTESIAN POSITIONS TO JOINT POSITIONS
# ============================================================

print("\nConverting positions to joint coordinates...")

error, first_joint = robot.GetInverseKin(0, first_pos, -1)

if error != 0:
    print(f"ERROR: First position inverse kinematics failed. Error: {error}")
    exit()

error, second_joint = robot.GetInverseKin(0, second_pos, -1)

if error != 0:
    print(f"ERROR: Second position inverse kinematics failed. Error: {error}")
    exit()

error, third_joint = robot.GetInverseKin(0, third_pos, -1)

if error != 0:
    print(f"ERROR: Third position inverse kinematics failed. Error: {error}")
    exit()

print("Position conversion successful.")


# ============================================================
# MOVE TO FIRST POSITION
# ============================================================

print("\n----------------------------------------")
print("1. MOVING TO FIRST POSITION")
print("----------------------------------------")

robot.MoveJ(
    first_joint,
    tool=0,
    user=0,
    vel=50,
)

time.sleep(2)

print("First position reached.")


# ============================================================
# MOVE TO SECOND POSITION
# ============================================================

print("\n----------------------------------------")
print("2. MOVING TO SECOND POSITION")
print("----------------------------------------")

robot.MoveJ(
    second_joint,
    tool=0,
    user=0,
    vel=50,
)

time.sleep(2)

print("Second position reached.")


# ============================================================
# READ NORMAL J5 POSITION
# ============================================================

error, current_joints = robot.GetActualJointPosDegree()

if error != 0:
    print(f"ERROR: Could not read joint position. Error: {error}")
    exit()

normal_j5 = current_joints[4]

print("\n----------------------------------------")
print("J5 POSITION")
print("----------------------------------------")
print(f"Normal J5 position: {normal_j5:.3f} degrees")


# ============================================================
# SAFETY CHECK BEFORE POSITIVE J5 TILT
# ============================================================

target_j5 = normal_j5 + TILT_DEG

print(f"Target J5 position: {target_j5:.3f} degrees")

if target_j5 > MAX_SAFE_J5:
    print("\nERROR: Requested tilt would move J5 too close to")
    print("the positive J5 limit.")
    print(f"Normal J5 : {normal_j5:.3f}")
    print(f"Requested : {target_j5:.3f}")
    print(f"Safe limit: {MAX_SAFE_J5:.3f}")
    print("\nMovement cancelled.")
    exit()


# ============================================================
# TILT J5 +40 DEGREES
# ============================================================

print("\n----------------------------------------")
print(f"3. TILTING J5 +{TILT_DEG:.0f} DEGREES")
print("----------------------------------------")

print("J5 moving in positive direction...")

result = robot.StartJOG(
    0,              # ref = joint
    5,              # nb = J5
    1,              # dir = positive
    TILT_DEG,       # maximum movement
    20.0,           # velocity
    100.0           # acceleration
)

print(f"StartJOG result: {result}")

if result != 0:
    print("ERROR: J5 positive movement failed.")
    exit()

time.sleep(TILT_TIME)

robot.StopJOG(0)

print("J5 positive movement stopped.")

time.sleep(1)


# ============================================================
# READ TILTED J5 POSITION
# ============================================================

error, tilted_joints = robot.GetActualJointPosDegree()

if error != 0:
    print(f"ERROR: Could not read tilted J5 position. Error: {error}")
    exit()

tilted_j5 = tilted_joints[4]

print("\nTilted J5 position:")
print(f"{tilted_j5:.3f} degrees")

print(f"Actual movement: {tilted_j5 - normal_j5:.3f} degrees")


# ============================================================
# HOLD TILT
# ============================================================

print("\nHolding tilted position for 2 seconds...")

time.sleep(2)


# ============================================================
# RETURN J5 TO NORMAL POSITION
# ============================================================

print("\n----------------------------------------")
print("4. RETURNING J5 TO NORMAL")
print("----------------------------------------")

print("J5 moving in negative direction...")

result = robot.StartJOG(
    0,              # ref = joint
    5,              # nb = J5
    0,              # dir = negative
    TILT_DEG,       # maximum movement
    20.0,           # velocity
    100.0           # acceleration
)

print(f"StartJOG result: {result}")

if result != 0:
    print("ERROR: J5 return movement failed.")
    exit()

time.sleep(TILT_TIME)

robot.StopJOG(0)

print("J5 return movement stopped.")

time.sleep(1)


# ============================================================
# VERIFY J5 RETURNED
# ============================================================

error, final_joints = robot.GetActualJointPosDegree()

if error != 0:
    print(f"ERROR: Could not read final J5 position. Error: {error}")
    exit()

final_j5 = final_joints[4]

difference = final_j5 - normal_j5

print("\n----------------------------------------")
print("J5 RETURN CHECK")
print("----------------------------------------")
print(f"Original J5 : {normal_j5:.3f} degrees")
print(f"Final J5    : {final_j5:.3f} degrees")
print(f"Difference  : {difference:.3f} degrees")


# ============================================================
# MOVE TO THIRD POSITION
# ============================================================

print("\n----------------------------------------")
print("5. MOVING TO THIRD POSITION")
print("----------------------------------------")

robot.MoveJ(
    third_joint,
    tool=0,
    user=0,
    vel=50,
)

time.sleep(2)

print("Third position reached.")


# ============================================================
# COMPLETE
# ============================================================

print("\n========================================")
print("        MOTION TEST COMPLETED")
print("========================================")

print("""
Sequence completed:

START
  ↓
FIRST POSITION
  ↓
SECOND POSITION
  ↓
J5 +40° TILT
  ↓
WAIT 2 SECONDS
  ↓
J5 RETURN TO NORMAL
  ↓
THIRD POSITION
""")
