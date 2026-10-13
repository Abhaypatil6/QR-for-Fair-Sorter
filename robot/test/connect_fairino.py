# from EndLua import error

import sys
import rich
from pathlib import Path
import logging
import time
import os

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)
sys.path.insert(
    0, str(Path(__file__).parent.parent / "fairino_driver" / "fairino_driver")
)
import Robot

index = 2
act = 1
max_time = 30000
block = 0
# Add the fairino_driver package directory so Robot.py is importable


robot = Robot.RPC("192.168.58.2")


def get_current_pose():
    """Return current TCP Cartesian pose."""
    return robot.GetActualTCPPose()


def align_robot(pose_data: str):
    return {pose_data}


def move_robot(target_pose):
    rich.print("[green] moving to pose data .... [/green]", target_pose)
    ret, joint_pos = robot.GetInverseKin(0, target_pose, -1)
    rich.print("[green]joint pos .... [/green] ", joint_pos)
    robot.MoveJ(joint_pos, tool=0, vel=80, user=0)


def start_pose():
    # Include the pose of the fairino cobot we need to move .

    pose = get_current_pose()
    rich.print(f"getting pose data >>> {pose}")
    pose = list(pose)
    pose[1][2] = 268.0972900390625
    rich.print("New pose data >>> ", pose[1])
    inital_pose = [
        489.1857604980469,
        565.5048217773438,
        803.2855224609375,
        169.81834411621094,
        11.262420654296875,
        -0.4903348684310913,
    ]
    target_pose = [
        515.9035034179688,
        613.258056640625,
        289.60662841796875,
        178.12928771972656,
        6.241486549377441,
        2.8466153144836426,
    ]
    # move_robot(target_pose)
    move_robot(inital_pose)


if __name__ == "__main__":
    start_pose()
