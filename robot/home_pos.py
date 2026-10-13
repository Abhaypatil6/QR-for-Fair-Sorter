import sys
from pathlib import Path

sys.path.insert(0, "sdk")

import Robot


def home_pos():

    robot = Robot.RPC("192.168.58.2")
    print("Current robot pos:", robot.GetActualTCPPose())

    x_pos = [
        166.09036254882812,
        -52.168251037597656,
        457.07244873046875,
        178.88697814941406,
        1.3401682376861572,
        -0.6314912438392639,
    ]
    robot.MoveL(x_pos, tool=0, vel=20, user=0)


if __name__ == "__main__":
    home_pos()