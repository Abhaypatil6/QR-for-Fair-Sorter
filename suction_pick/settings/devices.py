"""Which camera reads the QR codes. /dev/video numbers CHANGE when cameras are replugged or the PC reboots
(today the Razer is /dev/video8 and the Orbbec Gemini 2 is /dev/video2, earlier it was the other way round),
so the QR camera is found by NAME, not by number:

  QR_CAMERA_INDEX = -1      automatic: the capture node of the camera whose name contains QR_CAMERA_NAME
  QR_CAMERA_INDEX = 8       force one /dev/video number (the code still refuses a node that belongs to the Orbbec)

The Orbbec Gemini 2 is used for depth / planning ONLY, never for QR. See the names with:
    for d in /sys/class/video4linux/video*; do echo $d $(cat $d/name); done      (or: v4l2-ctl --list-devices)
"""

QR_CAMERA_INDEX = -1
QR_CAMERA_NAME = "Razer"                 # part of the webcam's name, case-insensitive
NOT_QR_CAMERA = ("orbbec", "gemini")     # names that must never be used for 


# Digital output that runs the suction MOTOR (pump). It is switched ON when a run starts and stays ON between all
# cycles (the gripper's own suction output, --vacuum_do, still switches on near the parcel and off at the release).
# It is switched OFF when the run ends cleanly. -1 = no separate motor output (nothing is switched).
# Set the DO number of your motor here, or use --motor_do N / the web page setting.
SUCTION_MOTOR_DO = -1


# QR scan position, taught on the pendant (joint angles J1..J6, degrees). After the pick the arm goes HERE (a joint
# move, parcel in the gripper) and does the QR scan / J6 turn / J5 tilt from this position, which is clear of the
# side-mounted QR camera. Base-frame Cartesian at teaching time: X 623.4  Y -675.2  Z 882.1  RX -176.7  RY 1.9  RZ -174.0.
# Re-teach: jog the robot there on the pendant, then copy the six joint values here (or pass --qr_scan_joints).
QR_SCAN_JOINTS = [-34.637, -111.206, -40.764, -114.475, 88.749, 49.425]

# PRE-TILT position, taught on the pendant (joints J1..J6, degrees): if no QR code was found after the J6 turn, the arm
# goes HERE first and only then tilts J5. Tool-frame Cartesian at teaching time: X 508.6  Y -771.1  Z 869.9  RX -133.3  RY -77.0  RZ 175.4. If the tilt is already part of this position, run with --qr_j5_deg 0 (no extra tilt).
QR_PRE_TILT_JOINTS = [-29.884, -114.096, -47.438, -170.788, 19.339, 73.197]


# DROP position, taught on the pendant (joints J1..J6, degrees), 2026-12-02. After the QR search the arm goes HOME,
# then HERE (a joint move, parcel in the gripper), releases the parcel, and goes back HOME for the next pick.
# Base-frame Cartesian at teaching time: X 802.537  Y -434.095  Z 823.271  RX -178.984  RY -4.539  RZ -58.926.
# Re-teach: jog the robot there on the pendant and copy the six joint values here (or pass --drop_joints).
# --no_drop_pose = the old behaviour (hold at home, release at home).
DROP_JOINTS = [-15.788, -105.495, -67.999, -92.494, 87.638, -46.985]
