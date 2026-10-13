import sys
import time
import threading
import json
import re
from pathlib import Path
from datetime import datetime

import cv2
from openpyxl import load_workbook


# ============================================================
# FAIRINO SDK
# ============================================================

SDK_PATH = Path(__file__).resolve().parent / "sdk"
sys.path.insert(0, str(SDK_PATH))

import Robot


# ============================================================
# CONFIGURATION
# ============================================================

ROBOT_IP = "192.168.58.2"

# ============================================================
# QR CAMERA
# ============================================================
# CHANGE ONLY THIS LINE if the camera index changes.
#
# Example:
# /dev/video0
# /dev/video2
# /dev/video4
# /dev/video6
#
CAMERA_DEVICE = "/dev/video4"


# ============================================================
# PROJECT / EXCEL PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATABASE_FILE = (
    PROJECT_ROOT
    / "dataset"
    / "parcel_database.xlsx"
)


# ============================================================
# J5 TILT CONFIGURATION
# ============================================================

TILT_DEG = 80.0

MAX_J5_ANGLE = 173.0
MIN_J5_ANGLE = -173.0

J5_VELOCITY = 20
J5_ACCELERATION = 100

NORMAL_QR_WAIT = 1.5


# ============================================================
# CAMERA SETTINGS
# ============================================================

CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
CAMERA_FPS = 30


# ============================================================
# ROBOT POSITIONS
# ============================================================

HOME_POSITION = [
    166.09036254882812,
    -52.168251037597656,
    457.07244873046875,
    178.88697814941406,
    1.3401682376861572,
    -0.6314912438392639,
]


APPROACH_POSITION = [
    471.249,
    445.039,
    861.059,
    176.839,
    10.288,
    7.116,
]


PICK_POSITION = [
    469.267,
    419.224,
    294.476,
    177.709,
    0.179,
    -1.103,
]


QR_CHECK_POSITION = [
    492.199,
    461.359,
    758.278,
    179.608,
    1.575,
    -1.118,
]


POSITION_2 = [
    513.365,
    -560.149,
    664.592,
    173.579,
    2.045,
    -92.889,
]


POSITION_3 = [
    -141.698,
    -716.429,
    584.309,
    168.107,
    5.475,
    -146.435,
]


DROP_APPROACH = [
    -570.659,
    -387.607,
    474.976,
    176.969,
    -0.106,
    170.119,
]


DROP_POSITION = [
    -511.976,
    -403.754,
    -123.369,
    174.279,
    7.725,
    173.419,
]


# ============================================================
# GLOBAL VARIABLES
# ============================================================

robot = None
camera = None

camera_running = False
camera_thread = None

qr_detector = None

latest_qr = None
latest_qr_time = 0

camera_lock = threading.Lock()
excel_lock = threading.Lock()

qr_counts = {}

# Prevent duplicate processing while one QR is being processed
qr_processing = False

# Prevent repeated save in same robot cycle
current_cycle_qr_saved = False


# ============================================================
# PRINT HEADER
# ============================================================

def print_header(title):

    print()
    print("========================================")
    print(title)
    print("========================================")


# ============================================================
# CLEAR QR STATE
# ============================================================

def clear_qr_state():

    global latest_qr
    global latest_qr_time

    with camera_lock:

        latest_qr = None
        latest_qr_time = 0

    print("QR detection state cleared.")


# ============================================================
# EXCEL INITIALIZATION
# ============================================================

def initialize_excel():

    global qr_counts

    print_header("EXCEL INITIALIZATION")

    print("Excel file:")
    print(DATABASE_FILE)

    if not DATABASE_FILE.exists():

        raise FileNotFoundError(
            f"Excel database not found:\n{DATABASE_FILE}"
        )

    workbook = load_workbook(DATABASE_FILE)

    # ========================================================
    # PARCEL DATA
    # ========================================================

    if "Parcel_Data" not in workbook.sheetnames:

        raise RuntimeError(
            "Parcel_Data sheet not found in parcel_database.xlsx"
        )

    parcel_sheet = workbook["Parcel_Data"]

    parcel_headers = [
        cell.value
        for cell in parcel_sheet[1]
    ]

    required_headers = [

        "qr_id",
        "order_id",
        "product_name",
        "product_category",
        "quantity",
        "weight_kg",
        "order_date",
        "order_time",
        "delivery_agent",
        "delivery_agent_id",
        "delivery_place",
        "delivery_state",
        "delivery_area",
        "store_location",
        "shipper_name",
        "shipper_address",
        "receiver_name",
        "receiver_address",
        "status",
    ]

    for header in required_headers:

        if header not in parcel_headers:

            raise RuntimeError(
                f"Required column '{header}' not found in Parcel_Data."
            )

    # ========================================================
    # SCAN HISTORY
    # ========================================================

    expected_scan_headers = [

        "scan_time",
        "qr_id",
        "order_id",
        "product_name",
        "product_category",
        "quantity",
        "weight_kg",
        "order_date",
        "order_time",
        "delivery_agent",
        "delivery_agent_id",
        "delivery_place",
        "delivery_state",
        "delivery_area",
        "store_location",
        "shipper_name",
        "shipper_address",
        "receiver_name",
        "receiver_address",
        "status",
        "camera",
        "scan_count",
        "result",
        "cycle",
        "position",
    ]

    if "Scan_History" not in workbook.sheetnames:

        scan_sheet = workbook.create_sheet(
            "Scan_History"
        )

        scan_sheet.append(
            expected_scan_headers
        )

    else:

        scan_sheet = workbook["Scan_History"]

        current_headers = [
            cell.value
            for cell in scan_sheet[1]
        ]

        # Add missing columns instead of destroying existing data
        if current_headers != expected_scan_headers:

            print()
            print("Updating Scan_History columns...")

            old_rows = list(
                scan_sheet.iter_rows(
                    min_row=2,
                    values_only=True
                )
            )

            if scan_sheet.max_row > 1:

                scan_sheet.delete_rows(
                    2,
                    scan_sheet.max_row - 1
                )

            for col, header in enumerate(
                expected_scan_headers,
                start=1
            ):

                scan_sheet.cell(
                    row=1,
                    column=col
                ).value = header

            # Preserve useful old information
            for old_row in old_rows:

                if not old_row:
                    continue

                old_scan_time = (
                    old_row[0]
                    if len(old_row) > 0
                    else None
                )

                old_qr = (
                    old_row[1]
                    if len(old_row) > 1
                    else None
                )

                old_product = (
                    old_row[2]
                    if len(old_row) > 2
                    else None
                )

                old_place = (
                    old_row[3]
                    if len(old_row) > 3
                    else None
                )

                old_camera = (
                    old_row[4]
                    if len(old_row) > 4
                    else None
                )

                old_result = (
                    old_row[5]
                    if len(old_row) > 5
                    else None
                )

                scan_sheet.append([
                    old_scan_time,
                    old_qr,
                    None,
                    old_product,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    old_place,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    old_camera,
                    None,
                    old_result,
                    None,
                    None,
                ])

    # ========================================================
    # QR SUMMARY
    # ========================================================

    if "QR_Summary" not in workbook.sheetnames:

        summary_sheet = workbook.create_sheet(
            "QR_Summary"
        )

        summary_sheet.append([
            "qr_id",
            "product_name",
            "delivery_place",
            "total_scans",
            "first_scan",
            "last_scan",
        ])

    else:

        summary_sheet = workbook["QR_Summary"]

    # ========================================================
    # LOAD PREVIOUS COUNTS
    # ========================================================

    qr_counts = {}

    for row in summary_sheet.iter_rows(
        min_row=2,
        values_only=True
    ):

        if not row:
            continue

        qr_id = row[0]

        if not qr_id:
            continue

        try:

            count = int(
                row[3] or 0
            )

        except Exception:

            count = 0

        qr_counts[
            str(qr_id).strip()
        ] = count

    workbook.save(DATABASE_FILE)
    workbook.close()

    print()
    print("Parcel database loaded.")
    print("Excel ready.")


# ============================================================
# FIND PARCEL IN DATABASE
# ============================================================

def find_parcel(qr_value):

    qr_value = str(
        qr_value
    ).strip()

    workbook = load_workbook(
        DATABASE_FILE,
        read_only=True,
        data_only=True
    )

    sheet = workbook["Parcel_Data"]

    headers = [
        cell.value
        for cell in sheet[1]
    ]

    qr_index = headers.index(
        "qr_id"
    )

    for row in sheet.iter_rows(
        min_row=2,
        values_only=True
    ):

        if not row:
            continue

        value = row[qr_index]

        if value is None:
            continue

        if str(value).strip() == qr_value:

            parcel = {}

            for index, header in enumerate(
                headers
            ):

                if index < len(row):

                    parcel[header] = row[index]

                else:

                    parcel[header] = None

            workbook.close()

            return parcel

    workbook.close()

    return None


# ============================================================
# EXTRACT QR ID
# ============================================================

def extract_qr_id(raw_data):

    """
    Extract ONLY the PKG ID from the QR.

    Example:

        PKG-000005

    or:

        PKG-000005
        Order ID: ORD-000005
        Product: Laptop

    Result:

        PKG-000005
    """

    if raw_data is None:
        return None

    raw_data = str(
        raw_data
    ).strip()

    if not raw_data:
        return None

    # ========================================================
    # JSON QR
    # ========================================================

    try:

        data = json.loads(
            raw_data
        )

        if isinstance(
            data,
            dict
        ):

            qr_id = data.get(
                "qr_id"
            )

            if qr_id:

                return str(
                    qr_id
                ).strip().upper()

    except Exception:
        pass

    # ========================================================
    # SEARCH FOR PKG-XXXXXX
    # ========================================================

    match = re.search(
        r"PKG-\d+",
        raw_data,
        re.IGNORECASE
    )

    if match:

        return match.group(
            0
        ).upper()

    # ========================================================
    # FALLBACK
    # ========================================================

    lines = [

        line.strip()
        for line in raw_data.splitlines()
        if line.strip()

    ]

    if lines:

        return lines[0]

    return None


# ============================================================
# SAVE SCAN TO EXCEL
# ============================================================

def save_scan_to_excel(
    qr_value,
    cycle_number,
    position
):

    if not qr_value:
        return False

    qr_value = extract_qr_id(
        qr_value
    )

    if not qr_value:
        return False

    print()
    print_header(
        "READING PARCEL DATABASE"
    )

    print(
        "QR ID:",
        qr_value
    )

    # ========================================================
    # FIND PARCEL
    # ========================================================

    parcel = find_parcel(
        qr_value
    )

    if parcel is None:

        print()
        print(
            "ERROR: QR ID was not found"
        )

        print(
            "in Parcel_Data:"
        )

        print(
            qr_value
        )

        return False

    timestamp = datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    with excel_lock:

        workbook = load_workbook(
            DATABASE_FILE
        )

        scan_sheet = workbook[
            "Scan_History"
        ]

        summary_sheet = workbook[
            "QR_Summary"
        ]

        # ====================================================
        # UPDATE COUNT
        # ====================================================

        old_count = qr_counts.get(
            qr_value,
            0
        )

        new_count = (
            old_count + 1
        )

        qr_counts[
            qr_value
        ] = new_count

        # ====================================================
        # SAVE SCAN HISTORY
        # ====================================================

        scan_headers = [
            cell.value
            for cell in scan_sheet[1]
        ]

        scan_row = []

        for header in scan_headers:

            if header == "scan_time":

                value = timestamp

            elif header == "camera":

                value = CAMERA_DEVICE

            elif header == "scan_count":

                value = new_count

            elif header == "result":

                value = "Success"

            elif header == "cycle":

                value = cycle_number

            elif header == "position":

                value = position

            else:

                value = parcel.get(
                    header
                )

            scan_row.append(
                value
            )

        scan_sheet.append(
            scan_row
        )

        # ====================================================
        # FIND QR IN SUMMARY
        # ====================================================

        found_row = None

        for row_number in range(
            2,
            summary_sheet.max_row + 1
        ):

            existing_qr = (
                summary_sheet.cell(
                    row=row_number,
                    column=1
                ).value
            )

            if (

                existing_qr is not None

                and str(
                    existing_qr
                ).strip()
                == qr_value

            ):

                found_row = row_number

                break

        # ====================================================
        # NEW QR
        # ====================================================

        if found_row is None:

            summary_sheet.append([

                qr_value,

                parcel.get(
                    "product_name"
                ),

                parcel.get(
                    "delivery_place"
                ),

                new_count,

                timestamp,

                timestamp,

            ])

        # ====================================================
        # EXISTING QR
        # ====================================================

        else:

            summary_sheet.cell(
                row=found_row,
                column=2
            ).value = parcel.get(
                "product_name"
            )

            summary_sheet.cell(
                row=found_row,
                column=3
            ).value = parcel.get(
                "delivery_place"
            )

            summary_sheet.cell(
                row=found_row,
                column=4
            ).value = new_count

            first_scan = (
                summary_sheet.cell(
                    row=found_row,
                    column=5
                ).value
            )

            if not first_scan:

                summary_sheet.cell(
                    row=found_row,
                    column=5
                ).value = timestamp

            summary_sheet.cell(
                row=found_row,
                column=6
            ).value = timestamp

        # ====================================================
        # SAVE
        # ====================================================

        workbook.save(
            DATABASE_FILE
        )

        workbook.close()

    # ========================================================
    # DISPLAY INFORMATION
    # ========================================================

    print()
    print("========================================")
    print("          PARCEL SCAN SUCCESS")
    print("========================================")

    print(
        "QR ID          :",
        parcel.get("qr_id")
    )

    print(
        "Order ID       :",
        parcel.get("order_id")
    )

    print(
        "Product        :",
        parcel.get("product_name")
    )

    print(
        "Category       :",
        parcel.get("product_category")
    )

    print(
        "Quantity       :",
        parcel.get("quantity")
    )

    print(
        "Weight         :",
        parcel.get("weight_kg")
    )

    print(
        "Delivery Agent :",
        parcel.get("delivery_agent")
    )

    print(
        "Delivery Place :",
        parcel.get("delivery_place")
    )

    print(
        "Store          :",
        parcel.get("store_location")
    )

    print(
        "Scan Count     :",
        new_count
    )

    print(
        "Cycle          :",
        cycle_number
    )

    print(
        "Position       :",
        position
    )

    print("========================================")

    print()
    print(
        "Excel updated successfully:"
    )

    print(
        DATABASE_FILE
    )

    return True


# ============================================================
# CAMERA THREAD
# ============================================================

def camera_loop():

    global camera_running
    global latest_qr
    global latest_qr_time

    print()
    print(
        "Camera thread started."
    )

    print(
        "Camera device:",
        CAMERA_DEVICE
    )

    while camera_running:

        if camera is None:

            time.sleep(0.05)

            continue

        ret, frame = camera.read()

        if not ret:

            time.sleep(0.03)

            continue

        detected_qr = None
        points = None

        # ====================================================
        # DO NOT PROCESS NEW QR WHILE SAVING
        # ====================================================

        if not qr_processing:

            try:

                data, points, _ = (
                    qr_detector.detectAndDecode(
                        frame
                    )
                )

                if data:

                    detected_qr = extract_qr_id(
                        data
                    )

            except Exception:

                detected_qr = None

        # ====================================================
        # UPDATE QR
        # ====================================================

        if detected_qr:

            with camera_lock:

                latest_qr = detected_qr

                latest_qr_time = time.time()

        # ====================================================
        # DRAW QR BOX
        # ====================================================

        if points is not None:

            try:

                points = points.astype(
                    int
                )

                for i in range(4):

                    p1 = tuple(
                        points[0][i]
                    )

                    p2 = tuple(
                        points[0][
                            (i + 1) % 4
                        ]
                    )

                    cv2.line(
                        frame,
                        p1,
                        p2,
                        (0, 255, 0),
                        3
                    )

            except Exception:

                pass

        # ====================================================
        # CAMERA STATUS
        # ====================================================

        if detected_qr:

            cv2.putText(
                frame,
                "QR DETECTED",
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.1,
                (0, 255, 0),
                3
            )

            cv2.putText(
                frame,
                detected_qr[:70],
                (30, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 0),
                2
            )

        else:

            cv2.putText(
                frame,
                "QR NOT DETECTED",
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.1,
                (0, 0, 255),
                3
            )

        cv2.putText(
            frame,
            f"CAMERA: {CAMERA_DEVICE}",
            (30, 130),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            "ESC = stop camera",
            (30, 165),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2
        )

        # ====================================================
        # SHOW CAMERA
        # ====================================================

        try:

            cv2.imshow(
                "QR CAMERA - video6",
                frame
            )

            key = (
                cv2.waitKey(1)
                & 0xFF
            )

            if key == 27:

                print()
                print(
                    "ESC pressed."
                )

                camera_running = False

                break

        except Exception:

            camera_running = False

            break

        time.sleep(0.01)

    print()
    print(
        "Camera thread stopped."
    )


# ============================================================
# GET CURRENT J5
# ============================================================

def get_current_j5():

    try:

        error, state = (
            robot.GetRobotRealTimeState()
        )

        if error != 0:

            print(
                "Robot state error:",
                error
            )

            return None

        return float(
            state.jt_cur_pos[4]
        )

    except Exception as e:

        print(
            "Could not read J5:",
            e
        )

        return None


# ============================================================
# J5 RIGHT TILT
# ============================================================

def tilt_j5_right():

    print_header(
        "J5 RIGHT TILT"
    )

    current_j5 = get_current_j5()

    if current_j5 is None:

        return False

    target_j5 = (
        current_j5 + TILT_DEG
    )

    print(
        f"Current J5 : {current_j5:.3f}°"
    )

    print(
        f"Tilt       : +{TILT_DEG:.3f}°"
    )

    print(
        f"Target J5  : {target_j5:.3f}°"
    )

    print(
        f"Safety max : {MAX_J5_ANGLE:.3f}°"
    )

    if target_j5 > MAX_J5_ANGLE:

        print()
        print(
            "J5 TILT SAFETY LIMIT"
        )

        print(
            "Tilt cancelled."
        )

        return False

    # ========================================================
    # START JOG
    # ========================================================

    print()
    print(
        "Moving J5 directly..."
    )

    error = robot.StartJOG(
        0,
        5,
        1,
        TILT_DEG,
        J5_VELOCITY,
        J5_ACCELERATION
    )

    print(
        "StartJOG error:",
        error
    )

    if error != 0:

        print(
            "ERROR: J5 tilt failed."
        )

        return False

    # ========================================================
    # MONITOR
    # ========================================================

    start_time = time.time()

    timeout = 8.0

    reached = False

    while (
        time.time() - start_time
        < timeout
    ):

        current = get_current_j5()

        if current is None:

            time.sleep(0.05)

            continue

        print(
            f"\rJ5: {current:.3f}°",
            end="",
            flush=True
        )

        if current >= (
            target_j5 - 1.0
        ):

            reached = True

            break

        time.sleep(0.05)

    print()

    try:

        robot.StopJOG(1)

    except Exception:

        pass

    time.sleep(0.3)

    final_j5 = get_current_j5()

    if final_j5 is not None:

        print(
            f"Final J5: {final_j5:.3f}°"
        )

    if reached:

        print(
            "J5 +80° tilt complete."
        )

        return True

    print(
        "WARNING: J5 did not reach target."
    )

    return False


# ============================================================
# J5 RESTORE
# ============================================================

def restore_j5():

    print_header(
        "J5 RESTORE"
    )

    current_j5 = get_current_j5()

    if current_j5 is None:

        return False

    target_j5 = (
        current_j5 - TILT_DEG
    )

    print(
        f"Current J5 : {current_j5:.3f}°"
    )

    print(
        f"Restore    : -{TILT_DEG:.3f}°"
    )

    print(
        f"Target J5  : {target_j5:.3f}°"
    )

    if target_j5 < MIN_J5_ANGLE:

        print(
            "J5 restore safety limit."
        )

        return False

    print()
    print(
        "Restoring J5 directly..."
    )

    error = robot.StartJOG(
        0,
        5,
        2,
        TILT_DEG,
        J5_VELOCITY,
        J5_ACCELERATION
    )

    print(
        "StartJOG error:",
        error
    )

    if error != 0:

        print(
            "ERROR: J5 restore failed."
        )

        return False

    start_time = time.time()

    timeout = 8.0

    restored = False

    while (
        time.time() - start_time
        < timeout
    ):

        current = get_current_j5()

        if current is None:

            time.sleep(0.05)

            continue

        print(
            f"\rJ5: {current:.3f}°",
            end="",
            flush=True
        )

        if current <= (
            target_j5 + 1.0
        ):

            restored = True

            break

        time.sleep(0.05)

    print()

    try:

        robot.StopJOG(1)

    except Exception:

        pass

    time.sleep(0.3)

    final_j5 = get_current_j5()

    if final_j5 is not None:

        print(
            f"Final J5: {final_j5:.3f}°"
        )

    if restored:

        print(
            "J5 restored successfully."
        )

        return True

    print(
        "WARNING: J5 restore did not reach target."
    )

    return False


# ============================================================
# MOVE TO CARTESIAN POSITION
# ============================================================

def move_to_position(
    name,
    pose
):

    print()
    print("----------------------------------------")

    print(
        f"Moving to {name}"
    )

    print("----------------------------------------")

    print(
        "Cartesian pose:"
    )

    print(
        pose
    )

    # ========================================================
    # IK
    # ========================================================

    error, joints = (
        robot.GetInverseKin(
            0,
            pose,
            -1
        )
    )

    print()
    print(
        "IK error:",
        error
    )

    if error != 0:

        print(
            f"ERROR: IK failed for {name}"
        )

        return False

    print()
    print(
        "Joint position:"
    )

    for i, angle in enumerate(
        joints,
        start=1
    ):

        print(
            f"J{i}: {angle:.3f}°"
        )

    # ========================================================
    # MOVE
    # ========================================================

    print()
    print(
        "Sending MoveJ..."
    )

    error = robot.MoveJ(
        joints,
        tool=0,
        vel=50,
        user=0
    )

    print(
        "MoveJ error:",
        error
    )

    if error != 0:

        print(
            f"ERROR: MoveJ failed for {name}"
        )

        return False

    print()
    print(
        f"{name} reached."
    )

    time.sleep(0.5)

    return True


# ============================================================
# GET FRESH QR
# ============================================================

def wait_for_fresh_qr(
    timeout=None
):

    global latest_qr
    global latest_qr_time

    start_time = time.time()

    while camera_running:

        with camera_lock:

            current_qr = latest_qr

            qr_time = latest_qr_time

        if (
            current_qr
            and qr_time >= start_time
        ):

            return current_qr

        if timeout is not None:

            if (
                time.time() - start_time
                >= timeout
            ):

                return None

        time.sleep(0.05)

    return None


# ============================================================
# QR DETECTION + TILT SEQUENCE
# ============================================================

def qr_tilt_sequence(
    cycle_number
):

    global current_cycle_qr_saved
    global qr_processing

    current_cycle_qr_saved = False

    print_header(
        "FRESH QR CHECK"
    )

    # ========================================================
    # CLEAR OLD QR
    # ========================================================

    clear_qr_state()

    print()
    print(
        "Checking QR at normal position..."
    )

    print(
        f"Waiting {NORMAL_QR_WAIT} seconds..."
    )

    # ========================================================
    # NORMAL POSITION
    # ========================================================

    fresh_qr = wait_for_fresh_qr(
        NORMAL_QR_WAIT
    )

    # ========================================================
    # QR FOUND
    # ========================================================

    if fresh_qr:

        print()
        print_header(
            "QR DETECTED AT NORMAL POSITION"
        )

        print(
            "QR ID:",
            fresh_qr
        )

        # Stop processing another QR
        qr_processing = True

        saved = save_scan_to_excel(
            fresh_qr,
            cycle_number,
            "QR_CHECK_POSITION"
        )

        if not saved:

            qr_processing = False

            print(
                "QR was detected but was not found"
            )

            print(
                "in Parcel_Data."
            )

            return False

        current_cycle_qr_saved = True

        qr_processing = False

        print()
        print(
            "QR confirmed."
        )

        print(
            "Continuing to next movement."
        )

        return True

    # ========================================================
    # QR NOT FOUND
    # ========================================================

    print()
    print_header(
        "QR NOT DETECTED"
    )

    print(
        "No QR detected at normal position."
    )

    print(
        "Starting J5 tilt..."
    )

    # ========================================================
    # TILT
    # ========================================================

    if not tilt_j5_right():

        return False

    # ========================================================
    # CLEAR OLD QR
    # ========================================================

    clear_qr_state()

    print()
    print_header(
        "WAITING FOR QR AFTER TILT"
    )

    print(
        "Robot will wait until QR is detected."
    )

    print(
        "Waiting continuously..."
    )

    # ========================================================
    # WAIT FOR QR
    # ========================================================

    tilted_qr = wait_for_fresh_qr(
        None
    )

    if not tilted_qr:

        print(
            "Camera stopped before QR detection."
        )

        return False

    # ========================================================
    # QR FOUND
    # ========================================================

    print()
    print_header(
        "QR CONFIRMED AFTER TILT"
    )

    print(
        "QR ID:",
        tilted_qr
    )

    # ========================================================
    # LOCK QR PROCESSING
    # ========================================================

    qr_processing = True

    # ========================================================
    # SAVE TO EXCEL
    # ========================================================

    saved = save_scan_to_excel(
        tilted_qr,
        cycle_number,
        "J5_TILT"
    )

    if not saved:

        qr_processing = False

        print(
            "QR detected but not found"
        )

        print(
            "in Parcel_Data."
        )

        return False

    current_cycle_qr_saved = True

    print()
    print(
        "QR information saved to Excel."
    )

    # ========================================================
    # RESTORE J5
    # ========================================================

    print()
    print(
        "QR confirmed."
    )

    print(
        "Restoring J5..."
    )

    if not restore_j5():

        qr_processing = False

        return False

    # ========================================================
    # UNLOCK QR PROCESSING
    # ========================================================

    qr_processing = False

    clear_qr_state()

    print()
    print(
        "J5 restored."
    )

    print(
        "Continuing to next movement."
    )

    return True


# ============================================================
# COMPLETE ROBOT CYCLE
# ============================================================

def run_cycle(
    cycle_number
):

    print()
    print()

    print("########################################")

    print(
        f"              CYCLE {cycle_number}"
    )

    print("########################################")

    # ========================================================
    # HOME
    # ========================================================

    if not move_to_position(
        "HOME POSITION",
        HOME_POSITION
    ):

        return False

    # ========================================================
    # APPROACH
    # ========================================================

    if not move_to_position(
        "APPROACH POSITION",
        APPROACH_POSITION
    ):

        return False

    # ========================================================
    # PICK
    # ========================================================

    if not move_to_position(
        "PICK POSITION",
        PICK_POSITION
    ):

        return False

    print()
    print(
        "At PICK POSITION."
    )

    print(
        "Gripper operation is currently disabled."
    )

    time.sleep(0.5)

    # ========================================================
    # QR POSITION
    # ========================================================

    if not move_to_position(
        "QR CHECK POSITION",
        QR_CHECK_POSITION
    ):

        return False

    # ========================================================
    # QR CHECK
    # ========================================================

    if not qr_tilt_sequence(
        cycle_number
    ):

        return False

    # ========================================================
    # SECOND POSITION
    # ========================================================

    if not move_to_position(
        "SECOND POSITION",
        POSITION_2
    ):

        return False

    # ========================================================
    # THIRD POSITION
    # ========================================================

    if not move_to_position(
        "THIRD POSITION",
        POSITION_3
    ):

        return False

    # ========================================================
    # DROP APPROACH
    # ========================================================

    if not move_to_position(
        "DROP APPROACH",
        DROP_APPROACH
    ):

        return False

    # ========================================================
    # DROP
    # ========================================================

    if not move_to_position(
        "DROP POSITION",
        DROP_POSITION
    ):

        return False

    print()
    print(
        "DROP POSITION reached."
    )

    time.sleep(0.5)

    # ========================================================
    # RETURN HOME
    # ========================================================

    if not move_to_position(
        "HOME POSITION",
        HOME_POSITION
    ):

        return False

    print()
    print("========================================")

    print(
        f"       CYCLE {cycle_number} COMPLETE"
    )

    print("========================================")

    return True


# ============================================================
# MAIN
# ============================================================

try:

    print()
    print("========================================")
    print("       QR FAIR SORTER SEQUENCE")
    print("========================================")

    print()

    print(
        "Robot IP:",
        ROBOT_IP
    )

    print(
        "Camera:",
        CAMERA_DEVICE
    )

    print(
        "Excel:",
        DATABASE_FILE
    )

    print(
        "J5 Tilt:",
        f"+{TILT_DEG}°"
    )

    print()

    print(
        "Behavior:"
    )

    print(
        "1. Check QR at normal position"
    )

    print(
        "2. If QR is detected -> save to Excel"
    )

    print(
        "3. If QR is not detected -> J5 tilts"
    )

    print(
        "4. After tilt -> wait for QR"
    )

    print(
        "5. Extract only PKG ID"
    )

    print(
        "6. Find parcel in Parcel_Data"
    )

    print(
        "7. Save complete parcel information"
    )

    print(
        "8. Update scan count"
    )

    print(
        "9. Restore J5"
    )

    print(
        "10. Continue robot trajectory"
    )

    print(
        "11. Return HOME"
    )

    # ========================================================
    # CONNECT ROBOT
    # ========================================================

    print()
    print(
        "Connecting to FAIRINO robot..."
    )

    robot = Robot.RPC(
        ROBOT_IP
    )

    print(
        "Robot connected."
    )

    # ========================================================
    # EXCEL
    # ========================================================

    initialize_excel()

    # ========================================================
    # CAMERA
    # ========================================================

    print()
    print(
        f"Opening QR camera: {CAMERA_DEVICE}"
    )

    camera = cv2.VideoCapture(
        CAMERA_DEVICE,
        cv2.CAP_V4L2
    )

    if not camera.isOpened():

        print()
        print(
            f"ERROR: Cannot open {CAMERA_DEVICE}"
        )

        sys.exit(1)

    # ========================================================
    # CAMERA FORMAT
    # ========================================================
    #
    # Your camera supports MJPG.
    # MJPG is preferable to raw YUYV for this setup.
    #
    # ========================================================

    camera.set(
        cv2.CAP_PROP_FOURCC,
        cv2.VideoWriter_fourcc(
            *"MJPG"
        )
    )

    camera.set(
        cv2.CAP_PROP_FRAME_WIDTH,
        CAMERA_WIDTH
    )

    camera.set(
        cv2.CAP_PROP_FRAME_HEIGHT,
        CAMERA_HEIGHT
    )

    camera.set(
        cv2.CAP_PROP_FPS,
        CAMERA_FPS
    )

    # ========================================================
    # QR DETECTOR
    # ========================================================

    qr_detector = cv2.QRCodeDetector()

    print()
    print(
        "QR camera opened successfully."
    )

    print(
        f"Resolution: {CAMERA_WIDTH}x{CAMERA_HEIGHT}"
    )

    print(
        f"Target FPS: {CAMERA_FPS}"
    )

    # ========================================================
    # START CAMERA
    # ========================================================

    camera_running = True

    camera_thread = threading.Thread(
        target=camera_loop,
        daemon=True
    )

    camera_thread.start()

    print()
    print("========================================")
    print(
        "CAMERA IS CONTINUOUSLY RUNNING"
    )
    print("========================================")

    print()
    print(
        "Camera window:"
    )

    print(
        "QR CAMERA - video6"
    )

    print()

    print(
        "Press ENTER to start robot sequence."
    )

    input()

    # ========================================================
    # CONTINUOUS CYCLES
    # ========================================================

    cycle_number = 1

    while True:

        success = run_cycle(
            cycle_number
        )

        if not success:

            print()
            print("========================================")
            print(
                "       SEQUENCE STOPPED"
            )
            print("========================================")

            break

        cycle_number += 1

        print()
        print(
            "Preparing next cycle..."
        )

        clear_qr_state()

        time.sleep(1)


# ============================================================
# CTRL+C
# ============================================================

except KeyboardInterrupt:

    print()
    print()

    print("########################################")
    print("           CTRL+C DETECTED")
    print("########################################")

    try:

        robot.StopJOG(1)

    except Exception:

        pass

    try:

        robot.ImmStopJOG()

    except Exception:

        pass

    print()
    print(
        "Robot movement stopped."
    )


# ============================================================
# PROGRAM ERROR
# ============================================================

except Exception as e:

    print()
    print("========================================")
    print("            PROGRAM ERROR")
    print("========================================")

    print(
        repr(e)
    )

    try:

        robot.StopJOG(1)

    except Exception:

        pass

    try:

        robot.ImmStopJOG()

    except Exception:

        pass


# ============================================================
# CLEANUP
# ============================================================

finally:

    camera_running = False

    if camera_thread is not None:

        camera_thread.join(
            timeout=2
        )

    if camera is not None:

        camera.release()

    try:

        cv2.destroyAllWindows()

    except Exception:

        pass

    print()
    print(
        "Camera closed."
    )

    print()

    print(
        "Excel file:"
    )

    print(
        DATABASE_FILE
    )

    print()

    print(
        "Program finished."
    )