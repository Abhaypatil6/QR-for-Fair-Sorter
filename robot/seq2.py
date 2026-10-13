import sys
import time
import threading
import json
from pathlib import Path

import cv2
from openpyxl import Workbook, load_workbook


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
# CHANGE ONLY THIS LINE IF CAMERA INDEX CHANGES
# Example:
# /dev/video6
# /dev/video4
# /dev/video2
# ============================================================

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
# CREATE SIMPLE EXCEL
# ============================================================

def initialize_excel():

    print_header("EXCEL INITIALIZATION")

    print("Excel file:")
    print(DATABASE_FILE)

    DATABASE_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Create Excel if it does not exist
    # --------------------------------------------------------

    if not DATABASE_FILE.exists():

        print()
        print("Excel file does not exist.")
        print("Creating new Excel file...")

        workbook = Workbook()

        sheet = workbook.active
        sheet.title = "QR_Data"

        sheet.append([
            "qr_id",
            "order_id",
            "product_name",
            "category",
            "customer_name",
            "scan_count"
        ])

        workbook.save(DATABASE_FILE)
        workbook.close()

        print("New Excel created.")

        return


    # --------------------------------------------------------
    # Check existing Excel
    # --------------------------------------------------------

    workbook = load_workbook(
        DATABASE_FILE
    )

    if "QR_Data" not in workbook.sheetnames:

        # Delete other sheets
        for sheet in workbook.worksheets:
            workbook.remove(sheet)

        sheet = workbook.create_sheet(
            "QR_Data"
        )

        sheet.append([
            "qr_id",
            "order_id",
            "product_name",
            "category",
            "customer_name",
            "scan_count"
        ])

    else:

        sheet = workbook["QR_Data"]

        headers = [
            cell.value
            for cell in sheet[1]
        ]

        expected_headers = [
            "qr_id",
            "order_id",
            "product_name",
            "category",
            "customer_name",
            "scan_count"
        ]

        if headers != expected_headers:

            print()
            print("Updating Excel columns...")

            old_rows = list(
                sheet.iter_rows(
                    min_row=2,
                    values_only=True
                )
            )

            sheet.delete_rows(
                1,
                sheet.max_row
            )

            sheet.append(
                expected_headers
            )

            # Try to preserve first five useful fields
            for row in old_rows:

                if not row:
                    continue

                new_row = [
                    row[0] if len(row) > 0 else None,
                    row[1] if len(row) > 1 else None,
                    row[2] if len(row) > 2 else None,
                    row[3] if len(row) > 3 else None,
                    row[4] if len(row) > 4 else None,
                    row[5] if len(row) > 5 else 1,
                ]

                sheet.append(new_row)

    workbook.save(
        DATABASE_FILE
    )

    workbook.close()

    print()
    print("Excel ready.")
    print()
    print("Sheet: QR_Data")
    print()
    print("Columns:")
    print("1. qr_id")
    print("2. order_id")
    print("3. product_name")
    print("4. category")
    print("5. customer_name")
    print("6. scan_count")


# ============================================================
# PARSE QR INFORMATION
# ============================================================

def parse_qr_data(raw_data):

    if raw_data is None:
        return None

    raw_data = str(
        raw_data
    ).strip()

    if not raw_data:
        return None

    # --------------------------------------------------------
    # JSON QR FORMAT
    #
    # Example:
    #
    # {
    #   "qr_id": "PKG-000005",
    #   "order_id": "ORD-000005",
    #   "product_name": "Wireless Mouse",
    #   "category": "Electronics",
    #   "customer_name": "Rahul"
    # }
    # --------------------------------------------------------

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

            order_id = data.get(
                "order_id"
            )

            product_name = data.get(
                "product_name"
            )

            category = data.get(
                "category"
            )

            customer_name = data.get(
                "customer_name"
            )

            if qr_id:

                return {
                    "qr_id": str(
                        qr_id
                    ).strip(),

                    "order_id": str(
                        order_id or ""
                    ).strip(),

                    "product_name": str(
                        product_name or ""
                    ).strip(),

                    "category": str(
                        category or ""
                    ).strip(),

                    "customer_name": str(
                        customer_name or ""
                    ).strip()
                }

    except Exception:
        pass


    # --------------------------------------------------------
    # SUPPORT SIMPLE PIPE FORMAT
    #
    # PKG-000001|ORD-000001|Mouse|Electronics|Rahul
    # --------------------------------------------------------

    if "|" in raw_data:

        parts = [
            p.strip()
            for p in raw_data.split("|")
        ]

        if len(parts) >= 5:

            return {
                "qr_id": parts[0],
                "order_id": parts[1],
                "product_name": parts[2],
                "category": parts[3],
                "customer_name": parts[4]
            }


    # --------------------------------------------------------
    # SUPPORT COMMA FORMAT
    #
    # PKG-000001,ORD-000001,Mouse,Electronics,Rahul
    # --------------------------------------------------------

    if "," in raw_data:

        parts = [
            p.strip()
            for p in raw_data.split(",")
        ]

        if len(parts) >= 5:

            return {
                "qr_id": parts[0],
                "order_id": parts[1],
                "product_name": parts[2],
                "category": parts[3],
                "customer_name": parts[4]
            }


    # --------------------------------------------------------
    # SUPPORT NEWLINE FORMAT
    #
    # PKG-000001
    # ORD-000001
    # Mouse
    # Electronics
    # Rahul
    # --------------------------------------------------------

    if "\n" in raw_data:

        parts = [
            p.strip()
            for p in raw_data.splitlines()
            if p.strip()
        ]

        if len(parts) >= 5:

            return {
                "qr_id": parts[0],
                "order_id": parts[1],
                "product_name": parts[2],
                "category": parts[3],
                "customer_name": parts[4]
            }


    # --------------------------------------------------------
    # If QR contains ONLY QR ID
    # --------------------------------------------------------

    if raw_data.startswith("PKG-"):

        return {
            "qr_id": raw_data,
            "order_id": "",
            "product_name": "",
            "category": "",
            "customer_name": ""
        }


    return None


# ============================================================
# SAVE QR TO EXCEL
# ============================================================

def save_qr_to_excel(
    qr_information
):

    if not qr_information:
        return False

    qr_id = str(
        qr_information.get(
            "qr_id",
            ""
        )
    ).strip()

    if not qr_id:
        return False

    with excel_lock:

        workbook = load_workbook(
            DATABASE_FILE
        )

        sheet = workbook[
            "QR_Data"
        ]

        # ----------------------------------------------------
        # Search existing QR
        # ----------------------------------------------------

        existing_row = None

        for row_number in range(
            2,
            sheet.max_row + 1
        ):

            existing_id = (
                sheet.cell(
                    row=row_number,
                    column=1
                ).value
            )

            if existing_id is not None:

                if (
                    str(existing_id).strip()
                    == qr_id
                ):

                    existing_row = row_number
                    break


        # ----------------------------------------------------
        # NEW QR
        # ----------------------------------------------------

        if existing_row is None:

            sheet.append([
                qr_information.get(
                    "qr_id",
                    ""
                ),

                qr_information.get(
                    "order_id",
                    ""
                ),

                qr_information.get(
                    "product_name",
                    ""
                ),

                qr_information.get(
                    "category",
                    ""
                ),

                qr_information.get(
                    "customer_name",
                    ""
                ),

                1
            ])

            new_count = 1

            print()
            print("NEW QR ADDED TO EXCEL.")


        # ----------------------------------------------------
        # EXISTING QR
        # ----------------------------------------------------

        else:

            count_cell = sheet.cell(
                row=existing_row,
                column=6
            )

            try:

                old_count = int(
                    count_cell.value or 0
                )

            except Exception:

                old_count = 0

            new_count = old_count + 1

            count_cell.value = new_count

            # Update information too
            sheet.cell(
                row=existing_row,
                column=2
            ).value = qr_information.get(
                "order_id",
                ""
            )

            sheet.cell(
                row=existing_row,
                column=3
            ).value = qr_information.get(
                "product_name",
                ""
            )

            sheet.cell(
                row=existing_row,
                column=4
            ).value = qr_information.get(
                "category",
                ""
            )

            sheet.cell(
                row=existing_row,
                column=5
            ).value = qr_information.get(
                "customer_name",
                ""
            )

            print()
            print("EXISTING QR FOUND.")
            print(
                "Scan count increased."
            )


        # ----------------------------------------------------
        # Save
        # ----------------------------------------------------

        workbook.save(
            DATABASE_FILE
        )

        workbook.close()


    # --------------------------------------------------------
    # Display
    # --------------------------------------------------------

    print()
    print("========================================")
    print("           QR INFORMATION")
    print("========================================")

    print(
        "QR ID        :",
        qr_information.get(
            "qr_id",
            ""
        )
    )

    print(
        "Order ID     :",
        qr_information.get(
            "order_id",
            ""
        )
    )

    print(
        "Product      :",
        qr_information.get(
            "product_name",
            ""
        )
    )

    print(
        "Category     :",
        qr_information.get(
            "category",
            ""
        )
    )

    print(
        "Customer     :",
        qr_information.get(
            "customer_name",
            ""
        )
    )

    print(
        "Scan Count   :",
        new_count
    )

    print("========================================")

    print()
    print("Excel updated:")
    print(DATABASE_FILE)

    return True


# ============================================================
# CAMERA QR DETECTION
# ============================================================

def camera_loop():

    global camera_running
    global latest_qr
    global latest_qr_time

    print()
    print("Camera thread started.")
    print(
        "Camera:",
        CAMERA_DEVICE
    )

    while camera_running:

        if camera is None:

            time.sleep(0.05)
            continue


        ret, frame = camera.read()

        if not ret:

            time.sleep(0.02)
            continue


        detected_qr = None
        points = None


        # ----------------------------------------------------
        # TRY NORMAL QR DETECTION
        # ----------------------------------------------------

        try:

            data, points, _ = (
                qr_detector.detectAndDecode(
                    frame
                )
            )

            if data:

                detected_qr = data.strip()

        except Exception:

            detected_qr = None


        # ----------------------------------------------------
        # UPDATE QR STATE
        # ----------------------------------------------------

        if detected_qr:

            with camera_lock:

                latest_qr = detected_qr

                latest_qr_time = time.time()


        else:

            with camera_lock:

                latest_qr = None
                latest_qr_time = 0


        # ----------------------------------------------------
        # DRAW QR BOX
        # ----------------------------------------------------

        if points is not None:

            try:

                points = points.astype(int)

                points = points.reshape(
                    -1,
                    2
                )

                for i in range(
                    len(points)
                ):

                    p1 = tuple(
                        points[i]
                    )

                    p2 = tuple(
                        points[
                            (i + 1)
                            % len(points)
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


        # ----------------------------------------------------
        # DISPLAY STATUS
        # ----------------------------------------------------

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

            display_text = (
                detected_qr[:80]
            )

            cv2.putText(
                frame,
                display_text,
                (30, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.60,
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
            0.60,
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


        # ----------------------------------------------------
        # SHOW CAMERA
        # ----------------------------------------------------

        cv2.imshow(
            "QR CAMERA",
            frame
        )

        key = (
            cv2.waitKey(1)
            & 0xFF
        )

        if key == 27:

            print()
            print("ESC pressed.")

            camera_running = False

            break


        time.sleep(0.005)


    print()
    print("Camera thread stopped.")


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
        current_j5
        + TILT_DEG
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


    if target_j5 > MAX_J5_ANGLE:

        print()
        print(
            "J5 TILT SAFETY LIMIT"
        )

        print(
            "Tilt cancelled."
        )

        return False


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


    start_time = time.time()

    timeout = 8.0

    reached = False


    while (
        time.time()
        - start_time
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
        current_j5
        - TILT_DEG
    )


    print(
        f"Current J5 : {current_j5:.3f}°"
    )

    print(
        f"Target J5  : {target_j5:.3f}°"
    )


    if target_j5 < MIN_J5_ANGLE:

        print(
            "J5 restore safety limit."
        )

        return False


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
        time.time()
        - start_time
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


    error, joints = (
        robot.GetInverseKin(
            0,
            pose,
            -1
        )
    )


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


    print(
        f"{name} reached."
    )


    time.sleep(0.5)

    return True


# ============================================================
# WAIT FOR FRESH QR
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
                time.time()
                - start_time
                >= timeout
            ):

                return None


        time.sleep(0.05)


    return None


# ============================================================
# QR TILT SEQUENCE
# ============================================================

def qr_tilt_sequence(
    cycle_number
):

    print_header(
        "QR CHECK"
    )


    # --------------------------------------------------------
    # NORMAL POSITION
    # --------------------------------------------------------

    clear_qr_state()


    print()
    print(
        "Checking QR at normal position..."
    )


    fresh_qr = wait_for_fresh_qr(
        NORMAL_QR_WAIT
    )


    # --------------------------------------------------------
    # QR FOUND
    # --------------------------------------------------------

    if fresh_qr:

        print_header(
            "QR DETECTED AT NORMAL POSITION"
        )

        print(
            "Raw QR:",
            fresh_qr
        )


        qr_information = (
            parse_qr_data(
                fresh_qr
            )
        )


        if qr_information is None:

            print()
            print(
                "ERROR: QR format not recognized."
            )

            print(
                "The QR must contain:"
            )

            print(
                "qr_id | order_id | product_name | category | customer_name"
            )

            return False


        if not save_qr_to_excel(
            qr_information
        ):

            return False


        print()
        print(
            "QR saved to Excel."
        )

        print(
            "Continuing..."
        )

        return True


    # --------------------------------------------------------
    # QR NOT FOUND
    # --------------------------------------------------------

    print()
    print(
        "QR not detected at normal position."
    )

    print(
        "Starting J5 tilt..."
    )


    if not tilt_j5_right():

        return False


    # --------------------------------------------------------
    # AFTER TILT
    # --------------------------------------------------------

    clear_qr_state()


    print()
    print("========================================")
    print("WAITING FOR QR AFTER TILT")
    print("========================================")

    print(
        "Robot waits until QR is detected."
    )


    tilted_qr = wait_for_fresh_qr(
        None
    )


    if not tilted_qr:

        print(
            "Camera stopped."
        )

        return False


    print()
    print("========================================")
    print("QR CONFIRMED AFTER TILT")
    print("========================================")

    print(
        "Raw QR:"
    )

    print(
        tilted_qr
    )


    # --------------------------------------------------------
    # PARSE QR
    # --------------------------------------------------------

    qr_information = (
        parse_qr_data(
            tilted_qr
        )
    )


    if qr_information is None:

        print()
        print(
            "ERROR: QR format not recognized."
        )

        print(
            "Expected format:"
        )

        print(
            "qr_id | order_id | product_name | category | customer_name"
        )

        return False


    # --------------------------------------------------------
    # SAVE EXCEL
    # --------------------------------------------------------

    if not save_qr_to_excel(
        qr_information
    ):

        return False


    print()
    print(
        "QR information saved to Excel."
    )


    # --------------------------------------------------------
    # RESTORE
    # --------------------------------------------------------

    print()
    print(
        "Restoring J5..."
    )


    if not restore_j5():

        return False


    clear_qr_state()


    print()
    print(
        "J5 restored."
    )

    print(
        "Continuing robot movement."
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


    # --------------------------------------------------------
    # HOME
    # --------------------------------------------------------

    if not move_to_position(
        "HOME POSITION",
        HOME_POSITION
    ):

        return False


    # --------------------------------------------------------
    # APPROACH
    # --------------------------------------------------------

    if not move_to_position(
        "APPROACH POSITION",
        APPROACH_POSITION
    ):

        return False


    # --------------------------------------------------------
    # PICK
    # --------------------------------------------------------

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


    # --------------------------------------------------------
    # QR POSITION
    # --------------------------------------------------------

    if not move_to_position(
        "QR CHECK POSITION",
        QR_CHECK_POSITION
    ):

        return False


    # --------------------------------------------------------
    # QR
    # --------------------------------------------------------

    if not qr_tilt_sequence(
        cycle_number
    ):

        return False


    # --------------------------------------------------------
    # POSITION 2
    # --------------------------------------------------------

    if not move_to_position(
        "SECOND POSITION",
        POSITION_2
    ):

        return False


    # --------------------------------------------------------
    # POSITION 3
    # --------------------------------------------------------

    if not move_to_position(
        "THIRD POSITION",
        POSITION_3
    ):

        return False


    # --------------------------------------------------------
    # DROP APPROACH
    # --------------------------------------------------------

    if not move_to_position(
        "DROP APPROACH",
        DROP_APPROACH
    ):

        return False


    # --------------------------------------------------------
    # DROP
    # --------------------------------------------------------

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


    # --------------------------------------------------------
    # RETURN HOME
    # --------------------------------------------------------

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
        "Excel format:"
    )

    print(
        "qr_id | order_id | product_name | category | customer_name | scan_count"
    )


    # --------------------------------------------------------
    # CONNECT ROBOT
    # --------------------------------------------------------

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


    # --------------------------------------------------------
    # EXCEL
    # --------------------------------------------------------

    initialize_excel()


    # --------------------------------------------------------
    # CAMERA
    # --------------------------------------------------------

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


    # --------------------------------------------------------
    # CAMERA SETTINGS
    # --------------------------------------------------------

    camera.set(
        cv2.CAP_PROP_FRAME_WIDTH,
        1920
    )

    camera.set(
        cv2.CAP_PROP_FRAME_HEIGHT,
        1080
    )

    camera.set(
        cv2.CAP_PROP_FPS,
        30
    )


    # --------------------------------------------------------
    # MJPG FORMAT
    # --------------------------------------------------------

    camera.set(
        cv2.CAP_PROP_FOURCC,
        cv2.VideoWriter_fourcc(
            *"MJPG"
        )
    )


    # --------------------------------------------------------
    # QR DETECTOR
    # --------------------------------------------------------

    qr_detector = (
        cv2.QRCodeDetector()
    )


    print()
    print(
        "QR camera opened successfully."
    )


    # --------------------------------------------------------
    # START CAMERA THREAD
    # --------------------------------------------------------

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
        "QR CAMERA"
    )


    print()
    print(
        "Press ENTER to start robot sequence."
    )


    input()


    # --------------------------------------------------------
    # CONTINUOUS CYCLES
    # --------------------------------------------------------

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


    cv2.destroyAllWindows()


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