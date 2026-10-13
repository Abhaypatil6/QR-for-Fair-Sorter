import cv2
from pathlib import Path
from datetime import datetime
from openpyxl import load_workbook


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent

EXCEL_FILE = PROJECT_DIR / "dataset" / "parcel_database.xlsx"


# ============================================================
# LOAD EXCEL DATABASE
# ============================================================

if not EXCEL_FILE.exists():
    print("ERROR: Excel database not found.")
    print(f"Expected location: {EXCEL_FILE}")
    exit()


workbook = load_workbook(EXCEL_FILE)

parcel_sheet = workbook["Parcel_Data"]
history_sheet = workbook["Scan_History"]


# ============================================================
# CREATE QR_SUMMARY SHEET IF IT DOES NOT EXIST
# ============================================================

if "QR_Summary" in workbook.sheetnames:

    summary_sheet = workbook["QR_Summary"]

else:

    summary_sheet = workbook.create_sheet("QR_Summary")

    summary_sheet.append([
        "qr_id",
        "product_name",
        "delivery_place",
        "total_scans",
        "first_scan",
        "last_scan"
    ])

    workbook.save(EXCEL_FILE)


# ============================================================
# READ PARCEL DATA
# ============================================================

headers = [
    cell.value
    for cell in parcel_sheet[1]
]


parcel_database = {}


for row in parcel_sheet.iter_rows(min_row=2, values_only=True):

    parcel = dict(zip(headers, row))

    qr_id = parcel.get("qr_id")

    if qr_id:
        parcel_database[str(qr_id)] = parcel


print(f"Loaded {len(parcel_database)} parcel records from Excel.")


# ============================================================
# FUNCTION: UPDATE QR SUMMARY
# ============================================================

def update_qr_summary(qr_id, parcel, scan_time):

    product_name = parcel.get("product_name", "")
    delivery_place = parcel.get("delivery_place", "")


    # --------------------------------------------------------
    # Search for existing QR
    # --------------------------------------------------------

    existing_row = None

    for row in range(2, summary_sheet.max_row + 1):

        existing_qr = summary_sheet.cell(
            row=row,
            column=1
        ).value

        if str(existing_qr) == str(qr_id):

            existing_row = row
            break


    # --------------------------------------------------------
    # QR already exists
    # --------------------------------------------------------

    if existing_row:

        current_count = summary_sheet.cell(
            row=existing_row,
            column=4
        ).value


        if current_count is None:
            current_count = 0


        new_count = int(current_count) + 1


        summary_sheet.cell(
            row=existing_row,
            column=4
        ).value = new_count


        # Update last scan time
        summary_sheet.cell(
            row=existing_row,
            column=6
        ).value = scan_time


    # --------------------------------------------------------
    # First time this QR is scanned
    # --------------------------------------------------------

    else:

        summary_sheet.append([
            qr_id,
            product_name,
            delivery_place,
            1,
            scan_time,
            scan_time
        ])


# ============================================================
# OPEN CAMERA
# ============================================================

camera = cv2.VideoCapture("/dev/video4")


# ============================================================
# CREATE QR DETECTOR
# ============================================================

detector = cv2.QRCodeDetector()


# Store last detected QR
last_data = None
import time

last_data = None
last_qr_seen_time = 0
QR_RESET_DELAY = 1.0


# ============================================================
# CHECK CAMERA
# ============================================================

if not camera.isOpened():

    print("ERROR: Could not open /dev/video4")
    exit()


print("Camera opened successfully!")
print("Show a QR code to the camera.")
print("Press Q to quit.")


# ============================================================
# MAIN CAMERA LOOP
# ============================================================

while True:

    # --------------------------------------------------------
    # Read camera frame
    # --------------------------------------------------------

    success, frame = camera.read()

    if not success:

        print("ERROR: Could not read frame.")
        break


    # --------------------------------------------------------
    # Detect QR
    # --------------------------------------------------------

    data, points, _ = detector.detectAndDecode(frame)


    # --------------------------------------------------------
    # QR DETECTED
    # --------------------------------------------------------

    if points is not None and data:

        points = points[0].astype(int)


        # ----------------------------------------------------
        # Draw QR boundary
        # ----------------------------------------------------

        for i in range(4):

            cv2.line(
                frame,
                tuple(points[i]),
                tuple(points[(i + 1) % 4]),
                (0, 255, 0),
                2
            )


        # ----------------------------------------------------
        # Find parcel
        # ----------------------------------------------------

        parcel = parcel_database.get(data)


        # ====================================================
        # PARCEL FOUND
        # ====================================================

        if parcel:

            product_name = parcel.get("product_name", "")
            delivery_place = parcel.get("delivery_place", "")


            # ------------------------------------------------
            # Display information
            # ------------------------------------------------

            cv2.putText(
                frame,
                f"QR: {data}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )


            cv2.putText(
                frame,
                f"Product: {product_name}",
                (20, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 0),
                2
            )


            # ------------------------------------------------
            # Process only NEW detection
            # ------------------------------------------------

            if data != last_data:

                scan_time = datetime.now().strftime(
                    "%Y-%m-%d %H:%M:%S"
                )


                print("\n========================================")
                print("QR CODE DETECTED")
                print("========================================")

                print(f"QR ID: {data}")

                print("\nPARCEL INFORMATION")
                print("----------------------------------------")

                for key, value in parcel.items():

                    print(f"{key}: {value}")


                # ==================================================
                # ADD TO SCAN HISTORY
                # ==================================================

                history_sheet.append([
                    scan_time,
                    data,
                    product_name,
                    delivery_place,
                    "/dev/video6",
                    "Success"
                ])


                # ==================================================
                # UPDATE QR SUMMARY
                # ==================================================

                update_qr_summary(
                    data,
                    parcel,
                    scan_time
                )


                # ==================================================
                # SAVE EXCEL
                # ==================================================

                workbook.save(EXCEL_FILE)


                print("\nEXCEL UPDATED")
                print(f"Scan time: {scan_time}")
                print("Scan History: Updated")
                print("QR Summary: Updated")

                print("========================================")


                last_data = data


        # ====================================================
        # QR NOT FOUND IN DATABASE
        # ====================================================

        else:

            cv2.putText(
                frame,
                f"QR: {data}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2
            )


            cv2.putText(
                frame,
                "QR NOT FOUND IN DATABASE",
                (20, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 0, 255),
                2
            )


            if data != last_data:

                scan_time = datetime.now().strftime(
                    "%Y-%m-%d %H:%M:%S"
                )


                print("\nQR CODE DETECTED")
                print(f"QR ID: {data}")
                print("ERROR: QR ID not found in Excel database.")


                # Add failed scan to history

                history_sheet.append([
                    scan_time,
                    data,
                    "",
                    "",
                    "/dev/video6",
                    "QR Not Found"
                ])


                workbook.save(EXCEL_FILE)


                last_data = data


    # ========================================================
    # NO QR DETECTED
    # ========================================================

    else:

        cv2.putText(
            frame,
            "No QR detected",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )


    # ========================================================
    # SHOW CAMERA
    # ========================================================

    cv2.imshow(
        "QR Fair Sorter",
        frame
    )


    # ========================================================
    # QUIT
    # ========================================================

    if cv2.waitKey(1) & 0xFF == ord("q"):

        break


# ============================================================
# CLEANUP
# ============================================================

camera.release()

cv2.destroyAllWindows()

print("Camera closed.")