import cv2
import csv
from pathlib import Path


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent

CSV_FILE = PROJECT_DIR / "dataset" / "parcel_dataset.csv"


# ============================================================
# LOAD PARCEL DATABASE
# ============================================================

parcel_database = {}

with open(CSV_FILE, "r", newline="", encoding="utf-8") as file:

    reader = csv.DictReader(file)

    for row in reader:
        parcel_database[row["qr_id"]] = row


print(f"Loaded {len(parcel_database)} parcel records.")


# ============================================================
# OPEN CAMERA
# ============================================================

camera = cv2.VideoCapture("/dev/video4")


# ============================================================
# CREATE QR DETECTOR
# ============================================================

detector = cv2.QRCodeDetector()


# Store the last detected QR
last_data = None


# ============================================================
# CHECK CAMERA
# ============================================================

if not camera.isOpened():

    print("ERROR: Could not open /dev/video4")
    exit()


print("Camera opened successfully!")
print("Show the QR code to the camera.")
print("Press Q to quit.")


# ============================================================
# MAIN CAMERA LOOP
# ============================================================

while True:

    # --------------------------------------------------------
    # Read one frame
    # --------------------------------------------------------

    success, frame = camera.read()

    if not success:

        print("ERROR: Could not read frame.")
        break


    # --------------------------------------------------------
    # Detect and decode QR code
    # --------------------------------------------------------

    data, points, _ = detector.detectAndDecode(frame)


    # --------------------------------------------------------
    # QR DETECTED
    # --------------------------------------------------------

    if points is not None and data:

        # Convert QR corner points to integers
        points = points[0].astype(int)


        # ----------------------------------------------------
        # Draw box around QR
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
        # Find parcel information
        # ----------------------------------------------------

        parcel = parcel_database.get(data)


        if parcel:

            # Display QR ID
            cv2.putText(
                frame,
                f"QR: {data}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )


            # Display product name
            cv2.putText(
                frame,
                f"Product: {parcel['product_name']}",
                (20, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 0),
                2
            )


            # Print only when a NEW QR is detected
            if data != last_data:

                print("\n================================")
                print("QR CODE DETECTED")
                print("================================")

                print(f"QR ID: {data}")

                print("\nPARCEL INFORMATION")
                print("------------------")

                for key, value in parcel.items():

                    print(f"{key}: {value}")

                print("================================")

                last_data = data


        else:

            # QR exists but is not present in database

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

                print("\nQR detected but not found in database.")
                print("QR ID:", data)

                last_data = data


    # --------------------------------------------------------
    # NO QR DETECTED
    # --------------------------------------------------------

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


    # --------------------------------------------------------
    # SHOW CAMERA
    # --------------------------------------------------------

    cv2.imshow("QR Fair Sorter", frame)


    # --------------------------------------------------------
    # PRESS Q TO QUIT
    # --------------------------------------------------------

    if cv2.waitKey(1) & 0xFF == ord("q"):

        break


# ============================================================
# CLEANUP
# ============================================================

camera.release()

cv2.destroyAllWindows()

print("Camera closed.")