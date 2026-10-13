import cv2
import csv
from pathlib import Path


# --------------------------------------------------
# Project paths
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent

QR_IMAGE = PROJECT_DIR / "dataset" / "qr_codes" / "PKG-000001.png"
CSV_FILE = PROJECT_DIR / "dataset" / "parcel_dataset.csv"


# --------------------------------------------------
# Step 1: Decode QR code
# --------------------------------------------------

detector = cv2.QRCodeDetector()

image = cv2.imread(str(QR_IMAGE))

if image is None:
    print("ERROR: QR image could not be loaded.")
    print(f"Path: {QR_IMAGE}")
    exit()

qr_data, points, _ = detector.detectAndDecode(image)


if not qr_data:
    print("ERROR: QR code could not be detected.")
    exit()


print("\nQR CODE DETECTED")
print("----------------")
print(f"QR ID: {qr_data}")


# --------------------------------------------------
# Step 2: Find QR ID in parcel database
# --------------------------------------------------

with open(CSV_FILE, "r", newline="", encoding="utf-8") as file:

    reader = csv.DictReader(file)

    parcel = None

    for row in reader:
        if row["qr_id"] == qr_data:
            parcel = row
            break


# --------------------------------------------------
# Step 3: Display parcel information
# --------------------------------------------------

if parcel is None:

    print("\nQR ID was detected, but no parcel information")
    print("was found in the database.")

else:

    print("\nPARCEL INFORMATION")
    print("------------------")

    for key, value in parcel.items():
        print(f"{key}: {value}")