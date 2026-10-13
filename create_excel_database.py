import csv
from pathlib import Path
from openpyxl import Workbook


# --------------------------------------------------
# Project paths
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent

CSV_FILE = PROJECT_DIR / "dataset" / "parcel_dataset.csv"
EXCEL_FILE = PROJECT_DIR / "dataset" / "parcel_database.xlsx"


# --------------------------------------------------
# Create workbook
# --------------------------------------------------

workbook = Workbook()

parcel_sheet = workbook.active
parcel_sheet.title = "Parcel_Data"

history_sheet = workbook.create_sheet("Scan_History")


# --------------------------------------------------
# Read CSV
# --------------------------------------------------

with open(CSV_FILE, "r", newline="", encoding="utf-8") as file:

    reader = csv.reader(file)

    for row in reader:
        parcel_sheet.append(row)


# --------------------------------------------------
# Create Scan History headers
# --------------------------------------------------

history_headers = [
    "scan_time",
    "qr_id",
    "product_name",
    "delivery_place",
    "camera",
    "result"
]

history_sheet.append(history_headers)


# --------------------------------------------------
# Save Excel file
# --------------------------------------------------

workbook.save(EXCEL_FILE)

print("Excel database created successfully!")
print(f"Location: {EXCEL_FILE}")