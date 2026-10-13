
import json
from pathlib import Path

import qrcode
from openpyxl import load_workbook


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Your existing 1000-parcel database
DATABASE_FILE = PROJECT_ROOT / "dataset" / "parcel_database.xlsx"

# New QR images will be saved here
QR_OUTPUT_DIR = PROJECT_ROOT / "dataset" / "qr_codes"


# ============================================================
# SETTINGS
# ============================================================

# QR image size
BOX_SIZE = 10

# White border around QR
BORDER = 4


# ============================================================
# READ EXCEL AND GENERATE QR
# ============================================================

def main():

    print()
    print("========================================")
    print("   FULL INFORMATION QR GENERATOR")
    print("========================================")
    print()

    print("Database:")
    print(DATABASE_FILE)

    print()
    print("QR output:")
    print(QR_OUTPUT_DIR)

    # --------------------------------------------------------
    # Check database
    # --------------------------------------------------------

    if not DATABASE_FILE.exists():

        print()
        print("ERROR:")
        print("parcel_database.xlsx was not found.")

        print()
        print("Expected:")
        print(DATABASE_FILE)

        return

    # --------------------------------------------------------
    # Create QR directory
    # --------------------------------------------------------

    QR_OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Open Excel
    # --------------------------------------------------------

    workbook = load_workbook(
        DATABASE_FILE,
        read_only=True,
        data_only=True
    )

    if "Parcel_Data" not in workbook.sheetnames:

        print()
        print(
            "ERROR: Parcel_Data sheet was not found."
        )

        workbook.close()
        return

    sheet = workbook["Parcel_Data"]

    # --------------------------------------------------------
    # Read headers
    # --------------------------------------------------------

    headers = [
        cell.value
        for cell in sheet[1]
    ]

    print()
    print("Columns found:")
    print(headers)

    # --------------------------------------------------------
    # Process every parcel
    # --------------------------------------------------------

    generated = 0
    skipped = 0

    for row_number, row in enumerate(
        sheet.iter_rows(
            min_row=2,
            values_only=True
        ),
        start=2
    ):

        if not row:
            continue

        # ----------------------------------------------------
        # Convert Excel row into dictionary
        # ----------------------------------------------------

        parcel = {}

        for index, header in enumerate(headers):

            if index < len(row):

                value = row[index]

            else:

                value = None

            # JSON cannot directly serialize some Excel types.
            # Convert dates/times/etc. to strings.
            if value is not None:

                value = str(value)

            parcel[header] = value

        # ----------------------------------------------------
        # QR ID is mandatory
        # ----------------------------------------------------

        qr_id = parcel.get("qr_id")

        if not qr_id:

            print()
            print(
                f"Skipping Excel row {row_number}: "
                "qr_id is empty."
            )

            skipped += 1
            continue

        qr_id = str(qr_id).strip()

        parcel["qr_id"] = qr_id

        # ----------------------------------------------------
        # Convert entire parcel into JSON
        # ----------------------------------------------------
        #
        # THIS IS THE IMPORTANT PART.
        #
        # The QR will contain ALL the information:
        #
        # qr_id
        # order_id
        # product_name
        # category
        # quantity
        # weight
        # delivery information
        # receiver information
        # etc.
        #
        # ----------------------------------------------------

        qr_data = json.dumps(
            parcel,
            separators=(",", ":"),
            ensure_ascii=False
        )

        # ----------------------------------------------------
        # Create QR
        # ----------------------------------------------------

        qr = qrcode.QRCode(
            version=None,

            error_correction=(
                qrcode.constants.ERROR_CORRECT_M
            ),

            box_size=BOX_SIZE,

            border=BORDER
        )

        qr.add_data(qr_data)

        qr.make(
            fit=True
        )

        image = qr.make_image(
            fill_color="black",
            back_color="white"
        )

        # ----------------------------------------------------
        # Save image
        # ----------------------------------------------------

        output_file = (
            QR_OUTPUT_DIR /
            f"{qr_id}.png"
        )

        image.save(
            output_file
        )

        generated += 1

        # ----------------------------------------------------
        # Progress
        # ----------------------------------------------------

        if generated <= 10 or generated % 100 == 0:

            print(
                f"Generated {generated}: "
                f"{qr_id}.png"
            )

    workbook.close()

    # ========================================================
    # RESULT
    # ========================================================

    print()
    print("========================================")
    print("       QR GENERATION COMPLETE")
    print("========================================")
    print()

    print(
        "QR codes generated:",
        generated
    )

    print(
        "Rows skipped:",
        skipped
    )

    print()
    print("QR folder:")
    print(QR_OUTPUT_DIR)

    print()
    print(
        "IMPORTANT:"
    )

    print(
        "Each QR now contains the COMPLETE "
        "parcel information."
    )

    print()
    print(
        "The camera does NOT need to search "
        "Parcel_Data to get the information."
    )

    print()


if __name__ == "__main__":
    main()

