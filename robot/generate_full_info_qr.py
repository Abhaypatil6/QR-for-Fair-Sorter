
import qrcode
from pathlib import Path


# ============================================================
# CONFIGURATION
# ============================================================

# Project root:
# QR-Fair-Sorter/
PROJECT_ROOT = Path(__file__).resolve().parent

# Folder where QR images are saved
QR_FOLDER = PROJECT_ROOT / "qr_codes"

# Create folder if it does not exist
QR_FOLDER.mkdir(parents=True, exist_ok=True)


# ============================================================
# QR DATA
# ============================================================
#
# ONLY THESE 5 FIELDS ARE STORED INSIDE THE QR CODE:
#
# 1. qr_id
# 2. order_id
# 3. product_name
# 4. category
# 5. customer_name
#
# ============================================================

qr_data = [
    {
        "qr_id": "PKG-000001",
        "order_id": "ORD-100001",
        "product_name": "Wireless Mouse",
        "category": "Electronics",
        "customer_name": "Rahul Sharma",
    },

    {
        "qr_id": "PKG-000002",
        "order_id": "ORD-100002",
        "product_name": "Mechanical Keyboard",
        "category": "Electronics",
        "customer_name": "Amit Patil",
    },

    {
        "qr_id": "PKG-000003",
        "order_id": "ORD-100003",
        "product_name": "USB-C Cable",
        "category": "Accessories",
        "customer_name": "Priya Singh",
    },

    {
        "qr_id": "PKG-000004",
        "order_id": "ORD-100004",
        "product_name": "Bluetooth Speaker",
        "category": "Electronics",
        "customer_name": "Sneha Verma",
    },

    {
        "qr_id": "PKG-000005",
        "order_id": "ORD-100005",
        "product_name": "Laptop Stand",
        "category": "Computer Accessories",
        "customer_name": "Vikas Kumar",
    },
]


# ============================================================
# CREATE QR TEXT
# ============================================================

def create_qr_text(parcel):

    qr_text = (
        f"QR ID: {parcel['qr_id']}\n"
        f"Order ID: {parcel['order_id']}\n"
        f"Product Name: {parcel['product_name']}\n"
        f"Category: {parcel['category']}\n"
        f"Customer Name: {parcel['customer_name']}"
    )

    return qr_text


# ============================================================
# GENERATE ONE QR CODE
# ============================================================

def generate_qr(parcel):

    qr_text = create_qr_text(parcel)

    qr = qrcode.QRCode(
        version=None,
        error_correction=qrcode.constants.ERROR_CORRECT_M,
        box_size=12,
        border=5,
    )

    qr.add_data(qr_text)
    qr.make(fit=True)

    image = qr.make_image()

    filename = f"{parcel['qr_id']}.png"

    output_path = QR_FOLDER / filename

    image.save(output_path)

    print("----------------------------------------")
    print("QR CODE GENERATED")
    print("----------------------------------------")
    print("QR ID        :", parcel["qr_id"])
    print("Order ID     :", parcel["order_id"])
    print("Product      :", parcel["product_name"])
    print("Category     :", parcel["category"])
    print("Customer     :", parcel["customer_name"])
    print("File         :", output_path)
    print()


# ============================================================
# MAIN
# ============================================================

def main():

    print()
    print("========================================")
    print("       QR CODE GENERATOR")
    print("========================================")
    print()

    print("QR folder:")
    print(QR_FOLDER)
    print()

    print("Generating QR codes...")
    print()

    for parcel in qr_data:
        generate_qr(parcel)

    print("========================================")
    print("       GENERATION COMPLETE")
    print("========================================")
    print()

    print("Total QR codes generated:", len(qr_data))
    print()

    print("QR files are saved in:")
    print(QR_FOLDER)
    print()


if __name__ == "__main__":
    main()

