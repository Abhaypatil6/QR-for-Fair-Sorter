# Synthetic Parcel QR Dataset

Generated: 2026-09-23
Records: 1000

## Files

- `parcel_dataset.csv` - tabular parcel information
- `parcel_dataset.json` - same data in JSON format
- `qr_codes/` - 1000 QR images
- `README.md` - dataset documentation

## QR design

Each QR code contains only the unique `qr_id`, for example:

`PKG-000001`

The application should use that ID to look up the remaining parcel information from the CSV/JSON/database.

## Suggested project flow

Camera -> QR decoder -> qr_id -> parcel database -> parcel information

All names, addresses, agents, products, and parcel records in this dataset are synthetic.
