import cv2
import sys
import time

# ============================================================
# CAMERA
# ============================================================

CAMERA_DEVICE = "/dev/video6"

# ============================================================
# OPEN CAMERA
# ============================================================

print("========================================")
print("       QR CAMERA TEST")
print("========================================")
print()

print("Camera:", CAMERA_DEVICE)

camera = cv2.VideoCapture(
    CAMERA_DEVICE,
    cv2.CAP_V4L2
)

if not camera.isOpened():
    print()
    print("ERROR: Cannot open camera.")
    print("Check:")
    print("    ls /dev/video*")
    sys.exit(1)

# ============================================================
# CAMERA SETTINGS
# ============================================================

camera.set(
    cv2.CAP_PROP_FRAME_WIDTH,
    1280
)

camera.set(
    cv2.CAP_PROP_FRAME_HEIGHT,
    720
)

camera.set(
    cv2.CAP_PROP_FPS,
    30
)

# ============================================================
# QR DETECTOR
# ============================================================

detector = cv2.QRCodeDetector()

print()
print("Camera opened successfully.")
print()
print("Show the NEW QR code clearly to the camera.")
print()
print("Recommended:")
print("1. Keep QR straight.")
print("2. Keep entire QR visible.")
print("3. Use good lighting.")
print("4. Do not hold QR too far away.")
print()
print("Press ESC to stop.")
print()

# ============================================================
# PREVENT PRINT FLOOD
# ============================================================

last_print = 0

# ============================================================
# DETECTION FUNCTION
# ============================================================

def detect_qr(frame):

    # --------------------------------------------------------
    # Method 1
    # Original image
    # --------------------------------------------------------

    try:
        data, points, _ = detector.detectAndDecode(frame)

        if data:
            return data, points, "ORIGINAL"

    except Exception:
        pass

    # --------------------------------------------------------
    # Method 2
    # Grayscale
    # --------------------------------------------------------

    try:

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        data, points, _ = detector.detectAndDecode(
            gray
        )

        if data:
            return data, points, "GRAYSCALE"

    except Exception:
        pass

    # --------------------------------------------------------
    # Method 3
    # CLAHE contrast enhancement
    # --------------------------------------------------------

    try:

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        clahe = cv2.createCLAHE(
            clipLimit=2.0,
            tileGridSize=(8, 8)
        )

        enhanced = clahe.apply(gray)

        data, points, _ = detector.detectAndDecode(
            enhanced
        )

        if data:
            return data, points, "CLAHE"

    except Exception:
        pass

    # --------------------------------------------------------
    # Method 4
    # Binary threshold
    # --------------------------------------------------------

    try:

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        _, threshold = cv2.threshold(
            gray,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

        data, points, _ = detector.detectAndDecode(
            threshold
        )

        if data:
            return data, points, "THRESHOLD"

    except Exception:
        pass

    # --------------------------------------------------------
    # Method 5
    # Adaptive threshold
    # --------------------------------------------------------

    try:

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        adaptive = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            31,
            5
        )

        data, points, _ = detector.detectAndDecode(
            adaptive
        )

        if data:
            return data, points, "ADAPTIVE"

    except Exception:
        pass

    # --------------------------------------------------------
    # Method 6
    # Enlarged image
    # --------------------------------------------------------

    try:

        enlarged = cv2.resize(
            frame,
            None,
            fx=1.5,
            fy=1.5,
            interpolation=cv2.INTER_CUBIC
        )

        data, points, _ = detector.detectAndDecode(
            enlarged
        )

        if data:

            if points is not None:
                points = points / 1.5

            return data, points, "ENLARGED"

    except Exception:
        pass

    # --------------------------------------------------------
    # Method 7
    # detectAndDecodeMulti
    # --------------------------------------------------------

    try:

        success, decoded_info, points, _ = (
            detector.detectAndDecodeMulti(frame)
        )

        if success and decoded_info:

            for i, value in enumerate(decoded_info):

                if value:

                    detected_points = None

                    if points is not None:
                        detected_points = points[i]

                    return (
                        value,
                        detected_points,
                        "MULTI"
                    )

    except Exception:
        pass

    return None, None, None


# ============================================================
# MAIN CAMERA LOOP
# ============================================================

while True:

    ret, frame = camera.read()

    if not ret:

        print(
            "ERROR: Cannot read camera frame."
        )

        time.sleep(0.1)

        continue

    # --------------------------------------------------------
    # DETECT
    # --------------------------------------------------------

    data, points, method = detect_qr(
        frame
    )

    # --------------------------------------------------------
    # QR FOUND
    # --------------------------------------------------------

    if data:

        print()
        print("========================================")
        print("             QR DETECTED")
        print("========================================")
        print()
        print("Detection method:")
        print(method)
        print()
        print("RAW QR DATA:")
        print(data)
        print()
        print("========================================")

        # ----------------------------------------------------
        # Draw QR boundary
        # ----------------------------------------------------

        if points is not None:

            try:

                points = points.astype(int)

                if len(points.shape) == 3:
                    points = points[0]

                for i in range(4):

                    p1 = tuple(
                        points[i]
                    )

                    p2 = tuple(
                        points[
                            (i + 1) % 4
                        ]
                    )

                    cv2.line(
                        frame,
                        p1,
                        p2,
                        (0, 255, 0),
                        4
                    )

            except Exception:
                pass

        # ----------------------------------------------------
        # Display detection
        # ----------------------------------------------------

        cv2.putText(
            frame,
            "QR DETECTED",
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (0, 255, 0),
            3
        )

        cv2.putText(
            frame,
            method,
            (30, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        # Display first part of QR
        display_data = str(data)[:80]

        cv2.putText(
            frame,
            display_data,
            (30, 130),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            2
        )

    # --------------------------------------------------------
    # QR NOT FOUND
    # --------------------------------------------------------

    else:

        cv2.putText(
            frame,
            "QR NOT DETECTED",
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (0, 0, 255),
            3
        )

    # --------------------------------------------------------
    # CAMERA INFO
    # --------------------------------------------------------

    cv2.putText(
        frame,
        "CAMERA: /dev/video6",
        (30, 170),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        "ESC = EXIT",
        (30, 205),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    # --------------------------------------------------------
    # SHOW
    # --------------------------------------------------------

    cv2.imshow(
        "QR CAMERA - video6",
        frame
    )

    # --------------------------------------------------------
    # KEY
    # --------------------------------------------------------

    key = cv2.waitKey(1) & 0xFF

    if key == 27:
        break


# ============================================================
# CLEANUP
# ============================================================

camera.release()

cv2.destroyAllWindows()

print()
print("Camera closed.")