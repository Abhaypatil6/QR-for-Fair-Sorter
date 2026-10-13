import cv2
import threading
import time


class QRDetector:

    def __init__(self, camera_device="/dev/video6"):

        self.camera_device = camera_device

        self.cap = None
        self.detector = cv2.QRCodeDetector()

        self.running = False
        self.thread = None

        self.qr_detected = False
        self.qr_data = ""

        self.lock = threading.Lock()

    # ---------------------------------------------------------
    # START CAMERA
    # ---------------------------------------------------------

    def start(self):

        print("\n========================================")
        print("          STARTING QR CAMERA")
        print("========================================")

        self.cap = cv2.VideoCapture(
            self.camera_device,
            cv2.CAP_V4L2
        )

        if not self.cap.isOpened():
            raise RuntimeError(
                f"Could not open camera {self.camera_device}"
            )

        # Camera resolution
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        self.running = True

        self.thread = threading.Thread(
            target=self._camera_loop,
            daemon=True
        )

        self.thread.start()

        print("Camera started successfully.")
        print("Camera device:", self.camera_device)

    # ---------------------------------------------------------
    # CAMERA LOOP
    # ---------------------------------------------------------

    def _camera_loop(self):

        while self.running:

            ret, frame = self.cap.read()

            if not ret:
                print("Camera frame read failed.")
                time.sleep(0.05)
                continue

            data, points, _ = self.detector.detectAndDecode(frame)

            detected = False

            if points is not None and data:
                detected = True

                with self.lock:
                    self.qr_detected = True
                    self.qr_data = data

                # Draw QR boundary
                points = points.astype(int)

                for i in range(4):
                    p1 = tuple(points[0][i])
                    p2 = tuple(points[0][(i + 1) % 4])

                    cv2.line(
                        frame,
                        p1,
                        p2,
                        (0, 255, 0),
                        3
                    )

                cv2.putText(
                    frame,
                    "QR DETECTED",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    data[:60],
                    (20, 75),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

            else:

                with self.lock:
                    self.qr_detected = False
                    self.qr_data = ""

                cv2.putText(
                    frame,
                    "QR NOT DETECTED",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    2
                )

            cv2.imshow(
                "FAIRINO QR CAMERA",
                frame
            )

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):

                print("\nCamera stopped by user.")

                self.running = False

                break

        self._close_camera()

    # ---------------------------------------------------------
    # CHECK QR STATUS
    # ---------------------------------------------------------

    def is_qr_detected(self):

        with self.lock:
            return self.qr_detected

    # ---------------------------------------------------------
    # GET QR DATA
    # ---------------------------------------------------------

    def get_qr_data(self):

        with self.lock:
            return self.qr_data

    # ---------------------------------------------------------
    # WAIT UNTIL QR IS DETECTED
    # ---------------------------------------------------------

    def wait_for_qr(self, timeout=None):

        print("\nWaiting for QR code...")

        start_time = time.time()

        while self.running:

            if self.is_qr_detected():

                data = self.get_qr_data()

                print("\n========================================")
                print("             QR DETECTED")
                print("========================================")
                print("QR data:", data)

                return True

            if timeout is not None:

                if time.time() - start_time >= timeout:

                    print("QR detection timeout.")

                    return False

            time.sleep(0.05)

        return False

    # ---------------------------------------------------------
    # STOP CAMERA
    # ---------------------------------------------------------

    def stop(self):

        print("\nStopping QR camera...")

        self.running = False

        if self.thread is not None:

            self.thread.join(timeout=2)

        self._close_camera()

    # ---------------------------------------------------------
    # CLOSE CAMERA
    # ---------------------------------------------------------

    def _close_camera(self):

        if self.cap is not None:

            self.cap.release()

            self.cap = None

        cv2.destroyAllWindows()