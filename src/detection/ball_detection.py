import cv2
import numpy as np


class BallDetector:
    def crop_table(self, frame):
        h, w, _ = frame.shape

        x1 = int(w * 0.1)
        x2 = int(w * 0.9)
        y1 = int(h * 0.2)
        y2 = int(h * 0.9)

        return frame[y1:y2, x1:x2], (x1, y1)
    def __init__(self):
        # HoughCircles params (tuned)
        self.dp = 1.2
        self.min_dist = 18
        self.param1 = 80
        self.param2 = 20
        self.min_radius = 8
        self.max_radius = 22

    def detect(self, frame):
        output = frame.copy()
        detections = []

        h, w, _ = frame.shape

        # =========================
        # 1. PREPROCESS
        # =========================
        cropped, offset = self.crop_table(frame)
        ox, oy = offset

        scale = 0.5
        small = cv2.resize(cropped, None, fx=scale, fy=scale)

        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (9, 9), 1.5)

        # =========================
        # 2. TABLE MASK (IMPORTANT)
        # =========================
        #table_mask = self.get_table_mask(small)
        #gray = cv2.bitwise_and(gray, gray, mask=table_mask)

        # =========================
        # 3. HOUGH CIRCLES
        # =========================
        circles = cv2.HoughCircles(
            gray,
            cv2.HOUGH_GRADIENT,
            dp=self.dp,
            minDist=self.min_dist,
            param1=self.param1,
            param2=self.param2,
            minRadius=self.min_radius,
            maxRadius=self.max_radius
        )

        if circles is None:
            return output, detections

        circles = np.uint16(np.around(circles))
        print("circles:", circles)
        # =========================
        # 4. VALIDATION PIPELINE
        # =========================
        for (x, y, r) in circles[0, :]:
            # Scale back
            x = int(x / scale) + ox
            y = int(y / scale) + oy
            r = int(r / scale)

            if not self.is_inside_frame(x, y, r, w, h):
                continue

            if not self.is_valid_ball(frame, x, y, r):
                continue

            #if not self.is_circle(frame, x, y, r):
            #    continue

            color = self.get_ball_color(frame, x, y, r)

            if color == "unknown":
                continue

            detections.append((x, y, r, color))

            # =========================
            # DRAW
            # =========================
            draw_color = (255, 255, 255) if color == "white" else (0, 255, 0)

            cv2.circle(output, (x, y), r, draw_color, 2)
            cv2.circle(output, (x, y), 2, (0, 0, 255), 3)

            cv2.putText(
                output,
                color,
                (x - 15, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                draw_color,
                2
            )

        return output, detections

    # =========================
    # TABLE MASK
    # =========================
    def get_table_mask(self, frame):
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # Detect mid-brightness (table area)
        lower = np.array([0, 0, 80])
        upper = np.array([180, 80, 200])

        mask = cv2.inRange(hsv, lower, upper)

        kernel = np.ones((7, 7), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.dilate(mask, kernel, iterations=2)

        return mask

    # =========================
    # FRAME BOUNDS CHECK
    # =========================
    def is_inside_frame(self, x, y, r, w, h):
        margin = 30
        if x < margin or x > w - margin:
            return False
        if y < margin or y > h - margin:
            return False
        return True

    # =========================
    # BALL VALIDATION (HSV)
    # =========================
    def is_valid_ball(self, frame, x, y, r):
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        x1 = max(0, x - r)
        y1 = max(0, y - r)
        x2 = min(frame.shape[1], x + r)
        y2 = min(frame.shape[0], y + r)

        roi = hsv[y1:y2, x1:x2]

        if roi.size == 0:
            return False

        mask = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
        cv2.circle(mask, (r, r), r, 255, -1)

        pixels = roi[mask == 255]

        if len(pixels) == 0:
            return False

        h, s, v = np.mean(pixels, axis=0)

        # Reject dark (pockets/shadows)
        if v < 60:
            return False

        # Reject table cloth
        if 35 < h < 100 and s > 50:
            return False

        return True

    # =========================
    # SHAPE VALIDATION
    # =========================
    def is_circle(self, frame, x, y, r):
        x1 = max(0, x - r)
        y1 = max(0, y - r)
        x2 = min(frame.shape[1], x + r)
        y2 = min(frame.shape[0], y + r)

        roi = frame[y1:y2, x1:x2]

        if roi.size == 0:
            return False

        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 50, 255, cv2.THRESH_BINARY)

        contours, _ = cv2.findContours(
            thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        if len(contours) == 0:
            return False

        cnt = max(contours, key=cv2.contourArea)

        area = cv2.contourArea(cnt)
        circle_area = np.pi * r * r

        if circle_area == 0:
            return False

        ratio = area / circle_area

        return ratio > 0.5

    # =========================
    # COLOR CLASSIFICATION
    # =========================
    def get_ball_color(self, frame, x, y, r):
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        x1 = max(0, x - r)
        y1 = max(0, y - r)
        x2 = min(frame.shape[1], x + r)
        y2 = min(frame.shape[0], y + r)

        roi = hsv[y1:y2, x1:x2]

        if roi.size == 0:
            return "unknown"

        mask = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
        cv2.circle(mask, (r, r), r, 255, -1)

        pixels = roi[mask == 255]

        if len(pixels) == 0:
            return "unknown"

        h, s, v = np.mean(pixels, axis=0)

        # White ball
        if v > 180 and s < 30:
            return "white"

        # Colored balls
        if v > 120 and s > 30:
            return "colored"
        return "unknown"
    