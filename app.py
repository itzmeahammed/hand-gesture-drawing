"""
Air Drawing Tool (Complete)
- Modes: MediaPipe hand/finger tracking OR HSV color object tracking
- Tools: Pen, Brush, Eraser
- Color palette clickable on-screen + keyboard shortcuts
- Thickness control, Clear, Save
- Optional HSV calibration for color-tracking mode (press 'h' to toggle)
- Keyboard:
    m : toggle input mode (HAND / COLOR)
    e : toggle eraser
    + / - : increase / decrease brush thickness
    c : clear canvas
    s : save drawing (saves merged frame and pure canvas)
    h : toggle HSV calibration sliders (only for COLOR mode)
    1-5: select palette color
    ESC : quit
"""

import cv2
import numpy as np
import mediapipe as mp
import os
from datetime import datetime

# ---------- Settings ----------
CAM_ID = 0
FRAME_W = 880
FRAME_H = 720

# Default brush settings
DEFAULT_COLOR = (0, 0, 255)   # BGR (red)
PALETTE = [
    (0, 0, 255),      # Red
    (0, 255, 0),      # Green
    (255, 0, 0),      # Blue
    (0, 255, 255),    # Yellow
    (255, 0, 255),    # Magenta
]
brush_thickness = 7
mode = "HAND"  # "HAND" or "COLOR"
eraser_on = False

# HSV calibration defaults (for COLOR mode)
hsv_on = False
h_min, s_min, v_min = 0, 100, 100
h_max, s_max, v_max = 10, 255, 255

# UI positions
palette_origin = (10, 10)
palette_size = (50, 50)
palette_spacing = 10

button_origin_y = palette_origin[1] + palette_size[1] + 10

# Initialize canvas and camera
cap = cv2.VideoCapture(CAM_ID)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)

canvas = None

# MediaPipe init
mp_hands = mp.solutions.hands
hands_detector = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6,
)

# Mouse click handling for on-screen buttons
mouse_down = False
mouse_x, mouse_y = 0, 0

def mouse_callback(event, x, y, flags, param):
    global mouse_down, mouse_x, mouse_y, DEFAULT_COLOR, eraser_on, brush_thickness, mode
    if event == cv2.EVENT_LBUTTONDOWN:
        mouse_down = True
        mouse_x, mouse_y = x, y
        # Check palette clicks
        px, py = palette_origin
        w, h = palette_size
        for i, col in enumerate(PALETTE):
            rx = px + i * (w + palette_spacing)
            ry = py
            if rx <= x <= rx + w and ry <= y <= ry + h:
                DEFAULT_COLOR = col
                eraser_on = False
                return
        # Check mode button (simple region)
        # Mode button rectangle:
        mx, my = 10, button_origin_y
        mw, mh = 200, 40
        if mx <= x <= mx + mw and my <= y <= my + mh:
            # toggle mode
            mode = "COLOR" if mode == "HAND" else "HAND"
            return
        # Clear button
        cx, cy = 220, button_origin_y
        cw, ch = 120, 40
        if cx <= x <= cx + cw and cy <= y <= cy + ch:
            clear_canvas()
            return
        # Save button
        sx, sy = 360, button_origin_y
        sw, sh = 120, 40
        if sx <= x <= sx + sw and sy <= y <= sy + sh:
            save_images()
            return
        # Eraser button
        ex, ey = 500, button_origin_y
        ew, eh = 120, 40
        if ex <= x <= ex + ew and ey <= y <= ey + eh:
            eraser_on = not eraser_on
            return

    elif event == cv2.EVENT_LBUTTONUP:
        mouse_down = False

cv2.namedWindow("Air Drawing")
cv2.setMouseCallback("Air Drawing", mouse_callback)

# Helper functions
def clear_canvas():
    global canvas
    canvas = np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)
    print("[INFO] Canvas cleared")

def save_images():
    # Save merged frame and pure canvas
    now = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = "air_drawing_out"
    os.makedirs(out_dir, exist_ok=True)
    # Merge for save (frame + canvas overlay)
    merged = merge_frame_and_canvas(current_frame.copy(), canvas.copy())
    cv2.imwrite(os.path.join(out_dir, f"merged_{now}.png"), merged)
    # Save pure canvas on white background
    white_bg = np.ones_like(canvas, dtype=np.uint8) * 255
    canvas_gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(canvas_gray, 20, 255, cv2.THRESH_BINARY)
    mask_inv = cv2.bitwise_not(mask)
    bg = cv2.bitwise_and(white_bg, white_bg, mask=mask_inv)
    fg = cv2.bitwise_and(canvas, canvas, mask=mask)
    pure = cv2.add(bg, fg)
    cv2.imwrite(os.path.join(out_dir, f"canvas_{now}.png"), pure)
    print(f"[INFO] Saved merged_{now}.png and canvas_{now}.png in {out_dir}")

def merge_frame_and_canvas(frame, canvas_img):
    # Merge canvas into frame by overlaying non-black pixels
    gray = cv2.cvtColor(canvas_img, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 20, 255, cv2.THRESH_BINARY)
    mask_inv = cv2.bitwise_not(mask)
    frame_bg = cv2.bitwise_and(frame, frame, mask=mask_inv)
    canvas_fg = cv2.bitwise_and(canvas_img, canvas_img, mask=mask)
    return cv2.add(frame_bg, canvas_fg)

def draw_ui(frame):
    # Draw color palette
    px, py = palette_origin
    w, h = palette_size
    for i, col in enumerate(PALETTE):
        rx = px + i * (w + palette_spacing)
        ry = py
        cv2.rectangle(frame, (rx, ry), (rx + w, ry + h), col, -1)
        cv2.rectangle(frame, (rx, ry), (rx + w, ry + h), (255,255,255), 2)

    # Mode button
    mx, my = 10, button_origin_y
    mw, mh = 200, 40
    mode_text = f"Mode: {mode} (click to toggle)"
    cv2.rectangle(frame, (mx, my), (mx + mw, my + mh), (50, 50, 50), -1)
    cv2.putText(frame, mode_text, (mx+8, my+26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1, cv2.LINE_AA)

    # Clear button
    cx, cy = 220, button_origin_y
    cw, ch = 120, 40
    cv2.rectangle(frame, (cx, cy), (cx + cw, cy + ch), (50,50,50), -1)
    cv2.putText(frame, "Clear (c)", (cx+8, cy+26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1, cv2.LINE_AA)

    # Save button
    sx, sy = 360, button_origin_y
    sw, sh = 120, 40
    cv2.rectangle(frame, (sx, sy), (sx + sw, sy + sh), (50,50,50), -1)
    cv2.putText(frame, "Save (s)", (sx+14, sy+26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1, cv2.LINE_AA)

    # Eraser button
    ex, ey = 500, button_origin_y
    ew, eh = 120, 40
    er_text = "Eraser" if eraser_on else "Eraser"
    cv2.rectangle(frame, (ex, ey), (ex + ew, ey + eh), (50,50,50), -1)
    cv2.putText(frame, "Eraser (e)", (ex+8, ey+26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1, cv2.LINE_AA)

    # Thickness display and +/- hints
    cv2.putText(frame, f"Thickness: {brush_thickness} (+/-)", (650, button_origin_y + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1)

    # HSV hint
    cv2.putText(frame, "Press 'h' to toggle HSV calibrator (COLOR mode)", (10, button_origin_y + 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220,220,220), 1)

def hsv_trackbars_create():
    cv2.namedWindow("HSV Calibrator")
    cv2.createTrackbar("H Min", "HSV Calibrator", h_min, 179, lambda v: None)
    cv2.createTrackbar("H Max", "HSV Calibrator", h_max, 179, lambda v: None)
    cv2.createTrackbar("S Min", "HSV Calibrator", s_min, 255, lambda v: None)
    cv2.createTrackbar("S Max", "HSV Calibrator", s_max, 255, lambda v: None)
    cv2.createTrackbar("V Min", "HSV Calibrator", v_min, 255, lambda v: None)
    cv2.createTrackbar("V Max", "HSV Calibrator", v_max, 255, lambda v: None)

def hsv_trackbars_read():
    hm = cv2.getTrackbarPos("H Min", "HSV Calibrator")
    hM = cv2.getTrackbarPos("H Max", "HSV Calibrator")
    sm = cv2.getTrackbarPos("S Min", "HSV Calibrator")
    sM = cv2.getTrackbarPos("S Max", "HSV Calibrator")
    vm = cv2.getTrackbarPos("V Min", "HSV Calibrator")
    vM = cv2.getTrackbarPos("V Max", "HSV Calibrator")
    return hm, sm, vm, hM, sM, vM

# Variables to keep track of previous point for drawing continuous strokes
prev_x, prev_y = None, None

# Keep a copy of last frame for saving merge
current_frame = None

# Initialize canvas
clear_canvas()

print("[INFO] Starting Air Drawing Tool")
print("[INFO] Keys: m-toggle mode, e-toggle eraser, +/- thickness, c-clear, s-save, h-toggle HSV calibrator, ESC-exit")

# Optional: create HSV calibrator window early (hidden until toggled)
hsv_window_created = False

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Camera read failed.")
            break

        frame = cv2.flip(frame, 1)
        frame = cv2.resize(frame, (FRAME_W, FRAME_H))
        current_frame = frame.copy()

        # Draw UI on the live frame (not on canvas)
        draw_ui(frame)

        # Input mode selection
        if mode == "HAND":
            # Use MediaPipe for fingertip tracking
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = hands_detector.process(rgb)

            if result.multi_hand_landmarks:
                # Only use first hand
                for hand_landmarks in result.multi_hand_landmarks:
                    # Landmark 8 = index fingertip
                    h, w, _ = frame.shape
                    lm = hand_landmarks.landmark[8]
                    x, y = int(lm.x * w), int(lm.y * h)

                    # draw small guide circle
                    cv2.circle(frame, (x, y), 8, (255,255,255), 2)

                    if prev_x is None and prev_y is None:
                        prev_x, prev_y = x, y

                    # choose draw color and thickness
                    if eraser_on:
                        # Draw with zero (erase) - set circle region to 0
                        cv2.circle(canvas, (x, y), brush_thickness*2, (0,0,0), -1)
                    else:
                        cv2.line(canvas, (prev_x, prev_y), (x, y), DEFAULT_COLOR, brush_thickness)
                    prev_x, prev_y = x, y
            else:
                prev_x, prev_y = None, None

        else:  # COLOR mode (HSV color object detection)
            if hsv_on and not hsv_window_created:
                hsv_trackbars_create()
                hsv_window_created = True

            if hsv_on:
                hm, sm, vm, hM, sM, vM = hsv_trackbars_read()
                lower = np.array([hm, sm, vm])
                upper = np.array([hM, sM, vM])
            else:
                lower = np.array([h_min, s_min, v_min])
                upper = np.array([h_max, s_max, v_max])

            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            mask = cv2.inRange(hsv, lower, upper)
            # morphological operations to clean mask
            kernel = np.ones((5,5), np.uint8)
            mask = cv2.erode(mask, kernel, iterations=1)
            mask = cv2.dilate(mask, kernel, iterations=2)

            # find contours
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours and len(contours) > 0:
                # find largest contour
                largest = max(contours, key=cv2.contourArea)
                if cv2.contourArea(largest) > 500:  # ignore small noise
                    (cx, cy), radius = cv2.minEnclosingCircle(largest)
                    cx, cy = int(cx), int(cy)
                    # draw guide circle
                    cv2.circle(frame, (cx, cy), int(radius), (255,255,255), 2)

                    if prev_x is None and prev_y is None:
                        prev_x, prev_y = cx, cy

                    if eraser_on:
                        cv2.circle(canvas, (cx, cy), brush_thickness*2, (0,0,0), -1)
                    else:
                        cv2.line(canvas, (prev_x, prev_y), (cx, cy), DEFAULT_COLOR, brush_thickness)
                    prev_x, prev_y = cx, cy
                else:
                    prev_x, prev_y = None, None
            else:
                prev_x, prev_y = None, None

            # If hsv calibrator open show mask
            if hsv_on:
                cv2.imshow("Mask", mask)

        # Merge and show
        merged = merge_frame_and_canvas(frame, canvas)
        cv2.imshow("Air Drawing", merged)
        cv2.imshow("Canvas", canvas)

        # Key handling
        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC
            break
        elif key == ord('c'):
            clear_canvas()
        elif key == ord('s'):
            save_images()
        elif key == ord('m'):
            mode = "COLOR" if mode == "HAND" else "HAND"
            print(f"[INFO] Switched mode to: {mode}")
            # reset prev points
            prev_x, prev_y = None, None
        elif key == ord('e'):
            eraser_on = not eraser_on
            print(f"[INFO] Eraser: {eraser_on}")
        elif key == ord('+') or key == ord('='):
            brush_thickness = min(100, brush_thickness + 1)
        elif key == ord('-') or key == ord('_'):
            brush_thickness = max(1, brush_thickness - 1)
        elif key == ord('h'):
            # toggle hsv calibrator window
            hsv_on = not hsv_on
            if hsv_on and not hsv_window_created:
                hsv_trackbars_create()
                hsv_window_created = True
            print(f"[INFO] HSV calibrator: {hsv_on}")
        elif key in [ord('1'), ord('2'), ord('3'), ord('4'), ord('5')]:
            idx = int(chr(key)) - 1
            if 0 <= idx < len(PALETTE):
                DEFAULT_COLOR = PALETTE[idx]
                eraser_on = False
                print(f"[INFO] Selected palette color {idx+1}")
        # allow clicking color palette via mouse - handled in callback

finally:
    cap.release()
    cv2.destroyAllWindows()
    hands_detector.close()
    print("[INFO] Exiting Air Drawing Tool")
