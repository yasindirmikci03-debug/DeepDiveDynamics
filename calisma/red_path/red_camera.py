"""
Gercek Zamanli Kirmizi Yol Tespiti + Merkez Takibi
====================================================
Ozellikler:
  - Kirmizi yol tespiti (HSV + BGR)
  - Ani merkez noktasi: arti (+) isaretleri + koordinat
  - Sapma bilgisi (sol/sag, yukari/asagi)

Tuslar:
  [Q] / ESC : Cikis
  [S]       : Ekran goruntusu kaydet
  [+/-]     : Sag kesme oranini ayarla
"""

import cv2
import numpy as np


# ============================================================
#  TESPIT
# ============================================================

def detect_red_path_frame(frame: np.ndarray, right_cutoff: float = 0.78) -> np.ndarray:
    h, w = frame.shape[:2]

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    lower_red1 = np.array([0,   120, 70])
    upper_red1 = np.array([10,  255, 255])
    lower_red2 = np.array([165, 120, 70])
    upper_red2 = np.array([180, 255, 255])

    hsv_mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
    hsv_mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
    hsv_mask  = cv2.bitwise_or(hsv_mask1, hsv_mask2)

    b, g, r = cv2.split(frame)
    bgr_mask = (
        (r.astype(int) - g.astype(int) > 40) &
        (r.astype(int) - b.astype(int) > 40) &
        (r > 100)
    ).astype(np.uint8) * 255

    red_mask = cv2.bitwise_and(hsv_mask, bgr_mask)
    red_mask[:, int(w * right_cutoff):] = 0

    kernel_open = np.ones((3, 3), np.uint8)
    red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_OPEN, kernel_open)

    kernel_vert  = np.ones((80, 15), np.uint8)
    kernel_horiz = np.ones((15, 40), np.uint8)
    closed = cv2.morphologyEx(red_mask, cv2.MORPH_CLOSE, kernel_vert)
    closed = cv2.morphologyEx(closed,   cv2.MORPH_CLOSE, kernel_horiz)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours_sorted = sorted(contours, key=cv2.contourArea, reverse=True)

    path_mask = np.zeros_like(red_mask)
    for cnt in contours_sorted:
        area = cv2.contourArea(cnt)
        x, y, cw, ch = cv2.boundingRect(cnt)
        cx = x + cw // 2
        if area > 5000 and cx < w * right_cutoff:
            cv2.drawContours(path_mask, [cnt], -1, 255, -1)

    kernel_expand = np.ones((50, 50), np.uint8)
    path_expanded = cv2.dilate(path_mask, kernel_expand)
    result = cv2.bitwise_and(red_mask, path_expanded)

    kernel_final = np.ones((70, 20), np.uint8)
    result = cv2.morphologyEx(result, cv2.MORPH_CLOSE, kernel_final)

    contours_final, _ = cv2.findContours(result, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    clean = np.zeros_like(result)
    for cnt in contours_final:
        if cv2.contourArea(cnt) > 2000:
            cv2.drawContours(clean, [cnt], -1, 255, -1)

    return clean


# ============================================================
#  MERKEZ
# ============================================================

def get_center(mask: np.ndarray):
    """En buyuk konturun agirlik merkezini dondurur. (cx, cy) veya (None, None)"""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, None
    largest = max(contours, key=cv2.contourArea)
    M = cv2.moments(largest)
    if M["m00"] == 0:
        return None, None
    return int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])


def draw_crosshair(img, cx, cy, color=(0, 0, 255), size=22, thickness=2):
    """Arti (+) isaretleri ve merkez noktasi cizer."""
    cv2.line(img,   (cx - size, cy), (cx + size, cy), color, thickness)
    cv2.line(img,   (cx, cy - size), (cx, cy + size), color, thickness)
    cv2.circle(img, (cx, cy), 5, color, -1)
    cv2.circle(img, (cx, cy), 5, (255, 255, 255), 1)  # beyaz dis halka


# ============================================================
#  ANA DONGU
# ============================================================

def main():
    CAMERA_INDEX = 0
    RIGHT_CUTOFF = 0.78

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print(f"[HATA] Kamera acilamadi! (index={CAMERA_INDEX})")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("=" * 50)
    print("  Kirmizi Yol Tespiti + Merkez Takibi")
    print("=" * 50)
    print("  [Q] / ESC : Cikis")
    print("  [S]       : Ekran goruntusu kaydet")
    print("  [+/-]     : Sag kesme oranini ayarla")
    print("=" * 50)

    screenshot_count = 0
    frame_count      = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[HATA] Kare alinamadi!")
            break

        fh, fw = frame.shape[:2]

        # Tespit
        mask = detect_red_path_frame(frame, right_cutoff=RIGHT_CUTOFF)

        # Overlay
        overlay = frame.copy()
        overlay[mask > 0] = (0, 255, 0)
        overlay_img = cv2.addWeighted(frame, 0.6, overlay, 0.4, 0)

        # Merkez hesapla
        cx, cy = get_center(mask)

        # Arti + koordinat ciz
        if cx is not None:
            draw_crosshair(overlay_img, cx, cy)

            offset_x = cx - fw // 2
            offset_y = cy - fh // 2
            yon_x = "SAG"  if offset_x >= 0 else "SOL"
            yon_y = "ASAGI" if offset_y >= 0 else "YUKARI"

            cv2.putText(overlay_img,
                        f"({cx}, {cy})",
                        (cx + 12, cy - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
            cv2.putText(overlay_img,
                        f"{yon_x} {abs(offset_x)}px | {yon_y} {abs(offset_y)}px",
                        (cx + 12, cy + 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 255), 1)
        else:
            cv2.putText(overlay_img, "Yol bulunamadi",
                        (10, fh - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        # Maske paneli - merkezi de goster
        mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        if cx is not None:
            draw_crosshair(mask_bgr, cx, cy)

        # Yan yana
        combined = np.hstack([overlay_img, mask_bgr])

        white_px = int(np.sum(mask > 0))
        coverage = white_px / (fh * fw) * 100

        cv2.putText(combined, f"Yol: {coverage:.1f}%",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(combined, "OVERLAY", (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 0), 1)
        cv2.putText(combined, "MASKE", (fw + 10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1)
        cv2.putText(combined,
                    f"Sag kesme: {RIGHT_CUTOFF:.2f}  |  [S] kaydet  |  [Q] cikis",
                    (10, combined.shape[0] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160, 160, 160), 1)

        cv2.imshow("Kirmizi Yol Tespiti", combined)

        key = cv2.waitKey(1) & 0xFF

        if key in (ord('q'), 27):
            print("Cikiliyor...")
            break

        elif key == ord('s'):
            screenshot_count += 1
            cv2.imwrite(f"screenshot_overlay_{screenshot_count}.png", overlay_img)
            cv2.imwrite(f"screenshot_mask_{screenshot_count}.png", mask)
            coord = f"({cx}, {cy})" if cx is not None else "yok"
            print(f"[OK] Kaydedildi #{screenshot_count} | Merkez: {coord}")

        elif key in (ord('+'), ord('=')):
            RIGHT_CUTOFF = min(1.0, RIGHT_CUTOFF + 0.05)
            print(f"Sag kesme: {RIGHT_CUTOFF:.2f}")

        elif key == ord('-'):
            RIGHT_CUTOFF = max(0.1, RIGHT_CUTOFF - 0.05)
            print(f"Sag kesme: {RIGHT_CUTOFF:.2f}")

        frame_count += 1

    cap.release()
    cv2.destroyAllWindows()
    print(f"Toplam islenen kare: {frame_count}")


if __name__ == "__main__":
    main()
    