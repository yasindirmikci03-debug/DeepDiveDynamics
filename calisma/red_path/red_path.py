import cv2
import numpy as np
import argparse
import sys


def detect_red_path(image_path: str, output_path: str) -> np.ndarray:
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Goruntu yuklenemedi: {image_path}")

    h, w = img.shape[:2]
    b, g, r = cv2.split(img)

    red_mask = (
        (r.astype(int) - g.astype(int) > 30) &
        (r.astype(int) - b.astype(int) > 30) &
        (r > 80)
    ).astype(np.uint8) * 255

    red_mask[:, int(w * 0.78):] = 0

    kernel_open = np.ones((3, 3), np.uint8)
    red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_OPEN, kernel_open)

    kernel_vert  = np.ones((80, 15), np.uint8)
    kernel_horiz = np.ones((15, 40), np.uint8)

    closed = cv2.morphologyEx(red_mask, cv2.MORPH_CLOSE, kernel_vert)
    closed = cv2.morphologyEx(closed, cv2.MORPH_CLOSE, kernel_horiz)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours_sorted = sorted(contours, key=cv2.contourArea, reverse=True)

    path_mask = np.zeros_like(red_mask)

    for cnt in contours_sorted:
        area = cv2.contourArea(cnt)
        x, y, cw, ch = cv2.boundingRect(cnt)
        cx = x + cw // 2

        if area > 10000 and cx < w * 0.78:
            cv2.drawContours(path_mask, [cnt], -1, 255, -1)

    red_wide = (
        (r.astype(int) - g.astype(int) > 25) &
        (r.astype(int) - b.astype(int) > 25) &
        (r > 70)
    ).astype(np.uint8) * 255

    red_wide[:, int(w * 0.78):] = 0

    kernel_expand = np.ones((50, 50), np.uint8)
    path_expanded = cv2.dilate(path_mask, kernel_expand)

    result = cv2.bitwise_and(red_wide, path_expanded)

    kernel_final = np.ones((70, 20), np.uint8)
    result = cv2.morphologyEx(result, cv2.MORPH_CLOSE, kernel_final)

    contours_final, _ = cv2.findContours(result, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    clean = np.zeros_like(result)

    for cnt in contours_final:
        if cv2.contourArea(cnt) > 2000:
            cv2.drawContours(clean, [cnt], -1, 255, -1)

    cv2.imwrite(output_path, clean)

    white_pixels = int(np.sum(clean > 0))
    total_pixels = h * w
    coverage = white_pixels / total_pixels * 100

    print(f"[OK] Sonuc kaydedildi: {output_path}")
    print(f"     Goruntu boyutu   : {w} x {h} piksel")
    print(f"     Yol alani        : {white_pixels:,} piksel ({coverage:.1f}%)")

    return clean


def save_overlay(image_path: str, mask: np.ndarray, output_path: str) -> None:
    img = cv2.imread(image_path)
    overlay = img.copy()
    overlay[mask > 0] = (0, 255, 0)
    blended = cv2.addWeighted(img, 0.6, overlay, 0.4, 0)
    cv2.imwrite(output_path, blended)
    print(f"[OK] Overlay kaydedildi: {output_path}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Siyah zemin uzerindeki kirmizi yolu tespit et"
    )
    parser.add_argument(
        "--input", "-i",
        required=True,
        help="Girdi gorsel dosya yolu (jpg, png, ...)"
    )
    parser.add_argument(
        "--output", "-o",
        default="red_path_mask.png",
        help="Cikti binary maske dosya yolu"
    )
    parser.add_argument(
        "--overlay",
        default=None,
        help="Opsiyonel: overlay ciktisi dosya yolu"
    )
    return parser.parse_args()


if __name__ == "__main__":
    INPUT_PATH  = r"C:\Users\yasin.DESKTOP-2B5DG6R\Desktop\calisma\red_path\red.jpeg"
    OUTPUT_PATH = r"C:\Users\yasin.DESKTOP-2B5DG6R\Desktop\calisma\red_path\output.png"
    OVERLAY_PATH = r"C:\Users\yasin.DESKTOP-2B5DG6R\Desktop\calisma\red_path\overlay.png"  # istemiyorsan None yap

    mask = detect_red_path(INPUT_PATH, OUTPUT_PATH)

    if OVERLAY_PATH:
        save_overlay(INPUT_PATH, mask, OVERLAY_PATH)