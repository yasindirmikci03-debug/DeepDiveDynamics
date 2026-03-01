import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

img = cv2.imread(r'C:\Users\yasin.DESKTOP-2B5DG6R\Desktop\calisma\Thresholding\threshold.jpg')
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
h, w = gray.shape

blur3   = cv2.GaussianBlur(gray, (3,3), 0)
blur7   = cv2.GaussianBlur(gray, (7,7), 0)
blur15  = cv2.GaussianBlur(gray, (15,15), 0)
clahe   = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
eq      = clahe.apply(gray)

_, otsu = cv2.threshold(blur7, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

t1, t2 = 60, 160
multi = np.zeros_like(gray)
multi[gray > t2] = 255
multi[(gray > t1) & (gray <= t2)] = 128

adp_gauss = cv2.adaptiveThreshold(eq, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY, 21, 4)

win = 31
mean  = cv2.blur(gray.astype(np.float64), (win,win))
mean2 = cv2.blur((gray.astype(np.float64))**2, (win,win))
std   = np.sqrt(np.maximum(mean2 - mean**2, 0))
k     = 0.2
R     = 128.0
sauvola_thresh = mean * (1 + k * (std / R - 1))
sauvola = (gray.astype(np.float64) > sauvola_thresh).astype(np.uint8) * 255

canny = cv2.Canny(blur7, 40, 120)
kern3 = np.ones((3,3), np.uint8)
canny_d = cv2.dilate(canny, kern3, iterations=2)

hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
mask_w = cv2.inRange(hsv, np.array([0,0,160]), np.array([180,60,255]))
mask_r1 = cv2.inRange(hsv, np.array([0,100,50]),  np.array([10,255,255]))
mask_r2 = cv2.inRange(hsv, np.array([160,100,50]),np.array([180,255,255]))
mask_red = cv2.bitwise_or(mask_r1, mask_r2)
mask_b = cv2.inRange(hsv, np.array([100,50,100]), np.array([130,255,255]))
mask_car_hsv = cv2.bitwise_or(mask_w, cv2.bitwise_or(mask_red, mask_b))
mask_car_hsv = cv2.morphologyEx(mask_car_hsv, cv2.MORPH_CLOSE, np.ones((15,15),np.uint8))

lab = cv2.cvtColor(img, cv2.COLOR_BGR2Lab)
L   = lab[:,:,0]
_, lab_thresh = cv2.threshold(L, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

grad = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, np.ones((5,5),np.uint8))
_, grad_thresh = cv2.threshold(grad, 20, 255, cv2.THRESH_BINARY)
grad_thresh = cv2.morphologyEx(grad_thresh, cv2.MORPH_CLOSE, np.ones((7,7),np.uint8))

kernel_big = np.ones((25,25), np.uint8)
filled = cv2.morphologyEx(otsu, cv2.MORPH_CLOSE, kernel_big)
filled = cv2.morphologyEx(filled, cv2.MORPH_OPEN,  np.ones((10,10),np.uint8))
contours, _ = cv2.findContours(filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
contours = sorted(contours, key=cv2.contourArea, reverse=True)

final = img_rgb.copy()
detected = False
if contours:
    best = contours[0]
    area = cv2.contourArea(best)
    img_area = h * w
    if area > img_area * 0.02:
        detected = True
        x, y, bw, bh = cv2.boundingRect(best)
        overlay = img_rgb.copy()
        cv2.drawContours(overlay, [best], -1, (0,255,160), -1)
        final = cv2.addWeighted(img_rgb, 0.75, overlay, 0.25, 0)
        cv2.rectangle(final, (x,y), (x+bw,y+bh), (0,255,100), 5)
        cs = 40
        for px,py in [(x,y),(x+bw,y),(x,y+bh),(x+bw,y+bh)]:
            dx1 = cs if px==x else -cs
            dy1 = cs if py==y else -cs
            cv2.line(final,(px,py),(px+dx1,py),(0,255,100),4)
            cv2.line(final,(px,py),(px,py+dy1),(0,255,100),4)
        label = f'ACURA NSX TESPIT EDILDI  Alan: {area/img_area*100:.1f}%'
        (tw,th),_ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)
        cv2.rectangle(final,(x, y-th-20),(x+tw+10, y),(0,0,0),-1)
        cv2.putText(final, label, (x+5, y-8),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,255,100), 2, cv2.LINE_AA)

fig = plt.figure(figsize=(20,14), facecolor='#080808')
gs  = GridSpec(3, 3, figure=fig, hspace=0.35, wspace=0.05)

titles = [
    'Orijinal', 'Otsu Thresholding', 'Multi-Level (3 Seviye)',
    'Adaptive Gaussian', 'Sauvola Thresholding', 'Canny Edge + Dilation',
    'HSV Araç Maskesi', 'LAB Parlaklık Threshold',
    '✓ FINAL – Araç Tespiti'
]
images = [
    img_rgb, otsu, multi,
    adp_gauss, sauvola, canny_d,
    mask_car_hsv, lab_thresh,
    final
]
cmaps = [
    None,'gray','gray',
    'gray','gray','gray',
    'gray','gray',
    None
]

fig.suptitle('Acura NSX — İleri Seviye Thresholding & Araç Tespiti',
             fontsize=18, color='white', fontweight='bold', y=0.995)

for i, (ax_loc, title, image, cmap) in enumerate(zip(
        [fig.add_subplot(gs[i//3, i%3]) for i in range(9)],
        titles, images, cmaps)):
    if cmap:
        ax_loc.imshow(image, cmap=cmap)
    else:
        ax_loc.imshow(image)
    color = '#00ff88' if i == 8 else '#00cfff'
    fw    = 'bold' if i == 8 else 'normal'
    ax_loc.set_title(title, color=color, fontsize=10, fontweight=fw, pad=6)
    ax_loc.set_xticks([]); ax_loc.set_yticks([])
    ax_loc.set_facecolor('#111')
    for sp in ax_loc.spines.values():
        sp.set_edgecolor('#333' if i != 8 else '#00ff88')
        sp.set_linewidth(1.5 if i != 8 else 2.5)

plt.savefig(r'C:\Users\yasin.DESKTOP-2B5DG6R\Desktop\calisma\Thresholding\thresholds.jpg',
            dpi=130, bbox_inches='tight', facecolor='#080808')
print("Tamamlandı!")