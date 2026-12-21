"""Stronger 'iPhone-style' edit. usage: edit2.py in.jpg out.jpg "x0,y0,x1,y1;..." """
import sys, cv2, numpy as np

src, dst, boxes = sys.argv[1], sys.argv[2], sys.argv[3]
boxes = [tuple(map(int, b.split(','))) for b in boxes.split(';')]
img = cv2.imread(src).astype(np.float32) / 255.0
h, w = img.shape[:2]

# --- 1. White balance: remove yellow/orange cast using mid-tone gray world (keep a hint of warmth)
lum = img.mean(2)
mid = (lum > 0.25) & (lum < 0.85)
m = img[mid].mean(0)
gain = m.mean() / m
gain = 1 + 0.42 * (gain - 1)
wb = np.clip((lum - 0.3) / 0.4, 0, 1)[..., None]  # correct brights, keep dark clothing true
img = np.clip(img * (1 + wb * (gain - 1)), 0, 1)

# --- 2. Face mask
faces = np.zeros((h, w), np.float32)
for x0, y0, x1, y1 in boxes:
    cv2.ellipse(faces, ((x0 + x1) // 2, (y0 + y1) // 2), ((x1 - x0) // 2 + 15, (y1 - y0) // 2 + 20), 0, 0, 360, 1, -1)
faces = cv2.GaussianBlur(faces, (0, 0), 14)

lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
L, A, B = cv2.split(lab)

# --- 3. Glare / shine removal on faces (bright low-saturation hotspots)
sat = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[..., 1]
base = cv2.GaussianBlur(lab, (0, 0), 16)
hot = np.clip((L - base[..., 0] - 3) / 10, 0, 1) * np.clip((0.5 - sat) / 0.3, 0, 1) * faces
hot = cv2.GaussianBlur(hot, (0, 0), 2.5)
L = L - hot * 0.7 * np.clip(L - base[..., 0], 0, None)
A = A + hot * 0.5 * (base[..., 1] - A)
B = B + hot * 0.5 * (base[..., 2] - B)
# neutralise blue/white light spill on faces
B = B + faces * np.clip(base[..., 2] - B, 0, 10) * 0.5

# --- 4. Tone curve: brighten mids, deep blacks, protected highlights, punchy S
x = L / 100
x = np.power(x, 0.9)                                   # lift exposure
x = np.where(x > 0.8, 0.8 + (x - 0.8) * 0.75, x)        # highlight roll-off
x = (x - 0.05) / 0.95                                   # deeper blacks
x = x + 0.06 * np.sin((x - 0.5) * 2 * np.pi) * -1 * 0   # placeholder
x = np.clip(x, 0, 1)
x = x + 0.10 * (x - x * x) * (2 * x - 1) * -1 * 0       # (kept neutral)
s_curve = 0.5 + (x - 0.5) * 1.15                        # contrast
x = np.clip(s_curve, 0, 1)
L = x * 100

# --- 5. Clarity (local contrast), less on faces to keep skin real
L8 = np.clip(L * 2.55, 0, 255).astype(np.uint8)
cl = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(L8).astype(np.float32) / 2.55
wgt = 0.45 * (1 - 0.65 * faces)
L = L * (1 - wgt) + cl * wgt

img = np.clip(cv2.cvtColor(cv2.merge([L, A, B]), cv2.COLOR_LAB2BGR), 0, 1)

# --- 6. Vibrance (more on muted colours, gentle on skin)
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
s = hsv[..., 1]
hsv[..., 1] = np.clip(s * (1 + 0.38 * (1 - s) * (1 - 0.55 * faces)), 0, 1)
img = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

# --- 7. iPhone-like grade: clean neutral whites, slightly cool shadows, warm skin
lum = img.mean(2, keepdims=True)
shadow = np.clip(1 - lum / 0.35, 0, 1)
pass  # no shadow cooling: keeps clothing colours true
img[..., 2] += 0.018 * faces; img[..., 1] += 0.006 * faces

# --- 8. Sharpen + soft vignette
blur = cv2.GaussianBlur(img, (0, 0), 1.3)
img = img + 0.6 * (img - blur)
yy, xx = np.mgrid[0:h, 0:w]
r = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2)
img *= (1 - 0.14 * np.clip(r - 0.55, 0, 1) ** 1.5)[..., None]

cv2.imwrite(dst, np.clip(img * 255 + 0.5, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 96])
