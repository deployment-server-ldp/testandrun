"""Remove cyan/teal lens-flare dots (brighter than surroundings). usage: deflare.py in out [ymin]"""
import sys, cv2, numpy as np
a = cv2.imread(sys.argv[1]); ymin = int(sys.argv[3]) if len(sys.argv) > 3 else 0
hsv = cv2.cvtColor(a, cv2.COLOR_BGR2HSV)
H, S, V = [hsv[..., i].astype(int) for i in range(3)]
bgV = cv2.medianBlur(hsv[..., 2], 31).astype(int)
m = ((H > 75) & (H < 110) & (S > 60) & (V - bgV > 12)).astype(np.uint8)
m[:ymin] = 0
n, l, st, cen = cv2.connectedComponentsWithStats(m)
keep = np.zeros_like(m)
for i in range(1, n):
    x, y, w, h, area = st[i]
    if 40 <= area <= 1500 and 0.5 < w / h < 2 and area / (w * h) > 0.4:
        keep[l == i] = 255; print('flare at', cen[i].astype(int), 'area', area)
keep = cv2.dilate(keep, np.ones((11, 11), np.uint8))
out = cv2.inpaint(a, keep, 9, cv2.INPAINT_TELEA)
cv2.imwrite(sys.argv[2], out, [cv2.IMWRITE_JPEG_QUALITY, 98])
