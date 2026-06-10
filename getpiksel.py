import cv2

img = cv2.imread('dataset/preprocess/data_after/001_001_aft.JPG')

roi = cv2.selectROI(img, fromCenter=False)

x, y, w, h = roi

print(roi)
print(f'x: {x}, y: {y}, w: {w}, h: {h}')
