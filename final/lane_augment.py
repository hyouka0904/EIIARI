"""Paired images share geometry and differ only in roadside appearance."""
import cv2
import numpy as np


def transform(image, target, rng):
    height, width = image.shape[:2]
    if rng.random() < .5:
        image = cv2.flip(image, 1)
        target = np.array([width - 1 - target[0], target[1]])
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), rng.uniform(-7, 7), 1)
    rotated = matrix @ np.append(target, 1)
    if np.all(rotated >= 0) and np.all(rotated < [width, height]):
        image = cv2.warpAffine(image, matrix, (width, height), borderMode=cv2.BORDER_REPLICATE)
        target = rotated
    image = np.clip(image * rng.uniform(.75, 1.25) + rng.uniform(-18, 18), 0, 255).astype('uint8')
    if rng.random() < .4:
        kernel = np.zeros((9, 9), np.float32)
        angle = rng.uniform(0, np.pi)
        offset = np.rint(4 * np.array([np.cos(angle), np.sin(angle)])).astype(int)
        cv2.line(kernel, tuple(4 - offset), tuple(4 + offset), 1)
        image = cv2.filter2D(image, -1, kernel / kernel.sum())
    return image, target


def change_sign(image, target, rng, hide=False):
    result = image.copy()
    h, w = image.shape[:2]
    size = max(6, int(min(w, h) * rng.uniform(.11, .23)))
    x = int(w * rng.uniform(.02, .14))
    if target[0] < w * .35 or (target[0] < w * .65 and rng.random() < .5):
        x = w - size - x
    y = int(h * rng.uniform(.12, .32))
    patch = result[y:y+size, x:x+size]
    if hide:
        # Hide a red roadside sign candidate without covering the target.
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        red = ((hsv[:,:,0] < 12) | (hsv[:,:,0] > 168)) & (hsv[:,:,1] > 90)
        _, _, stats, _ = cv2.connectedComponentsWithStats(red.astype('uint8'))
        for a, b, width, height, area in sorted(stats[1:], key=lambda row: -row[4]):
            if (area >= 24 and .45 <= width / height <= 2 and b + height < .6 * h
                    and (a + width < .36*w or a > .64*w)
                    and abs(a + width / 2 - target[0]) > width):
                region = result[b:b+height, a:a+width]
                region[:] = np.median(region, axis=(0, 1))
                return result
        patch[:] = np.median(patch, axis=(0, 1))
    else:
        patch[:] = 240
        mid = size // 2
        cv2.circle(patch, (mid, mid), int(size * .43), (15, 15, 210), -1)
        cv2.line(patch, (size//5, mid), (size*4//5, mid), (255, 255, 255), max(1, size//8))
    return result
