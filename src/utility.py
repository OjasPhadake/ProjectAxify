from math import isqrt
from PIL import Image


# Pixel value constants used in the code
BLACK = False
WHITE = True
INF = 1 << 31


# Function to fill the open disk of squared radius D2 around (x0, y0) with a value
# D2 is the squared distance to the nearest background pixel, so only pixels strictly closer are filled
def fill_disk(pixels, x0, y0, D2, value):
    n = len(pixels)
    m = len(pixels[0])
    if D2 <= 0:
        return
    d = isqrt(D2 - 1)
    for x in range(max(0, x0 - d), min(n, x0 + d + 1)):
        half = isqrt(D2 - 1 - (x - x0) ** 2)
        l = max(0, y0 - half)
        r = min(m, y0 + half + 1)
        pixels[x][l:r] = [value] * (r - l)


# Function to save an image from pixels
def save_image(pixels, mode, path):
    n = len(pixels)
    m = len(pixels[0])
    data = []
    for i in range(n):
        for j in range(m):
            data.append(pixels[i][j])
    im = Image.new(mode=mode, size=(m, n))
    im.putdata(data)
    im.save(path)