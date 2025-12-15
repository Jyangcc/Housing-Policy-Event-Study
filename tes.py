from PIL import Image
import glob
for f in glob.glob('outputs/*.png'):
    img = Image.open(f)
    img.save(f, optimize=True, quality=70)
    print(f'壓縮: {f}')