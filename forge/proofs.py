"""Contact sheets of finished renders. These never feed back into the renderer."""

from pathlib import Path

from PIL import Image


def contact(images, dest, columns=3, gap=4):
    """Pack equally sized RGB frames without resampling or changing composition."""
    if not images or type(columns) is not int or columns < 1:
        raise ValueError("Expected images and a positive number of columns")
    columns = min(len(images), columns)
    rows = (len(images) + columns - 1) // columns
    w, h = images[0].size
    if any(image.size != (w, h) for image in images):
        raise ValueError("Matching image sizes are required for a contact sheet")
    width, height = gap + columns * (w + gap), gap + rows * (h + gap)
    if width * height > 90_000_000:
        raise ValueError("Use smaller frames, up to 90 MP per sheet")
    sheet = Image.new("RGB", (width, height), "#2b201e")
    for index, im in enumerate(images):
        sheet.paste(im, (gap + (w + gap) * (index % columns), gap + (h + gap) * (index // columns)))
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(dest)
    return str(dest)
