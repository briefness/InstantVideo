"""Materialize a signed local observation as a new, ordinary static image input."""
import base64
import hashlib
from io import BytesIO
from pathlib import Path

from PIL import Image

from pipeline.readiness import GenerationReadinessError


def observation_input(path, record):
    file = Path(path)
    if file.stat().st_size >= 30_000_000:
        raise GenerationReadinessError('静态观察超过图片通道容量')
    data = file.read_bytes()
    if hashlib.sha256(data).hexdigest() != record['image_sha256']:
        raise GenerationReadinessError('静态观察与登记像素不符')
    with Image.open(BytesIO(data)) as img:
        w, h = img.size
        if (img.format not in ('JPEG', 'PNG') or getattr(img, 'n_frames', 1) != 1
                or max(w, h) > 6000):
            raise GenerationReadinessError('观察须为单帧 JPEG/PNG 且符合图片尺寸限制')
        img.load()
        mime = Image.MIME[img.format]
        # Letterbox small or slender observations without changing their pixels.
        width = max(w, 300, (2*h+4)//5)
        height = max(h, 300, (2*w+4)//5)
        if (width, height) != (w, h):
            canvas = Image.new('RGB', (width, height), (127, 127, 127))
            canvas.paste(img.convert('RGB'), ((width-w)//2, (height-h)//2))
            buf = BytesIO()
            canvas.save(buf, format='PNG')
            data, mime = buf.getvalue(), 'image/png'
    if len(data) >= 30_000_000:
        raise GenerationReadinessError('编码后的静态观察超过图片通道容量')
    return ('data:'+mime+';base64,'+base64.b64encode(data).decode('ascii'),
            hashlib.sha256(data).hexdigest())
