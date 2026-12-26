"""讀取 TIFF 式相機原始檔的 EXIF，不解碼像素。"""

import struct

# 依 qc/raw_inventory.py 的 TIFF IFD 與 Canon ShotInfo 讀法，改用檔案偏移逐段讀取。
TYPE_SIZE = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 7: 1, 8: 2, 9: 4, 10: 8, 11: 4, 12: 8, 13: 4}
TYPE_FMT = {1: 'B', 3: 'H', 4: 'I', 8: 'h', 9: 'i', 11: 'f', 12: 'd', 13: 'I'}


class Tiff:
    def __init__(self, stream):
        self.stream = stream
        stream.seek(0, 2)
        self.size = stream.tell()
        header = self.read(0, 8)
        self.endian = {b'II': '<', b'MM': '>'}.get(header[:2])
        if self.endian is None or self.unpack('H', header[2:4]) not in {(42,), (85,)}:
            raise ValueError('相機標頭格式無法讀取，目前支援 TIFF 式 CR2、ARW、NEF 與 DNG。')
        self.first_ifd = self.unpack('I', header[4:8])[0]

    def read(self, offset, size):
        if offset < 0 or offset + size > self.size:
            raise ValueError('EXIF 標頭的資料偏移超出檔案大小。')
        self.stream.seek(offset)
        return self.stream.read(size)

    def unpack(self, fmt, data):
        return struct.unpack(self.endian + fmt, data)

    def ifd(self, offset):
        if not offset:
            return {}, 0
        count = self.unpack('H', self.read(offset, 2))[0]
        items = self.read(offset + 2, 12 * count + 4)
        tags = {}
        for pos in range(0, 12 * count, 12):
            key, typ, count = self.unpack('HHI', items[pos:pos + 8])
            tags[key] = (typ, count, items[pos + 8:pos + 12])
        return tags, self.unpack('I', items[-4:])[0]

    def get(self, tags, tag, *, array=False):
        if tag not in tags:
            return None
        typ, count, field = tags[tag]
        # 所需的數值都是短標籤。巨大的備註、縮圖或像素陣列不讀入記憶體。
        if typ not in TYPE_SIZE or not 0 < count <= 65536:
            return None
        size = TYPE_SIZE[typ] * count
        content = field[:size] if size <= 4 else self.read(self.unpack('I', field)[0], size)
        if typ == 2:
            return content.split(b'\0', 1)[0].decode('ascii', 'replace').strip() or None
        if typ in (5, 10):
            fmt = 'II' if typ == 5 else 'ii'
            pairs = struct.iter_unpack(self.endian + fmt, content)
            values = tuple(n / d if d else None for n, d in pairs)
        elif typ == 7:
            values = tuple(content)
        else:
            values = self.unpack(str(count) + TYPE_FMT[typ], content)
        return values if array or len(values) != 1 else values[0]

    def images(self):
        pending = [self.first_ifd]
        visited = set()
        while pending:
            offset = pending.pop()
            if not offset or offset in visited:
                continue
            visited.add(offset)
            tags, next_ifd = self.ifd(offset)
            yield tags
            pending.append(next_ifd)
            pending.extend(reversed(self.get(tags, 0x014A, array=True) or ()))


def cfa_pattern(tiff, raw, exif):
    colors = 'RGB'
    values = tiff.get(raw, 0x828E, array=True)
    if values is None:
        pattern = tiff.get(exif, 0xA302, array=True)
        values = pattern[4:] if pattern and len(pattern) == 8 else None
    else:
        planes = tiff.get(raw, 0xC616, array=True)
        if planes:
            values = tuple(planes[v] if v < len(planes) else -1 for v in values)
    if values and len(values) == 4 and all(0 <= v < len(colors) for v in values):
        return ''.join(colors[v] for v in values)
    return None


def read_exif(path):
    with path.open('rb') as stream:
        tiff = Tiff(stream)
        images = list(tiff.images())
        ifd0 = images[0]
        tags, _ = tiff.ifd(tiff.get(ifd0, 0x8769) or 0)

        def find(*keys):
            for table in (tags, ifd0):
                for key in keys:
                    result = tiff.get(table, key)
                    if result is not None:
                        return result
            return None

        model = find(0x0110)
        serial = find(0xA431, 0xC62F)
        temp = None
        if model and model.startswith('Canon') and 0x927C in tags:
            note, _ = tiff.ifd(tiff.unpack('I', tags[0x927C][2])[0])
            shot = tiff.get(note, 0x0004, array=True)
            if shot and len(shot) > 12 and 0 < shot[12] <= 255:
                temp = shot[12] - 128
            if serial is None:
                number = tiff.get(note, 0x000C)
                if isinstance(number, int):
                    serial = f'{number:012d}'

        extension = path.suffix.lower()
        if extension == '.cr2':
            # CR2 檔首第 12 位元組是原始影像 IFD 偏移，IFD0 是預覽影像。
            raw, _ = tiff.ifd(tiff.unpack('I', tiff.read(12, 4))[0])
        else:
            raw = next((image for image in images if 0x828E in image or 0xC61A in image), ifd0)
        stored_width = tiff.get(raw, 0x0100)
        stored_height = tiff.get(raw, 0x0101)
        width, height = stored_width, stored_height
        active = tiff.get(raw, 0xC68D, array=True)
        if extension == '.dng' and active and len(active) == 4:
            top, left, bottom, right = active
            width, height = right - left, bottom - top
        return dict(model=model, serial=str(serial) if serial is not None else None,
                    exposure_s=find(0x829A), iso=find(0x8827, 0x8833),
                    local_time=find(0x9003, 0x9004), camera_temp_c=temp,
                    focallen_mm=find(0x920A), width=width, height=height,
                    stored_width=stored_width, stored_height=stored_height,
                    black_level=tiff.get(raw, 0xC61A), white_level=tiff.get(raw, 0xC61D),
                    bayerpat=cfa_pattern(tiff, raw, tags))
