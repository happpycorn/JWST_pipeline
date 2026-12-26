# -*- coding: utf-8 -*-
"""只用 numpy 讀寫 FITS 標頭與主要影像，沿用 restack/rs/fitsio.py。"""
import os

import numpy as np

BLOCK = 2880
DTYPES = {8: '>u1', 16: '>i2', 32: '>i4', -32: '>f4', -64: '>f8'}


def _value(raw):
    raw = raw.strip()
    if raw.startswith("'"):
        end = raw.find("'", 1)
        while end != -1 and raw[end + 1:end + 2] == "'":
            end = raw.find("'", end + 2)
        return raw[1:end].replace("''", "'").rstrip() if end != -1 else raw[1:]
    v = raw.split('/')[0].strip()
    if v in ('T', 'F'):
        return v == 'T'
    try:
        return int(v)
    except ValueError:
        try:
            return float(v.replace('D', 'E'))
        except ValueError:
            return v


def read_header(path):
    """回傳標頭欄位與像素資料的起始位元組位置。"""
    cards = {}
    with open(path, 'rb') as f:
        while True:
            block = f.read(BLOCK)
            if len(block) < BLOCK:
                raise ValueError('%s：FITS 標頭不完整' % path)
            for i in range(0, BLOCK, 80):
                card = block[i:i + 80].decode('ascii', 'replace')
                key = card[:8].strip()
                if key == 'END':
                    return cards, f.tell()
                if card[8:10] == '= ':
                    cards[key] = _value(card[10:])


def read_image(path):
    """回傳套用 BSCALE、BZERO 後的影像與標頭，影像軸順序為通道、高、寬。"""
    h, off = read_header(path)
    if h.get('BITPIX') not in DTYPES:
        raise ValueError('%s：無法讀取 BITPIX %r' % (path, h.get('BITPIX')))
    axes = h.get('NAXIS')
    if axes not in (2, 3):
        raise ValueError('%s：FITS 主要影像應有 2 或 3 個軸' % path)
    dims = [h.get('NAXIS%d' % i) for i in range(1, axes + 1)]
    if any(type(size) is not int or size <= 0 for size in dims):
        raise ValueError('%s：FITS 標頭的影像尺寸無效' % path)
    count = int(np.prod(dims))
    if os.stat(path).st_size < off + count * np.dtype(DTYPES[h['BITPIX']]).itemsize:
        raise ValueError('%s：實際像素資料比標頭宣告的短' % path)
    a = np.fromfile(path, dtype=DTYPES[h['BITPIX']], count=count, offset=off)
    if a.size != count:
        raise ValueError('%s：實際像素資料比標頭宣告的短' % path)
    a = a.reshape(dims[::-1]).astype(np.float32)
    if h.get('BSCALE', 1) != 1 or h.get('BZERO', 0) != 0:
        a = a * np.float32(h.get('BSCALE', 1)) + np.float32(h.get('BZERO', 0))
    return a, h


def _card(key, value, comment=''):
    if isinstance(value, bool):
        v = '%20s' % ('T' if value else 'F')
    elif isinstance(value, int):
        v = '%20d' % value
    elif isinstance(value, float):
        v = '%20s' % ('%.10G' % value)
    else:
        v = "'%-8s'" % str(value).replace("'", "''")
    card = '%-8s= %s' % (key, v) + (' / ' + comment if comment else '')
    return card[:80].ljust(80)


def write_image(path, a, cards=(), history=()):
    """寫入 BITPIX -32 的影像。可用 cards 帶入 ROWORDER 等標頭欄位。"""
    a = np.ascontiguousarray(a, dtype='>f4')
    dims = a.shape[::-1]
    head = [_card('SIMPLE', True), _card('BITPIX', -32), _card('NAXIS', len(dims))]
    head += [_card('NAXIS%d' % (i + 1), int(n)) for i, n in enumerate(dims)]
    head += [_card(k, v) for k, v in cards if k not in ('SIMPLE', 'BITPIX', 'NAXIS', 'NAXIS1', 'NAXIS2', 'NAXIS3',
                                                        'BZERO', 'BSCALE', 'EXTEND', 'END')]
    head += [('HISTORY ' + h)[:80].ljust(80) for h in history]
    head.append('END'.ljust(80))
    text = ''.join(head).encode('ascii', 'replace')
    text += b' ' * (-len(text) % BLOCK)
    data = a.tobytes()
    tmp = str(path) + '.part'
    with open(tmp, 'wb') as f:
        f.write(text)
        f.write(data)
        f.write(b'\0' * (-len(data) % BLOCK))
    os.replace(tmp, path)


def adu_scale(header):
    """Siril 浮點 FITS 儲存 ADU / 65535，整數 FITS 經 BZERO、BSCALE 換算後已是原始 ADU。"""
    return 65535.0 if header.get('BITPIX', 16) < 0 else 1.0
