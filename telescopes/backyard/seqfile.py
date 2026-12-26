# -*- coding: utf-8 -*-
"""沿用 restack 的 Siril 序列讀取與穩健統計。"""
import math
import re

S_RE = re.compile(r"^S\s+'(.*?)'\s+(-?\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(-?\d+)\s+(\d+)")


def parse_seq(path):
    """讀取影像旗標、登錄數值與 0 起算的參考幀位置。"""
    info = dict(name='', beg=1, nb=0, sel=0, fixed_len=0, ref=-1, version=0)
    imgs, layers = [], {}
    with open(path, errors='replace') as f:
        for line in f:
            if line.startswith('S '):
                m = S_RE.match(line)
                if m:
                    info.update(name=m.group(1), beg=int(m.group(2)), nb=int(m.group(3)), sel=int(m.group(4)),
                                fixed_len=int(m.group(5)), ref=int(m.group(6)), version=int(m.group(7)))
            elif line.startswith('I '):
                t = line.split()
                imgs.append((int(t[1]), int(t[2]) if len(t) > 2 else 1))
            elif line.startswith('R') and len(line) > 1 and line[1].isdigit():
                t = line.split()
                layer = int(t[0][1:])
                try:
                    vals = dict(fwhm=float(t[1]), wfwhm=float(t[2]), roundness=float(t[3]), quality=float(t[4]),
                                bg=float(t[5]), nstars=int(float(t[6])), H=[float(v) for v in t[8:17]])
                except (ValueError, IndexError):
                    vals = dict(fwhm=0.0, wfwhm=0.0, roundness=0.0, quality=0.0, bg=0.0, nstars=0, H=[0.0] * 9)
                layers.setdefault(layer, []).append(vals)
    layer = max(layers, key=lambda k: (sum(1 for v in layers[k] if v['fwhm'] > 0), -k)) if layers else -1
    rows = layers.get(layer, [])
    frames = []
    for i, (filenum, incl) in enumerate(imgs):
        v = rows[i] if i < len(rows) else None
        ok = bool(v and v['fwhm'] > 0)
        rot = math.degrees(math.atan2(v['H'][3], v['H'][0])) if ok and len(v['H']) >= 4 and (v['H'][0] or v['H'][3]) else float('nan')
        frames.append(dict(pos=i, filenum=filenum, incl=incl, reg=ok,
                           fwhm=v['fwhm'] if ok else float('nan'), wfwhm=v['wfwhm'] if ok else float('nan'),
                           roundness=v['roundness'] if ok else float('nan'), quality=v['quality'] if ok else float('nan'),
                           bg=v['bg'] if ok else float('nan'), nstars=v['nstars'] if v else 0, rot_deg=rot))
    info.update(layer=layer, frames=frames)
    return info


def robust(values):
    """回傳中位數與 1.4826 倍的中位絕對偏差，略過 NaN。"""
    xs = sorted(v for v in values if v == v)
    if not xs:
        return float('nan'), float('nan')
    n = len(xs)
    med = xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])
    dev = sorted(abs(v - med) for v in xs)
    mad = dev[n // 2] if n % 2 else 0.5 * (dev[n // 2 - 1] + dev[n // 2])
    return med, 1.4826 * mad


def ranges(positions):
    """[3, 4, 5, 9] -> [(3, 5), (9, 9)]"""
    out = []
    for p in sorted(set(positions)):
        if out and p == out[-1][1] + 1:
            out[-1] = (out[-1][0], p)
        else:
            out.append((p, p))
    return out
