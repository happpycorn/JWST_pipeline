"""以標頭指向比對既有目標與內建星表。"""

import csv
import json
from math import asin, cos, isfinite, radians, sin, sqrt, degrees
from pathlib import Path
import re

from . import config, limits


def normalize_name(name):
    match = re.fullmatch(r'(M|NGC|IC|B(?:arnard)?|Sh\s*2\s*-\s*|Melotte|Collinder)\s*0*(\d+)([A-Za-z]?)',
                         name.strip(), re.IGNORECASE)
    if match:
        prefix, index, suffix = match.groups()
        prefix = {'m': 'M', 'ngc': 'NGC', 'ic': 'IC', 'melotte': 'Melotte',
                  'collinder': 'Collinder', 'b': 'B', 'barnard': 'B'}.get(prefix.lower(), 'Sh2-')
        return f'{prefix}{int(index)}{suffix.upper()}'
    name = name.strip()
    if not name or name in {'.', '..'} or any(char in name for char in '/\\\r\n\0'):
        raise ValueError('目標目錄名稱無效。')
    return name


def angular_distance_deg(ra1, dec1, ra2, dec2):
    delta_ra = radians(ra2 - ra1)
    delta_dec = radians(dec2 - dec1)
    a = sin(delta_dec / 2) ** 2 + cos(radians(dec1)) * cos(radians(dec2)) * sin(delta_ra / 2) ** 2
    return degrees(2 * asin(sqrt(min(1, max(0, a)))))


def read_entry(record):
    ra, dec = float(record['ra_deg']), float(record['dec_deg'])
    if not (0 <= ra < 360 and -90 <= dec <= 90):
        raise ValueError('請確認 J2000 十進位度與赤緯正負號。')
    size = float(record.get('size_arcmin') or 0)
    if not isfinite(size) or size < 0:
        raise ValueError('目標大小必須以非負的角分填寫。')
    aliases = record.get('aliases', [])
    if isinstance(aliases, str):
        aliases = aliases.split('|')
    if not isinstance(aliases, list) or any(not isinstance(alias, str) for alias in aliases):
        raise ValueError('目標別名應為字串清單或以 | 分隔的字串。')
    return dict(name=normalize_name(record['name']), aliases=aliases,
                ra_deg=ra, dec_deg=dec, size_arcmin=size)


def load_targets(targets=None, catalog=None):
    user_targets, builtins, errors = [], [], []
    target_path = Path(targets) if targets is not None else config.ROOT
    catalog_path = Path(catalog) if catalog is not None else config.CATALOG
    for path in sorted(target_path.glob('*/target.json')):
        if path.parent.name.casefold() in config.RESERVED_DIRS:
            continue
        try:
            record = json.loads(path.read_text(encoding='utf-8'))
            user_targets.append(read_entry(record))
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
            errors.append(f'請檢查目標設定的 J2000 座標、單位與欄位，讀取失敗：{path}（{exc}）。')
    with catalog_path.open(encoding='utf-8', newline='') as stream:
        for row in csv.DictReader(stream):
            builtins.append(read_entry(row))
    return user_targets, builtins, errors


def match_target(ra_deg, dec_deg, user_targets, catalog):
    if ra_deg is None or dec_deg is None:
        return None
    for source, entries in (('target.json', user_targets), ('catalog/targets.csv', catalog)):
        candidates = []
        for target in entries:
            distance = angular_distance_deg(ra_deg, dec_deg, target['ra_deg'], target['dec_deg'])
            radius = limits.TARGET_MATCH_DEG
            if source == 'catalog/targets.csv':
                radius = max(radius, target['size_arcmin'] / 120)
            if distance <= radius:
                candidates.append((distance, target['name'], target, radius))
        if candidates:
            distance, _, target, radius = min(candidates, key=lambda item: item[:2])
            return dict(target, source=source, distance_deg=distance, radius_deg=radius)
    return None


def field_targets(solution, catalog):
    """用 TAN 投影及解星矩陣檢查天體中心是否落在感光元件矩形內。"""
    ra, dec = solution['ra_deg'], solution['dec_deg']
    width, height = solution['width_px'], solution['height_px']
    a, b, c, d = solution['matrix_deg_px']
    x0, y0 = solution['reference_px']
    determinant = a * d - b * c
    sin0, cos0 = sin(radians(dec)), cos(radians(dec))
    matches = []
    for entry in catalog:
        dra = radians(entry['ra_deg'] - ra)
        dec1 = radians(entry['dec_deg'])
        cosine = sin0 * sin(dec1) + cos0 * cos(dec1) * cos(dra)
        if cosine <= 0:
            continue
        u = degrees(cos(dec1) * sin(dra) / cosine)
        v = degrees((cos0 * sin(dec1) - sin0 * cos(dec1) * cos(dra)) / cosine)
        x = x0 + (d * u - b * v) / determinant
        y = y0 + (a * v - c * u) / determinant
        if 0.5 <= x <= width + 0.5 and 0.5 <= y <= height + 0.5:
            matches.append(dict(entry, distance_deg=angular_distance_deg(ra, dec, entry['ra_deg'], entry['dec_deg'])))
    return sorted(matches, key=lambda entry: (entry['distance_deg'], entry['name']))
