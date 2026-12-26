"""統一 FITS 與相機原始檔的標頭欄位。"""

from datetime import datetime, timezone
from math import isfinite
from pathlib import Path

from .exif import read_exif
from .fitsio import read_header

FITS_EXTENSIONS = {'.fit', '.fits', '.fts'}
RAW_EXTENSIONS = {'.cr2', '.cr3', '.arw', '.nef', '.dng'}
FIELDS = ('kind_header', 'exposure_s', 'gain', 'iso', 'offset', 'xbinning', 'ccd_temp_c',
          'set_temp_c', 'date_obs_utc', 'local_time', 'instrume', 'model', 'serial',
          'focallen_mm', 'ra_deg', 'dec_deg', 'filter', 'width', 'height', 'bayerpat', 'roworder')


def number(value):
    if isinstance(value, (str, int, float)) and not isinstance(value, bool):
        try:
            result = float(value)
        except ValueError:
            return None
        if isfinite(result):
            return int(result) if result.is_integer() else result
    return None


def parse_time(value, *, fits):
    if not isinstance(value, str):
        return None
    try:
        if fits:
            parsed = datetime.fromisoformat(value)
            return parsed.astimezone(timezone.utc) if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
        return datetime.strptime(value, '%Y:%m:%d %H:%M:%S')
    except (ValueError, OverflowError):
        return None


def read_meta(path, *, header=None):
    path = Path(path)
    result = dict.fromkeys(FIELDS)
    if path.suffix.lower() in RAW_EXTENSIONS:
        result.update(read_exif(path))
        original = result['local_time']
        capture = parse_time(original, fits=False)
        result['local_time'] = capture.isoformat() if capture else None
        result['time_label'] = original
        return result

    if header is None:
        header, _ = read_header(path)
    text_keys = dict(kind_header='IMAGETYP', instrume='INSTRUME', model='CAMMODEL',
                     serial='SERIAL', filter='FILTER', bayerpat='BAYERPAT', roworder='ROWORDER')
    for field, keyword in text_keys.items():
        value = header.get(keyword)
        if isinstance(value, str):
            result[field] = value.strip() or None
    number_keys = dict(gain='GAIN', iso='ISOSPEED', offset='OFFSET', xbinning='XBINNING',
                       ccd_temp_c='CCD-TEMP', set_temp_c='SET-TEMP', focallen_mm='FOCALLEN',
                       ra_deg='RA', dec_deg='DEC', width='NAXIS1', height='NAXIS2')
    for field, keyword in number_keys.items():
        result[field] = number(header.get(keyword))
    result['exposure_s'] = number(header.get('EXPTIME', header.get('EXPOSURE')))
    result['iso'] = number(header.get('ISOSPEED', header.get('ISO')))
    original = header.get('DATE-OBS')
    capture = parse_time(original, fits=True)
    result['date_obs_utc'] = capture.isoformat() if capture else None
    result['time_label'] = original
    result['coord_error'] = None
    equinox = header.get('EQUINOX')
    system = header.get('RADESYS', header.get('RADECSYS'))
    if ((equinox is not None and number(equinox) != 2000) or
            (system is not None and str(system).upper() not in {'ICRS', 'FK5'})):
        result['coord_error'] = '標頭的赤道座標系統或分點與 J2000 不相容'
    ra, dec = result['ra_deg'], result['dec_deg']
    if (('RA' in header and (ra is None or not 0 <= ra < 360)) or
            ('DEC' in header and (dec is None or not -90 <= dec <= 90))):
        result['coord_error'] = '標頭 RA/DEC 的單位或正負號可能有誤，應為 J2000 十進位度'
    if result['coord_error']:
        result['coordinate_header'] = {key: header[key] for key in ('RA', 'DEC', 'EQUINOX', 'RADESYS', 'RADECSYS')
                                       if key in header}
        result['ra_deg'] = result['dec_deg'] = None
    return result
