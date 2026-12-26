"""相機、光學和濾鏡的登記值。"""

from math import atan, degrees

CAMERAS = {
    '6D': dict(model='Canon EOS 6D', serial='038023000045', width=5496, height=3670,
               pixel_um=6.54, bayerpat='RGGB', black=2047, white=16383, bits=14,
               extensions=('.cr2',), cooled=False),
    'A7IV': dict(model='ILCE-7M4', width=7028, height=4688, pixel_um=5.12,
                 bayerpat='RGGB', black=512, white=16383, bits=14,
                 extensions=('.arw',), cooled=False),
    'ATR2600C': dict(instrume=('ATR2600C', 'ToupTek ATR2600C'), width=6224, height=4168,
                     pixel_um=3.76, bayerpat='RGGB', roworder='TOP-DOWN', bits=16,
                     white=65535, cooled=True, pedestal_by_offset={10: 12, 50: 51, 3647: 3650}),
    # 讀自 DNG 標頭。儲存尺寸含右側遮罩，影像有效尺寸取 ActiveArea。
    # Cas 的 fit_pedestal.py 記錄 Siril 轉成 FITS 後列順序翻轉，第一列為 G R。
    'iPhone17': dict(model='iPhone 17', width=4032, height=3024, stored_width=4224,
                     stored_height=3024, black=528, white=4095, bits=16,
                     raw_bayerpat='BGGR', bayerpat='GRBG', extensions=('.dng',), cooled=False),
}

OPTICS = {
    'RedCat': dict(focallen_mm=249.3, source='解星實測'),
    'ZS73': dict(focallen_mm=431.6, source='解星實測', measured_6d_arcsec_px=3.126),
    'FL80s': dict(focallen_mm=480, source='標稱值，尚未實測'),
    'iPhone17-main': dict(focallen_mm=None, source='手機主鏡頭，尚未解星量測'),
}

FILTERS = {
    'none': dict(name='寬頻', type='broadband'),
    'triband': dict(name='Antlia Triband RGB Ultra（三峰）', type='triband'),
    'C1': dict(name='雙窄頻 Ha + OIII', type='dualband'),
}

RIGS = {
    'RedCat+6D': dict(camera='6D', optics='RedCat'),
    'ZS73+6D': dict(camera='6D', optics='ZS73'),
    'FL80s+6D': dict(camera='6D', optics='FL80s'),
    'RedCat+A7IV': dict(camera='A7IV', optics='RedCat'),
    'RedCat+2600': dict(camera='ATR2600C', optics='RedCat'),
    'ZS73+2600': dict(camera='ATR2600C', optics='ZS73'),
    'iPhone17': dict(camera='iPhone17', optics='iPhone17-main'),
}

for rig in RIGS.values():
    focal = OPTICS[rig['optics']]['focallen_mm']
    pixel = CAMERAS[rig['camera']].get('pixel_um')
    rig['native_scale_arcsec_px'] = degrees(atan(pixel / (1000 * focal))) * 3600 if pixel and focal else None

# 原始 16 位元 ADU。來自任務指定的表外 OFFSET 底值估計式。
PEDESTAL_OFFSET_ADU = 2

# 替代解星的初始指向為 J2000 十進位度。天鵝座兩個構圖取自 Cygnus_261009/README.md。
COMMON_POINTINGS = {
    'RedCat+6D': ('M31', (313.25, 46 + 55 / 60), (314, 47 + 57 / 60), 'M42', 'M45'),
    'RedCat+2600': ('M31', 'M33', 'NGC7000'),
    'ZS73+2600': ('M33', 'NGC1499', 'NGC2264', 'M31'),
}
