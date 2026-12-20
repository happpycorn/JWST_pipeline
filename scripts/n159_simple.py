"""LRGB for the registered N159 working layers. All array processing is bottom up."""
import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import tifffile
from astropy.io import fits
from PIL import Image, ImageCms

cv.setNumThreads(5)
BANDS = ("F300M", "F335M", "F360M")
RGB = "N159_Nebula_RGB.fits"
STARS = "N159_Stars_V4_RGB.fits"
LINEAR = "N159_Simple_linear_RGB.fits"
LIGHT = "L_linear.fits"
SL = "SL_Simple_stretched.fits"


def rows(h):
    for i in range(0, h, 256):
        yield slice(i, min(h, i+256))


def lum(p):
    return .39*p[0] + .43*p[1] + .18*p[2]


def blur(v, sigma):
    return cv.GaussianBlur(v, (0, 0), sigma)


def expand(v, w, h):
    return cv.resize(v, (w, h), interpolation=cv.INTER_CUBIC)


def base(src, tmp):
    rgb = fits.getdata(src/RGB, memmap=True)
    _, h, w = rgb.shape
    assert h % 8 == w % 8 == 0
    y = np.empty((h, w), 'f')
    reduced = np.empty((3, h//8, w//8), 'f')
    for j in rows(h):
        p = rgb[:, j].astype('f') * 1e5
        y[j] = lum(p)
        for k in range(3):
            reduced[k, j.start//8:j.stop//8] = cv.resize(
                p[k], (w//8, (j.stop-j.start)//8), interpolation=cv.INTER_AREA)
    np.save(tmp/'colour', reduced)
    del rgb
    print("RGB read", flush=True)

    # A single luminance pass. Combine measured fine structure with a broad
    # unsharp mask. The 24-pixel overlap is discarded on both sides.
    native = [fits.getdata(src/(b+'_Starless.fits'), memmap=True) for b in BANDS]
    assert all(v.shape == y.shape for v in native)
    y = blur(y, 1.3)
    logy = np.arcsinh(y/.42)
    low = cv.resize(logy, (w//8, h//8), interpolation=cv.INTER_AREA)
    contrast = blur(logy, 3.5) - expand(blur(low, 12), w, h)
    del logy
    for j in rows(h):
        start = max(j.start-24, 0)
        slab = slice(start, j.stop+24)
        inner = slice(j.start-start, j.stop-start)
        fine = sum(np.arcsinh(v[slab].astype('f') * scale)
                   for v, scale in zip(native, (2e5, 6e4, 1e5))) / 3
        detail = (blur(fine, .85) - blur(fine, 4))[inner]
        gain = .08*np.tanh(detail/.085) + .40*np.tanh(contrast[j])
        y[j] *= np.exp(gain)
    np.save(tmp/'luminance', y)
    print("L ready", flush=True)


def chroma(p, sigma=72, saturation=1.15):
    # Normalized colour differences. One global blur, in eighth-size pixels.
    r, g, b = p
    norm = np.hypot(lum(p), .065)
    x = blur((r-b)/norm, sigma/8)
    e = blur((g-.5*(r+b))/norm, sigma/8)
    x += np.maximum(e-.2*np.abs(x), 0)
    e = np.minimum(e, .185*np.abs(x))
    m = -.105*x - .43*e
    diff = np.stack([m+.5*x, m+e, m-.5*x]) * saturation
    return diff / np.maximum(1, -diff.min(axis=0)/.94)


def tone(y):
    # Approximate the global brightness percentiles of V2 with a single curve.
    a = np.arcsinh(3.015*y)
    return .03444 + .22726*a/(1+.11425*a)


def display(y, diff):
    val = tone(y)
    amp = np.minimum(val*(1-.95*val**2), (1-val)/np.maximum(diff.max(axis=0), .001))
    return val + amp*diff


def profile():
    return ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()


def write_fits(path, data, hdr):
    h = hdr.copy()
    for k in ['CHECKSUM','DATASUM','HISTORY','COLORSPC']:
        h.remove(k, remove_all=True, ignore_missing=True)
    h['LAYER'] = path.stem
    if data.ndim == 3:
        h['COLORSPC'] = 'RGB'
    h['HISTORY'] = 'N159 5114. Relative image values. Not for photometry.'
    h['HISTORY'] = '27 starless RGB plus F300M, F335M, F360M fine structure.'
    h['HISTORY'] = 'One detail pass, no regional correction in this stage.'
    if data.ndim == 3:
        h['HISTORY'] = 'LRGB, normalized chroma smoothed at sigma 72 px.'
    if path.name == SL:
        h['STRETCH'] = 'APPLIED'
        h['HISTORY'] = 'Single global asinh-based luminance curve, sRGB display.'
    else:
        h['STRETCH'] = 'NONE'
        h['HISTORY'] = 'Enhanced pre-stretch working data. Negative values kept.'
    hdus = fits.HDUList([fits.PrimaryHDU(data, header=h)])
    if path.name == SL:
        hdus.append(fits.ImageHDU(np.frombuffer(profile(), 'u1').copy(), name='ICCProfile'))
    part = path.with_suffix('.part')
    hdus.writeto(part, checksum=True, overwrite=True)
    part.replace(path)
    print(path.name, flush=True)


def layers(src, tmp, out):
    y = np.load(tmp/'luminance.npy', mmap_mode='r')
    h, w = y.shape
    header = fits.getheader(src/RGB)
    write_fits(out/LIGHT, (y*1e-5).astype('>f4'), header)
    ratios = chroma(np.load(tmp/'colour.npy'))
    diff = expand(ratios.transpose(1,2,0), w, h).transpose(2,0,1)
    target = np.empty((3,h,w), dtype='>f4')
    for j in rows(h):
        target[:,j] = (y[j] + np.maximum(y[j], 0)*diff[:,j])*1e-5
    write_fits(out/LINEAR, target, header)
    for j in rows(h):
        target[:,j] = display(y[j], diff[:,j])
    write_fits(out/SL, target, header)


def star_display(p):
    light = (p[0]+12*p[1])/13
    star = np.clip(np.arcsinh(light/15)/5, 0, 1)
    fac = (1-star**2)/np.maximum(light, 1e-6)
    return np.clip(star*(1+(p-light)*fac), 0, 1)


def render(src, out):
    sky = fits.getdata(out/SL, memmap=True)
    stars = fits.getdata(src/STARS, memmap=True)
    assert sky.shape == stars.shape
    _, h, w = sky.shape
    canvas = np.empty((h,w,3), 'uint16')
    for j in rows(h):
        v = sky[:,j].astype('f')
        v += (1-v)*star_display(stars[:,j].astype('f')*1e6)
        canvas[h-j.stop:h-j.start] = (v[:,::-1].transpose(1,2,0)*65535+.5)
    tifffile.imwrite(out/'N159_Simple.tif', canvas, photometric='rgb',
                     iccprofile=profile(), metadata=None,
                     description='N159 JWST 5114 | Simple LRGB + V4 | sRGB')
    print('TIFF', flush=True)
    for width, name in [(w, 'N159_Simple'), (1560, 'Preview')]:
        size = (width, round(width*h/w))
        img = canvas if width == w else cv.resize(canvas, size, interpolation=cv.INTER_AREA)
        Image.fromarray(np.uint8(img >> 8)).save(out/(name+'.jpg'), quality=97,
                                                subsampling=0, icc_profile=profile())
    print('JPEG', flush=True)


def comparison(ref, out):
    from PIL import ImageDraw, ImageFont
    face = Path('/mnt/c/Windows/Fonts/msjhbd.ttc')
    font = ImageFont.truetype(str(face) if face.exists() else 'DejaVuSans.ttf', 23)
    original = fits.getdata(ref/'SL.fits', memmap=True)[:,::-1]
    simple = fits.getdata(out/SL, memmap=True)[:,::-1]
    w, h = 720, 392
    regions = [('紅藍交界',1050,1510,5), ('亮核',6976,4064,1), ('暗部',800,9504,1)]
    board = Image.new('RGB', (w*2+36, 3*(h+56)+12), '#10141a')
    draw = ImageDraw.Draw(board)
    logs = []
    for i, (title,x,y,z) in enumerate(regions):
        for k, (label,data) in enumerate([('V2',original),('Simple',simple)]):
            p = data[:,y:y+h*z,x:x+w*z].astype('f')
            l = lum(p)
            metric = np.median(np.abs(l-blur(l,2)))
            contrast = (l-blur(l,12)).std()
            p10,p90 = np.percentile(l,[10,90])
            c = (p[0]-p[2])/np.maximum(l,.01)
            rms = (c-blur(c,24)).std()
            logs.append(f'{title} x={x} y={y} {w*z}x{h*z}   {label}   '
                        f'D2={metric:.6f}  RMS12={contrast:.6f}  P90-P10={p90-p10:.5f}  RB24={rms:.6f}')
            a = cv.resize(p.transpose(1,2,0),(w,h),interpolation=cv.INTER_AREA)
            dx,dy = 12+(w+12)*k, i*(h+56)
            text = f'{label}    {title}    {100//z}%' if face.exists() else f'{label}    {100//z}%'
            draw.text((dx,dy+28), text, anchor='lm', fill='#f3f5f7', font=font)
            board.paste(Image.fromarray(np.uint8(np.clip(a,0,1)*255+.5)),(dx,dy+56))
    board.save(out/'SL_compare.jpg', quality=98, subsampling=0, icc_profile=profile())
    board.crop((0,0,board.width,h+56)).save(out/'Transition.jpg', quality=98,subsampling=0,icc_profile=profile())
    (out/'regions.txt').write_text('\n'.join(logs)+'\n', encoding='utf-8')
    final = tifffile.memmap(out/'N159_Simple.tif',mode='r')
    old = cv.imread(str(ref/'V2.jpg'))
    assert old.shape == final.shape
    full = Image.new('RGB',(1476,876),'#10141a')
    for k, (label, v) in enumerate([('V2',old),('Simple + V4',final)]):
        mini = cv.resize(v, (720,804),interpolation=cv.INTER_AREA)
        im = (mini >> 8).astype('u1') if k else mini[:,:,::-1]
        dx = 12+732*k
        ImageDraw.Draw(full).text((dx,30),label,font=font,fill='white',anchor='lm')
        full.paste(Image.fromarray(im),(dx,60))
    full.save(out/'Compare.jpg',quality=98,subsampling=0,icc_profile=profile())


if __name__ == '__main__':
    import tempfile
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('proposal',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    root = args.proposal
    args.output.mkdir(parents=True,exist_ok=False)
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        src = root/'27_N159_linear'
        for path in [src/RGB, root/'28_N159_linear_L'/STARS,
                     *[src/'Detail_inputs'/(b+'_Starless.fits') for b in BANDS]]:
            (tmp/path.name).symlink_to(path.resolve())
        base(tmp,tmp)
        layers(tmp,tmp,args.output)
        render(tmp,args.output)
    comparison(root/'30_N159_linear_Q',args.output)
