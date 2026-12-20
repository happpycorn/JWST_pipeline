"""Transfer low frequency V2 colour to Simple light, preserving the V4 star layer."""
import argparse
from pathlib import Path

import cv2 as cv
import n159_simple as base
import numpy as np
import tifffile
from astropy.io import fits
from PIL import Image, ImageDraw, ImageFont

LIN = 'N159_Simple_V2_linear_RGB.fits'
SL = 'SL_Simple_V2_stretched.fits'
FINAL = 'N159_Simple_V2'


def reduced(p):
    _, h, w = p.shape
    return np.stack([cv.resize(v.astype('f'), (w//8, h//8), interpolation=cv.INTER_AREA)
                     for v in p])


def save(path, data, hdr, stretched):
    hdr = hdr.copy()
    for key in ('HISTORY','CHECKSUM','DATASUM'):
        hdr.remove(key,remove_all=True,ignore_missing=True)
    hdr['LAYER'] = path.stem
    hdr['STRETCH'] = 'APPLIED' if stretched else 'NONE'
    hdr['COLORSPC'] = 'RGB'
    hdr['HISTORY'] = 'JWST 5114 N159. Artistic RGB, not for photometry.'
    hdr['HISTORY'] = 'Y from 32 Simple. Colour ratios from 30 SL (V2, stretched).'
    hdr['HISTORY'] = 'No regional masks. See n159_simple_v2.py for parameters.'
    if not stretched:
        hdr['HISTORY'] = 'Pre-stretch Simple luminance with display-derived colours.'
    else:
        hdr['HISTORY'] = 'Same display luminance as Simple. View as sRGB.'
    hdus = fits.HDUList([fits.PrimaryHDU(data, header=hdr)])
    if stretched:
        hdus.append(fits.ImageHDU(np.frombuffer(base.profile(), 'u1').copy(), name='ICCProfile'))
    part = path.with_suffix('.part')
    hdus.writeto(part, checksum=True, overwrite=True)
    part.replace(path)
    print(path, flush=True)


def build(src, out):
    colour = fits.getdata(src/'SL.fits', memmap=True)
    orig, hdr = fits.getdata(src/base.SL, memmap=True, header=True)
    light = fits.getdata(src/base.LIGHT, memmap=True)
    h,w = light.shape
    assert orig.shape == colour.shape == (3,h,w)
    low = reduced(colour)
    del colour
    # Keep only relative colour. Project it onto the same luma plane as Simple.
    ratio = low/np.maximum(base.lum(low), 1e-6) - 1
    diff = np.stack([base.blur(p,54/8) for p in ratio])*1.03
    diff -= base.lum(diff)
    hi = base.expand(diff.transpose(1,2,0),w,h).transpose(2,0,1)
    buf = np.empty((3,h,w),dtype='>f4')
    for stretched in [True,False]:
        peak = 0.
        for j in base.rows(h):
            y = base.lum(orig[:,j].astype('f')) if stretched else light[j].astype('f')
            d = hi[:,j]
            factor = np.maximum(y,0) / np.maximum(1,-d.min(axis=0)/.995)
            if stretched:
                factor = np.minimum(factor, .999*(1-y)/np.maximum(d.max(axis=0),1e-6))
            v = y + factor*d
            assert np.isfinite(v).all()
            peak = max(peak,float(np.max(np.abs(base.lum(v)-y))))
            buf[:,j] = v
        print('Maximum L error',peak, flush=True)
        save(out/(SL if stretched else LIN),buf,hdr,stretched)


def render(src, out):
    sky = fits.getdata(out/SL, memmap=True)
    stars = fits.getdata(src/base.STARS, memmap=True)
    assert sky.shape==stars.shape
    _,h,w = sky.shape
    canvas = np.empty((h,w,3), 'uint16')
    for j in base.rows(h):
        v = sky[:,j].astype('f')
        v += (1-v)*base.star_display(stars[:,j].astype('f')*1e6)
        canvas[h-j.stop:h-j.start] = v[:,::-1].transpose(1,2,0)*65535+.5
    tifffile.imwrite(out/(FINAL+'.tif'), canvas, photometric='rgb',
                     iccprofile=base.profile(), metadata=None,
                     description='N159 JWST 5114 | Simple Y + V2 colour + V4 | sRGB')
    for width,name in [(w,FINAL),(1560,'Preview')]:
        pic = canvas if width==w else cv.resize(canvas,(width,round(h*width/w)),interpolation=cv.INTER_AREA)
        Image.fromarray(np.uint8(pic >> 8)).save(out/(name+'.jpg'),quality=97,
                                                subsampling=0,icc_profile=base.profile())
    print('Rendered',flush=True)


def compare(src,out):
    names=['Simple', 'Simple + V2', 'V2']
    font = ImageFont.truetype('DejaVuSans.ttf', 23)
    w=540
    def sheet(height):
        board=Image.new('RGB',(3*(w+10)+10,height+66),'#0d1118')
        for i,n in enumerate(names):
            ImageDraw.Draw(board).text((12+i*(w+10),28),n,anchor='lm',font=font,
                                       fill='#ffcc92' if i==1 else 'white')
        return board
    def place(board,i,img,h,top=0):
        small=cv.resize(img,(w,h),interpolation=cv.INTER_AREA)
        if small.dtype != np.uint8:
            small=np.uint8(255*np.clip(small,0,1)+.5)
        board.paste(Image.fromarray(small),(10+i*(w+10),top+56))
    def jpg(board,name):
        board.save(out/(name+'.jpg'),quality=98,subsampling=0,icc_profile=base.profile())
    detail=sheet(2*324+10)
    logs=[]
    for i,path in enumerate([src/base.SL,out/SL,src/'SL.fits']):
        data=fits.getdata(path,memmap=True)[:,::-1]
        for k,(x,y,z) in enumerate([(1050,1510,7),(6730,3950,2)]):
            q=data[:,y:y+324*z,x:x+w*z].astype('f')
            place(detail,i,q.transpose(1,2,0),324,k*334)
            if k==0:
                rb=(q[0]-q[2])/np.maximum(base.lum(q),.01)
                logs.append(f'{names[i]}  RB24={float((rb-base.blur(rb,24)).std()):.6f}')
    jpg(detail,'Details')
    (out/'regions.txt').write_text('\n'.join(logs)+'\n')
    full=sheet(603)
    for i,path in enumerate([src/'N159_Simple.jpg',out/(FINAL+'.jpg'),src/'V2.jpg']):
        image=cv.imread(str(path),cv.IMREAD_REDUCED_COLOR_4)
        place(full,i,image[:,:,::-1],603)
    jpg(full,'Compare')


def verify(src,out):
    messages=[]
    for name in (SL, LIN):
        with fits.open(out/name, memmap=True) as f:
            for hdu in f:
                assert hdu.verify_checksum()==hdu.verify_datasum()==1
            data=f[0].data
            assert data.shape==(3,11616,10400) and data.dtype==np.dtype('>f4')
            ref=fits.getdata(src/(base.SL if name==SL else base.LIGHT),memmap=True)
            err,lo,hi,green=0.,1.,0.,0.
            for j in base.rows(data.shape[1]):
                y=base.lum(ref[:,j].astype('f')) if name==SL else ref[j].astype('f')
                r,g,b=p=data[:,j].astype('f')
                assert np.isfinite(p).all()
                err=max(err,float(np.abs(base.lum(p)-y).max()))
                lo=min(lo,float(p.min()))
                hi=max(hi,float(p.max()))
                green=max(green,float((g-np.maximum(r,b)).max()))
            assert err < (3e-7 if name==SL else 1e-9)
            if name==SL:
                assert lo>0 and hi<1
            msg=f'{name}  FITS OK  max |Y - Simple Y|={err:.4g}  range=[{lo:.7g},{hi:.7g}]  max green excess={green:.6g}'
            messages.append(msg)
            print(msg,flush=True)
    with tifffile.TiffFile(out/(FINAL+'.tif')) as f:
        assert f.pages[0].shape==(11616,10400,3) and f.pages[0].dtype=='uint16'
        assert 34675 in f.pages[0].tags
    (out/'validation.txt').write_text('\n'.join(messages)+'\nTIFF dimensions, depth, ICC OK\n')


if __name__=='__main__':
    import tempfile
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('proposal',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    root,out=args.proposal.resolve(),args.output
    out.mkdir(parents=True,exist_ok=False)
    with tempfile.TemporaryDirectory() as t:
        src=Path(t)
        for folder,files in [('30_N159_linear_Q',['SL.fits','V2.jpg']),
                             ('32_N159_simple',[base.SL,base.LIGHT,'N159_Simple.jpg']),
                             ('28_N159_linear_L',[base.STARS])]:
            for name in files:
                (src/name).symlink_to(root/folder/name)
        build(src,out)
        render(src,out)
        compare(src,out)
        verify(src,out)
