"""Theoretical JWST PSFs. Run this file with stpsf_env, whose NumPy is older than jwst_env's.

  STPSF_PATH=<config.STPSF_DATA> stpsf_env/bin/python Toolkit/stpsf_models.py stamp --help
  STPSF_PATH=<config.STPSF_DATA> stpsf_env/bin/python Toolkit/stpsf_models.py pupils --help

`stamp` averages detectors into one kernel on the pixel scale of a mosaic, for
deconvolution. `pupils` writes the oversampled stamps and exit pupils that Toolkit.psf
carries to 60 arcsec, for star subtraction.

One PSF is a compromise: a mosaic mixes detectors, dithers and roll angles.
"""

import argparse
import os
from pathlib import Path

import numpy as np
from astropy.io import fits


def target_pixel_scale(path):
    """從一張成品的 WCS 讀出像素尺度 (arcsec/px)。"""
    from astropy.wcs import WCS
    from astropy.wcs.utils import proj_plane_pixel_scales

    with fits.open(path) as h:
        for hdu in h:
            if hdu.header.get("CTYPE1"):
                scales = proj_plane_pixel_scales(WCS(hdu.header).celestial)
                return float(np.mean(scales)) * 3600.0
    raise ValueError(f"{path} 裡找不到可用的 WCS。")


def build(instrument, filt, detectors, fov_arcsec, oversample):
    import stpsf

    inst = getattr(stpsf, instrument)()
    inst.filter = filt

    if not detectors:
        if instrument == "NIRCam":
            # 設好濾鏡之後 stpsf 會自己判定 channel 是 short 還是 long，直接問它
            # 比用波長猜可靠。長波偵測器是 NRCA5 / NRCB5 (不是 NRCALONG)，把
            # 短波濾鏡送進長波偵測器會直接丟 RuntimeError。
            is_long = str(getattr(inst, "channel", "short")).lower().startswith("long")
            detectors = [d for d in inst.detector_list if d.endswith("5") == is_long]
        elif instrument == "MIRI":
            # MIRIFULONG / MIRIFUSHORT 是 IFU 的偵測器，成像只有 MIRIM。
            detectors = ["MIRIM"]
        else:
            detectors = list(inst.detector_list)

    stack, used = [], []
    for det in detectors:
        try:
            inst.detector = det
        except ValueError as exc:
            print(f"  ⏭️  {det} 跳過: {exc}")
            continue
        psf = inst.calc_psf(fov_arcsec=fov_arcsec, oversample=oversample, normalize="last")
        # DET_DIST 是「偵測器取樣 + 幾何畸變」的版本，最接近真實影像上的樣子。
        ext = "DET_DIST" if "DET_DIST" in psf else "DET_SAMP"
        stack.append(np.asarray(psf[ext].data, dtype=np.float64))
        used.append(det)
        print(f"  ✅ {det}  ({ext}, {stack[-1].shape[0]}x{stack[-1].shape[1]})")

    if not stack:
        raise RuntimeError("沒有任何偵測器成功算出 PSF。")
    shp = min(a.shape[0] for a in stack)
    stack = [
        a[
            (a.shape[0] - shp) // 2 : (a.shape[0] - shp) // 2 + shp,
            (a.shape[1] - shp) // 2 : (a.shape[1] - shp) // 2 + shp,
        ]
        for a in stack
    ]
    return np.mean(stack, axis=0), used, inst.pixelscale


def resample(psf, src_scale, dst_scale):
    """把 PSF 從 src_scale 重取樣到 dst_scale (arcsec/px)，保持總和為 1。"""
    from scipy.ndimage import zoom

    if abs(src_scale - dst_scale) / dst_scale < 1e-3:
        return psf, 1.0
    factor = src_scale / dst_scale  # 目標像素較小 → 放大
    out = zoom(psf, factor, order=3)
    out = np.clip(out, 0.0, None)
    return out / out.sum(), factor


def crop_odd(psf, size):
    """裁成指定的奇數邊長並置中，總和重新正規化。"""
    size = size | 1
    c = psf.shape[0] // 2
    h = size // 2
    lo, hi = max(c - h, 0), min(c + h + 1, psf.shape[0])
    out = psf[lo:hi, lo:hi]
    if out.shape[0] % 2 == 0:
        out = out[:-1, :-1]
    return out / out.sum()


def pupils(opd, dest, bands, detectors):
    """2x stamps 14 arcsec wide and the exit pupil of each NIRCam band.

    `detectors` maps "short" and "long" to the detector that stands for the channel.
    """
    dest.mkdir(parents=True, exist_ok=True)
    import stpsf

    start = stpsf.NIRCam()
    start.load_wss_opd(opd, plot=False)
    for b in bands:
        short = int(b[1:4]) < 240
        cam = stpsf.NIRCam()
        # Filter first. A detector set before its filter keeps the pixel scale of NRCA5.
        cam.filter = b
        cam.detector = detectors["short" if short else "long"]
        cam.pupilopd = start.pupilopd
        psf = cam.calc_psf(
            fov_pixels=451 if short else 223,
            oversample=2,
            nlambda=7,
            normalize="last",
            add_distortion=False,
        )
        psf.writeto(dest / f"{b}_psf.fits", overwrite=True)
        wave = psf[0].header["WAVELEN"]
        _, planes = cam.calc_psf(
            fov_pixels=23,
            oversample=2,
            monochromatic=wave,
            normalize="last",
            add_distortion=False,
            return_intermediates=True,
        )
        f = planes[-2]
        np.savez(
            dest / f"{b}.npz",
            amp=f.amplitude.astype("f4"),
            opd=np.float32(f.phase * wave / (2 * np.pi)),
        )
        print(b, cam.detector, wave, psf[0].data.shape, flush=True)


def stamp(args):
    """Average detectors and match a pixel scale."""
    print(f'🔭 {args.instrument} / {args.filter}，視場 {args.fov}"，過取樣 {args.oversample}x')
    psf, used, native = build(
        args.instrument, args.filter, args.detector, args.fov, args.oversample
    )
    print(f"   平均了 {len(used)} 顆偵測器: {', '.join(used)}")
    print(f'   原生像素尺度 {native:.6f} "/px')

    dst = args.pixel_scale or (target_pixel_scale(args.match) if args.match else None)
    factor = 1.0
    if dst:
        psf, factor = resample(psf, native, dst)
        print(f'   重取樣到 {dst:.6f} "/px (倍率 {factor:.4f})，尺寸 {psf.shape[0]}')

    if args.size:
        psf = crop_odd(psf, args.size)
    elif psf.shape[0] % 2 == 0:
        psf = crop_odd(psf, psf.shape[0] - 1)

    hdr = fits.Header()
    hdr["PSFSRC"] = ("STPSF", "theoretical PSF from STPSF/WebbPSF")
    hdr["PSFINST"] = args.instrument
    hdr["PSFFILT"] = args.filter
    hdr["PSFDETS"] = (",".join(used)[:68], "detectors averaged")
    hdr["PSFNATSC"] = (float(native), "native detector pixel scale arcsec/px")
    if dst:
        hdr["PSFPIXSC"] = (float(dst), "output pixel scale arcsec/px")
        hdr["PSFZOOM"] = (float(factor), "resampling factor applied")
    hdr["PSFFOV"] = (args.fov, "field of view in arcsec")
    hdr["PSFOVER"] = (args.oversample, "oversampling used in the calculation")

    fits.writeto(args.output, psf.astype(np.float32), hdr, overwrite=True)
    peak = psf.max()
    fwhm = 2.0 * np.sqrt(float((psf >= peak / 2).sum()) / np.pi)
    print(f"\n💾 {args.output}")
    print(f"   {psf.shape[0]}x{psf.shape[1]}，總和 {psf.sum():.6f}，FWHM {fwhm:.2f} px")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = ap.add_subparsers(dest="command", required=True)
    one = commands.add_parser("stamp")
    one.add_argument("--instrument", default="NIRCam", choices=["NIRCam", "MIRI", "NIRISS"])
    one.add_argument("--filter", required=True, help="例如 F115W")
    one.add_argument(
        "--detector",
        action="append",
        default=None,
        help="指定偵測器，可重複。不給則對該波長的全部偵測器平均",
    )
    one.add_argument(
        "--match", default=None, help="一張成品 FITS，從它的 WCS 讀像素尺度並重取樣過去"
    )
    one.add_argument(
        "--pixel-scale",
        type=float,
        default=None,
        help="直接指定目標像素尺度 (arcsec/px)，優先於 --match",
    )
    one.add_argument("--fov", type=float, default=4.0, help="PSF 視場邊長 (角秒)")
    one.add_argument("--oversample", type=int, default=4, help="計算時的過取樣倍率")
    one.add_argument("--size", type=int, default=None, help="輸出裁成幾像素見方 (奇數)")
    one.add_argument("-o", "--output", required=True, help="輸出的 PSF FITS 路徑")
    two = commands.add_parser("pupils")
    two.add_argument("wavefront", help="file name inside the STPSF OPD folder")
    two.add_argument("output", type=Path)
    two.add_argument("bands", nargs="+")
    two.add_argument("--short", default="NRCB1")
    two.add_argument("--long", default="NRCB5")
    args = ap.parse_args()
    if not os.environ.get("STPSF_PATH"):
        ap.error("Set STPSF_PATH to the stpsf-data folder")
    if args.command == "stamp":
        stamp(args)
    else:
        detectors = {"short": args.short, "long": args.long}
        pupils(args.wavefront, args.output, args.bands, detectors)


if __name__ == "__main__":
    main()
