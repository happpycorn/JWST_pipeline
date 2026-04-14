import warnings
import numpy as np
from astropy.io import fits
from astropy.stats import mad_std

def _remove_1f_noise_from_array(sci_data, num_amps=1):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        global_med = np.nanmedian(sci_data)
    
    global_mad = mad_std(sci_data, ignore_nan=True)
    threshold = global_med + 0.5 * global_mad
    bg_mask = sci_data < threshold

    width = sci_data.shape[1]
    amp_width = width // num_amps

    for amp in range(num_amps):
        start_col = amp * amp_width
        end_col = width if amp == num_amps - 1 else (amp + 1) * amp_width
        
        for row_idx in range(sci_data.shape[0]):
            segment_data = sci_data[row_idx, start_col:end_col]
            segment_mask = bg_mask[row_idx, start_col:end_col]
            valid_pixels = segment_data[segment_mask]
            
            if len(valid_pixels) > 0:
                bg_median = np.nanmedian(valid_pixels)
                offset = bg_median - global_med
                sci_data[row_idx, start_col:end_col] -= offset
                
    return sci_data

def destripe_1f_noise(fits_path):
    with fits.open(fits_path, mode='update') as hdul:
        if hdul[0].header.get('DESTRIPE', False):                   # type: ignore
            return fits_path

        _remove_1f_noise_from_array(hdul['SCI'].data)               # type: ignore

        hdul[0].header['DESTRIPE'] = (True, '1/f noise removed')    # type: ignore
        hdul.flush()
        
    return fits_path