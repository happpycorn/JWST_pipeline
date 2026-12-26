"""NGC 5134, JWST NIRCam and MIRI."""

from Toolkit.unmix import Model

SPECTRUM = Model(
    bands={
        "F150W": 1.501,
        "F200W": 1.990,
        "F300M": 2.996,
        "F335M": 3.365,
        "F770W": 7.7,
        "F2100W": 21.0,
    },
    continuum={
        "rgb_blue_F150W": "F150W",
        "rgb_green_F300M": "F300M",
        "rgb_red_F770W": "F770W",
    },
    # Its broad background gradient must not set the red layer.
    alone={"longwave_F2100W": "F2100W"},
    zeros_valid=True,
)
