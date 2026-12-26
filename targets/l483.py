"""L483, JWST NIRCam."""

from Toolkit.unmix import Model

SPECTRUM = Model(
    bands={
        "F115W": 1.154,
        "F187N": 1.874,
        "F200W": 1.990,
        "F335M": 3.365,
        "F444W": 4.421,
        "F470N": 4.707,
    },
    continuum={
        "continuum_blue": "F115W",
        "continuum_mid": "F335M",
        "continuum_red": "F444W",
    },
    features={"PaA_187_excess": "F187N", "H2_470_excess": "F470N"},
    # Broad over narrow response at the line, STScI Pandeia 5.0 throughputs.
    leaks={("F187N", "F200W"): 0.05239012613325631, ("F470N", "F444W"): 0.0421800099287556},
    iterations=250,
)
