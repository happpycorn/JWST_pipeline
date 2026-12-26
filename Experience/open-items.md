# Open items

[Experience](README.md) · [Projects](Projects/README.md) · [What each module does](../Toolkit/functions.md)

Collected on 2026-12-26 from both project logs while the programs were merged. Older TODOs that are not listed here were finished, dropped or replaced. The 9 pixel offset of F336W in the Hubble notes was one of them: the registration step removes it. The dates in [NOTES.md](../NOTES.md) show when each one was written.

## Data that still has a known flaw

| Item | State | Next step |
|---|---|---|
| L483 F187N keeps large rectangles | Exposure levels from `graph_bg_matcher` go wrong where emission fills the field. Relative offsets against F200W lower the spread but add seams, so version 11 fits F187N and never colours its excess. | Test the matcher on split exposures of F187N with a fixed reference band |
| N159 F212N and F470N excess layers | They carry the same kind of background blocks. The adopted picture does not use them. | Same test. Do not make line maps from them before it passes |
| N159 full-field projection | The six-component model was projected on the 7389 × 7538 crop only. The field is 14957 × 16170. | First show that the 2.12 and 4.70 µm excess can be told from the background. Then project with the saved basis and the original images as coverage |
| IC 2163 F336W | A step of about 0.15 remains along one chip edge. | Only visible in a strong stretch |
| IC 2163 F770W and F1500W | Weak stripes remain in F770W, and an uneven patch at the upper left of F1500W. | Light on the same detector rows in several visits cannot be separated from the pattern |
| IC 2163 version 20 | A small upper-left area has no HST grain. | Cosmetic |
| L483 version 11 | A small patch of spike residue remains at the upper-right edge. | The cropped files leave it out |

## Settings that were never tested

- **TweakReg on dense short-wave NIRCam fields.** `TWEAKREG_SNR_THRESHOLD = 3.0`, `SEARCHRAD` and `TOLERANCE` were checked on MIRI, and changed together. Set `STPIPE_LOG_LEVEL = "INFO"` and read the matches per group.
- **F2100W alignment.** The star scatter is zero before and after, so this check cannot tell agreement from no match.
- **`DESTRIPE_CONTAM_THRESHOLD`** has not been tried on a crowded field.
- **ZTF.** There is no ZTF code yet. It needs a download and calibration step only. The common grid, star, background, separation and picture modules do not depend on the telescope.

## Steps that were only checked in parts

| Item | What was checked | What is missing |
|---|---|---|
| Hubble chain | Every stage against its saved output, from saved inputs | One run from the raw files to `cleaned`. Cosmic-ray flags were repeated for 4 of 25 groups |
| IC 2163 MIRI `columns`, `plane`, `flat` | Column offsets from the CAL files, and the saved corrections applied again | A full run. The aligned exposures were deleted on 2026-12-24, so it starts from UNCAL |
| IC 2163 `restored` | F555W with a new GraXpert run | F814W |
| N159 exposure rule `159S` | Unit test | No exposures of N159 are left on the disks to try it on |

## Labels to watch

- `L483/F444W/04_stage3/` mixes six F470N exposures into F444W. The program now selects by FILTER and PUPIL. The old folder is unchanged.
- The M33 raw data include 12 frames labelled NGC 7023, and the NGC 2244 frames are labelled IC 2177.
