"""依相機與濾鏡選擇疊合配方，並核對夜間覆寫值。"""

from math import isfinite
import re

from .rigs import FILTERS
from .ssf import FRAMINGS, KERNELS, WEIGHTS

DEFAULTS = dict(rejection='w 3 3', norm='addscale', weight='noise', framing='min',
                cosmetic='dark 3 3', equalize_cfa=True,
                qc=dict(k=3.0, drop_files=[], keep_files=[], enabled=True),
                findstar=None, intermediate_bits=32, filter_included=True)
DRIZZLE = dict(scale=1.0, pixfrac=1.0, kernel='square', flat=True)
COMBINES = {'drizzle', 'debayer', 'extract_haoiii'}
STACK_FIELDS = {'rig', 'target', 'lightsets', 'recipe', 'flat', 'target_meta'}


def settings(stack, camera, filter_name):
    if filter_name not in FILTERS:
        raise ValueError(f'濾鏡名稱 {filter_name!r} 未登記，請核對 rigs.py。')
    kind = FILTERS[filter_name]['type']
    combine = ('extract_haoiii' if kind == 'dualband' else 'drizzle') if camera.get('bayerpat') else 'debayer'
    requested = stack.get('recipe', 'auto')
    if requested != 'auto' and not isinstance(requested, dict):
        raise ValueError('recipe 須為 auto 或配方覆寫字典。')
    overrides = (requested if isinstance(requested, dict) else {}) | {
        key: val for key, val in stack.items() if key not in STACK_FIELDS}
    defaults = dict(DEFAULTS, combine=combine, drizzle=DRIZZLE)
    unknown = overrides.keys() - defaults.keys()
    if unknown:
        raise ValueError(f'配方欄位可能拼錯：{"、".join(sorted(unknown))}。')
    recipe = defaults | overrides
    for field in ('qc', 'drizzle'):
        patch = overrides.get(field, {})
        if not isinstance(patch, dict) or patch.keys() - defaults[field].keys():
            raise ValueError(f'請核對 {field} 的配方欄位與字典格式。')
        recipe[field] = defaults[field] | patch
    validate(recipe, camera)
    return recipe, overrides


def validate(recipe, camera):
    allowed = dict(combine=COMBINES, norm={'add', 'mul', 'addscale', 'mulscale', 'none'},
                   weight=(*WEIGHTS, None, False), framing=(*FRAMINGS, None), intermediate_bits=(16, 32))
    for field, values in allowed.items():
        if recipe[field] not in values:
            raise ValueError(f'請核對配方 {field} 的值：{recipe[field]!r}。')
    if recipe['combine'] != 'debayer' and not camera.get('bayerpat'):
        raise ValueError('Bayer drizzle 與 Ha／OIII 萃取須使用彩色 CFA 相機。')
    rejection = recipe['rejection']
    if not isinstance(rejection, str) or not re.fullmatch(r'(?:(?:p|s|m|w|l|g|mad) )?\d+(?:\.\d+)? \d+(?:\.\d+)?', rejection):
        raise ValueError('請核對 rejection，例如 w 3 3。')
    cosmetic = recipe['cosmetic']
    if cosmetic and (not isinstance(cosmetic, str) or
                     not re.fullmatch(r'(?:dark|bias)(?: -?\d+(?:\.\d+)? -?\d+(?:\.\d+)?)?', cosmetic)):
        raise ValueError('請核對 cosmetic，例如 dark 3 3。')
    for field in ('equalize_cfa', 'filter_included'):
        if type(recipe[field]) is not bool:
            raise ValueError(f'{field} 須為 True 或 False。')
    qc, drizzle = recipe['qc'], recipe['drizzle']
    for field, value in [('qc.k', qc['k']), ('drizzle.scale', drizzle['scale']), ('drizzle.pixfrac', drizzle['pixfrac'])]:
        if type(value) not in (int, float) or not isfinite(value) or value <= 0:
            raise ValueError(f'{field} 須填寫正的無因次數值。')
    if drizzle['pixfrac'] > 1 or drizzle['kernel'] not in KERNELS or type(drizzle['flat']) is not bool:
        raise ValueError('請核對 drizzle 的 pixfrac（0 到 1）、kernel 與 flat。')
    if type(qc['enabled']) is not bool:
        raise ValueError('qc.enabled 須為 True 或 False。')
    for key in ('drop_files', 'keep_files'):
        if not isinstance(qc[key], (list, tuple)) or any(not isinstance(name, str) or not name for name in qc[key]):
            raise ValueError(f'qc.{key} 須為原始檔名清單。')
    if recipe['findstar'] is not None and not isinstance(recipe['findstar'], str):
        raise ValueError('findstar 須為 Siril setfindstar 的選項字串。')
