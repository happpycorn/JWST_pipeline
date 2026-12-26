"""沿用 restack 的 Siril 指令與參數檢查。"""

import re

REQUIRES = '1.4.0'

# command -> options it may carry (a trailing = means "name=value")
OPTS = {
    'requires': [], 'cd': [], 'close': [], 'setref': [], 'merge': [], 'select': [], 'unselect': [],
    'link': ['-out=', '-start=', '-date'],
    'convert': ['-out=', '-fitseq', '-debayer', '-ser', '-start='],
    'calibrate': ['-bias=', '-dark=', '-flat=', '-cc=', '-cfa', '-debayer', '-equalize_cfa', '-opt', '-all',
                  '-prefix=', '-fitseq'],
    'stack': ['-nonorm', '-norm=', '-weight=', '-output_norm', '-rgb_equal', '-filter-included', '-out=', '-maximize'],
    'register': ['-2pass', '-selected'],
    'setfindstar': ['-roundness=', '-relax=', '-sigma=', '-radius='],
    'seqplatesolve': ['-focal=', '-pixelsize=', '-downscale', '-order=', '-radius=', '-force', '-noreg', '-limitmag=',
                      '-catalog=', '-nocrop', '-nocache'],
    'seqapplyreg': ['-drizzle', '-scale=', '-pixfrac=', '-kernel=', '-flat=', '-framing=', '-prefix=',
                    '-filter-included'],
    'setext': [], 'set32bits': [], 'set16bits': [], 'load': [], 'save': [],
    'seqextract_HaOIII': ['-resample='], 'subsky': [], 'rgbcomp': ['-out='],
    'autostretch': [], 'resample': [], 'savejpg': [],
}
PATH_OPTS = ('-out=', '-dark=', '-flat=', '-bias=')
KERNELS = ('point', 'turbo', 'square', 'gaussian', 'lanczos2', 'lanczos3')
FRAMINGS = ('current', 'min', 'max', 'cog')
WEIGHTS = ('noise', 'wfwhm', 'nbstars', 'nbstack')
TOKEN_RE = re.compile(r'^[\w./=+:-]+$')


def lint(text):
    """回傳檢查問題，空清單代表通過。"""
    bad = []
    for n, line in enumerate(text.splitlines(), 1):
        s = line.strip()
        if not s or s.startswith('#'):
            continue
        toks = s.split()
        cmd, args = toks[0], toks[1:]

        def err(msg):
            bad.append('第 %d 行：%s [%s]' % (n, msg, s))
        if '#' in s:
            err('Siril 的註解須獨立成行')
        if cmd not in OPTS:
            err('無法辨識指令 %r' % cmd)
            continue
        for t in toks:
            if not TOKEN_RE.match(t):
                err('參數含不支援的字元 %r' % t)
        for t in args:
            if not t.startswith('-') or re.match(r'^-\d', t):
                continue
            name = t.split('=', 1)[0] + ('=' if '=' in t else '')
            if name not in OPTS[cmd]:
                err(f'{cmd} 不支援 {name!r}')
            elif name.endswith('=') and not t.split('=', 1)[1]:
                err('參數值空白 %r' % t)
            elif name in PATH_OPTS and not t.split('=', 1)[1].startswith('/'):
                err('%s 須使用絕對路徑' % name)
            elif name == '-kernel=' and t.split('=', 1)[1] not in KERNELS:
                err('kernel 可用值為 %s' % ', '.join(KERNELS))
            elif name == '-framing=' and t.split('=', 1)[1] not in FRAMINGS:
                err('framing 可用值為 %s' % ', '.join(FRAMINGS))
            elif name == '-weight=' and t.split('=', 1)[1] not in WEIGHTS:
                err('weight 可用值為 %s' % ', '.join(WEIGHTS))
        if cmd == 'cd' and (len(args) != 1 or not args[0].startswith('/')):
            err('cd 須使用一個絕對路徑')
        if cmd == 'requires' and args != [REQUIRES]:
            err('請使用 requires %s' % REQUIRES)
        if cmd == 'merge' and (len(args) < 3 or any(a.startswith('/') for a in args) or '/' in args[-1]):
            err('merge 須指定相對輸入路徑及輸出序列名')
        if cmd in ('select', 'unselect'):
            ok = len(args) == 3 and args[1].isdigit() and args[2].isdigit() and 1 <= int(args[1]) <= int(args[2])
            if not ok:
                err('%s 須指定序列名及 1 起算的起迄編號' % cmd)
        if cmd in ('link', 'convert', 'calibrate', 'register', 'seqapplyreg', 'seqplatesolve', 'stack') and (not args or args[0].startswith('-')):
            err('%s 的第一個參數須為序列名' % cmd)
        if cmd == 'stack' and not (len(args) > 1 and args[1] in ('rej', 'mean', 'sum', 'min', 'max')):
            err('stack 的序列名後須接 rej／mean／sum／min／max')
    if not any(l.strip() == 'requires ' + REQUIRES for l in text.splitlines()):
        bad.append('缺少 requires %s' % REQUIRES)
    return bad


