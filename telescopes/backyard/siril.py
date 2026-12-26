"""在工作資料夾執行 Siril 腳本並保留完整紀錄。"""

from configparser import ConfigParser, Error
import os
from pathlib import Path
import re
import subprocess
from tempfile import NamedTemporaryFile

from . import config, limits, ssf

IMAGE_COMMANDS = {'load', 'save'}
SOLVE_OPTIONS = {
    '-force', '-focal=', '-pixelsize=', '-noflip', '-downscale', '-order=', '-radius=',
    '-disto=', '-limitmag=', '-catalog=', '-nocrop', '-localasnet', '-blindpos', '-blindres',
}
SEQUENCE_COMMANDS = {'link', 'convert', 'calibrate', 'register', 'seqapplyreg', 'seqplatesolve',
                     'stack', 'setref', 'merge', 'select', 'unselect', 'seqextract_HaOIII'}


class SirilError(ValueError):
    """Siril 執行或匯入結果失敗。"""


def path_arg(path):
    value = str(path)
    if not Path(value).is_absolute() or not ssf.TOKEN_RE.fullmatch(value):
        raise SirilError(f'Siril 檔案參數須為無空白、無 # 的絕對路徑，請在 Work 使用乾淨的捷徑名稱：{value}')
    return value


def script_text(lines, workdir):
    commands = [line.strip() for line in lines if line.strip()]
    if commands and commands[0] == f'requires {ssf.REQUIRES}':
        commands.pop(0)
    first = next((line for line in commands if not line.startswith('#')), '')
    if not first.startswith('cd '):
        commands.insert(0, f'cd {path_arg(workdir)}')
    if commands[-1] != 'close':
        commands.append('close')
    commands.insert(0, f'requires {ssf.REQUIRES}')
    cwd = None
    for index, line in enumerate(commands, 1):
        if line.startswith('#'):
            continue
        cmd, *args = line.split()
        if any(not ssf.TOKEN_RE.fullmatch(token) for token in (cmd, *args)):
            raise SirilError(f'腳本第 {index} 行有不支援的字元。註解須獨立成行，路徑請移除空白與 #：{line}')
        if cmd in IMAGE_COMMANDS:
            if len(args) != 1:
                raise SirilError(f'腳本第 {index} 行的 {cmd} 需要一個無空白的絕對路徑。')
            path_arg(args[0])
        elif cmd == 'platesolve':
            position = [arg for arg in args if not arg.startswith('-') or re.match(r'^-\d', arg)]
            for arg in args:
                if arg in position:
                    continue
                name, equals, value = arg.partition('=')
                if name + equals not in SOLVE_OPTIONS or (equals and not value):
                    raise SirilError(f'腳本第 {index} 行的 platesolve 選項有誤：{arg}')
                if name == '-disto':
                    path_arg(value)
            if len(position) not in (0, 2) or (set(args) & {'-blindpos', '-blindres'} and '-localasnet' not in args):
                raise SirilError(f'腳本第 {index} 行請核對赤經、赤緯與盲解選項，盲解須加 -localasnet。')
        else:
            problems = ssf.lint(f'requires {ssf.REQUIRES}\n{line}')
            if problems:
                raise SirilError(f'腳本第 {index} 行的指令或參數有誤，檔案參數請使用無空白的絕對路徑：{line}')
            if cmd == 'close' and args:
                raise SirilError(f'腳本第 {index} 行的 close 不接受參數。')
            if cmd == 'cd':
                cwd = Path(path_arg(args[0]))
            if cmd in SEQUENCE_COMMANDS and (cwd is None or not cwd.is_dir()):
                raise SirilError(f'腳本第 {index} 行執行序列前，請先 cd 到序列的絕對路徑。')
            if cmd in SEQUENCE_COMMANDS and cmd != 'merge' and (
                    not args or '/' in args[0] or args[0] in {'.', '..'}):
                raise SirilError(f'腳本第 {index} 行須在序列資料夾內使用序列名稱：{line}')
            trailing = re.sub(r'-cc=(?:dark|bias) -?\d+(?:\.\d+)? -?\d+(?:\.\d+)?', '-cc=dark', ' '.join(args[1:]))
            if cmd in {'convert', 'link', 'calibrate', 'register', 'seqapplyreg'} and any(
                    not arg.startswith('-') for arg in trailing.split()):
                raise SirilError(f'腳本第 {index} 行有多餘參數，請確認檔案路徑中是否含空白：{line}')
    return '\n'.join(commands) + '\n'


def write_preferences(path, workdir):
    # 用個別設定檔避免回寫桌面版偏好。沿用已安裝星表和 Astrometry.net 的位置。
    original = ConfigParser(interpolation=None)
    try:
        original.read(config.SIRIL_PREFERENCES, encoding='utf-8')
    except (OSError, Error, UnicodeError) as exc:
        raise SirilError(f'Siril 偏好設定讀取失敗：{exc}') from exc
    settings = ConfigParser(interpolation=None)
    settings['core'] = dict(wd=str(workdir), swap_dir=str(workdir), extension='.fits', check_updates='false')
    for key in ('catalogue_gaia_astro', 'catalogue_namedstars', 'catalogue_unnamedstars',
                'catalogue_tycho2', 'catalogue_nomad', 'asnet_dir'):
        if original.has_option('core', key):
            settings['core'][key] = original['core'][key]
    settings['compression'] = dict(enabled='false')
    with path.open('w', encoding='utf-8') as stream:
        settings.write(stream, space_around_delimiters=False)


def error_excerpt(log):
    clean = re.sub(r'\x1b\[[0-?]*[ -/]*[@-~]', '', log)
    lines = [line.strip() for line in clean.splitlines() if line.strip()]
    errors = [index for index, line in enumerate(lines)
              if re.search(r'error|failed|not found|aborting|timed out|逾時', line, re.IGNORECASE)]
    if errors:
        relevant = set()
        for index in errors:
            relevant.update(range(max(0, index - 1), index + 1))
        lines = [lines[index] for index in sorted(relevant)]
    return '\n'.join(lines[-20:]) or 'Siril 未輸出可讀紀錄。'


def run_script(lines, workdir, log_path, timeout_s, *, script_path=None):
    workdir = Path(workdir).absolute()
    log_path = Path(log_path).absolute()
    script = script_text(lines, workdir)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if script_path is None:
        with NamedTemporaryFile(mode='w', suffix='.ssf', prefix='siril_', dir=log_path.parent,
                                encoding='utf-8', delete=False) as stream:
            stream.write(script)
            script_path = Path(stream.name)
    preferences = log_path.with_suffix('.ini')
    write_preferences(preferences, workdir)
    runtime = config.WORK / '.siril'
    if not runtime.is_relative_to(config.ROOT) or runtime.resolve() != runtime:
        raise SirilError(f'Siril 執行環境須在 PIPE_ROOT 內的一般路徑：{runtime}。')
    env = dict(os.environ, LC_ALL='C', LANGUAGE='en')
    # macOS 版 Siril 在子行程有 HOME 時會覆寫 XDG 路徑。
    env.pop('HOME', None)
    for variable, name in (('XDG_DATA_HOME', 'data'), ('XDG_CACHE_HOME', 'cache'),
                           ('XDG_CONFIG_HOME', 'config'), ('TMPDIR', 'tmp')):
        path = runtime / name
        if path.resolve() != path:
            raise SirilError(f'Siril 執行環境不能指向捷徑：{path}。')
        path.mkdir(parents=True, exist_ok=True)
        env[variable] = str(path)
    code = 0
    with log_path.open('wb') as stream:
        try:
            result = subprocess.run([str(config.SIRIL_CLI), '-i', str(preferences), '-o', '-s', str(script_path)],
                                    cwd=workdir, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                    timeout=timeout_s, check=False)
            code = result.returncode
        except subprocess.TimeoutExpired:
            code = 124
            stream.write(f'\nSiril 執行逾時（{timeout_s:g} 秒）。\n'.encode())
        except OSError as exc:
            code = 127
            stream.write(f'無法啟動 Siril，請確認 PIPE_SIRIL 路徑及執行權限（{exc}）。\n'.encode())
    log = log_path.read_text(encoding='utf-8', errors='replace')
    return code, log


def require_success(code, log, log_path):
    if code or re.search(r'script execution failed|[1-9]\d* failed\)', log, re.IGNORECASE):
        raise SirilError(f'Siril 執行失敗（結束碼 {code}，紀錄 {log_path}）。\n{error_excerpt(log)}')


def convert_samples(frames, folder):
    source, output = folder / 'input', folder / 'fits'
    source.mkdir(parents=True)
    output.mkdir()
    linked = {}
    for index, frame in enumerate(frames, 1):
        path = Path(frame['path'])
        name = f'f_{index:05d}'
        (source / (name + path.suffix.lower())).symlink_to(path)
        linked[name] = frame['path']
    log_path = folder / 'convert.log'
    code, log = run_script([f'convert f -out={path_arg(output)}'], source, log_path, limits.SIRIL_CONVERT_TIMEOUT_S)
    require_success(code, log, log_path)
    converted = {path.stem: path for path in output.glob('*.fits')}
    if converted.keys() != linked.keys():
        raise SirilError(f'Siril 轉檔結果與抽樣清單不符，請核對輸入格式及張數：{log_path}。\n{error_excerpt(log)}')
    return {original: converted[name] for name, original in linked.items()}
