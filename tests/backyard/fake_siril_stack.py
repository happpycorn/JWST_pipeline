"""供疊合測試使用的 Siril CLI 替身，只解析測試涵蓋的指令。"""

import os
from pathlib import Path
import re
import shutil
import sys

import numpy as np


def files(folder, name):
    pattern = re.compile(rf'{re.escape(name)}_(\d+)\.fits$')
    return {int(match[1]): path for path in sorted(folder.glob(f'{name}_*.fits')) if (match := pattern.fullmatch(path.name))}


def seq_file(folder, base):
    return folder / f'{base}_.seq'


def sequence(folder, base, flags=None, register=False, ref=0):
    frames = files(folder, base)
    flags = flags or {num: 1 for num in frames}
    lines = [f"S '{base}_' {min(frames)} {len(frames)} {sum(flags.values())} 5 {ref} 6"]
    lines.extend(f'I {num} {flags[num]}' for num in frames)
    if register:
        for num in frames:
            width = 8 if num == 3 else 2
            lines.append(f'R0 {width} {width} 0.9 0 0.01 24 0 1 0 0 0 1 0 0 0 1')
    seq_file(folder, base).write_text('\n'.join(lines) + '\n')


def flags(folder, base):
    return {int(line.split()[1]): int(line.split()[2]) for line in seq_file(folder, base).read_text().splitlines()
            if line.startswith('I ')}


def main():
    from telescopes.backyard.fitsio import read_image, write_image

    script = Path(sys.argv[sys.argv.index('-s') + 1])
    print('log: Welcome to siril 1.4.5 for 測試 - CLI')
    folder = Path.cwd()
    loaded = None
    for line in script.read_text().splitlines():
        if not line or line.startswith('#'):
            continue
        cmd, *args = line.split()
        print(f'log: Running command: {cmd}')
        if cmd == 'cd':
            folder = Path(args[0])
        elif cmd in {'link', 'convert'}:
            base = args[0]
            dest = Path(args[1].split('=', 1)[1])
            record = []
            for num, path in enumerate(sorted(folder.glob('*.fits')), 1):
                output = dest / f'{base}_{num:05d}.fits'
                shutil.copyfile(path, output)
                record.append(f"'{path}' -> '{output}'")
            (dest / f'{base}_conversion.txt').write_text('\n'.join(record) + '\n')
            print(f'log: Conversion succeeded, {len(record)} file(s) created for {len(record)} input file(s)')
            sequence(dest, base)
        elif cmd == 'calibrate':
            base = f'pp_{args[0]}'
            for num, path in files(folder, args[0]).items():
                dest = folder / f'{base}_{num:05d}.fits'
                if '-debayer' in args:
                    data, header = read_image(path)
                    write_image(dest, np.stack([data] * 3), header.items())
                else:
                    shutil.copyfile(path, dest)
            sequence(folder, base)
        elif cmd == 'merge':
            base = args[-1]
            paths = [path for entry in args[:-1] for path in files((folder / entry).parent, Path(entry).name).values()]
            for num, path in enumerate(paths, 1):
                (folder / f'{base}_{num:05d}.fits').symlink_to(path.resolve())
            sequence(folder, base)
        elif cmd == 'seqextract_HaOIII':
            for channel in ['Ha', 'OIII']:
                base = f'{channel}_{args[0]}'
                for num, path in files(folder, args[0]).items():
                    shutil.copyfile(path, folder / f'{base}_{num:05d}.fits')
                sequence(folder, base)
        elif cmd == 'register':
            sequence(folder, args[0], register=True)
        elif cmd in {'select', 'unselect'}:
            base, first, last = args
            selected = flags(folder, base)
            for num in list(selected)[int(first) - 1:int(last)]:
                selected[num] = int(cmd == 'select')
            sequence(folder, base, selected, register=True)
        elif cmd == 'seqapplyreg':
            base = args[0]
            selected = flags(folder, base)
            for num, path in files(folder, base).items():
                if selected[num]:
                    dest = folder / f'r_{base}_{num:05d}.fits'
                    if '-drizzle' in args:
                        data, header = read_image(path)
                        write_image(dest, np.stack([data] * 3), header.items())
                    else:
                        shutil.copyfile(path, dest)
            sequence(folder, f'r_{base}')
        elif cmd == 'stack':
            base = args[0]
            dest = Path(next(value[5:] for value in args if value.startswith('-out=')) + '.fits')
            frames = files(folder, base)
            data, header = read_image(next(iter(frames.values())))
            count = len(frames)
            header.update(STACKCNT=count, LIVETIME=count * header.get('EXPTIME', 0))
            if base.startswith('r_') and os.environ.get('PIPE_TEST_STACK_MISMATCH'):
                header['STACKCNT'] += 1
            write_image(dest, data, header.items())
            print(f'log: Rejection stacking complete. {count} images have been stacked.')
            print(f'log: Integration of {count} images on {count} of the sequence:')
            print('log: Pixel rejection in channel #0: 0.25% - 0.75%')
        elif cmd == 'load':
            loaded = Path(args[0])
        elif cmd == 'save':
            shutil.copyfile(loaded, args[0] + '.fits')
        elif cmd == 'rgbcomp':
            shutil.copyfile(args[0], next(arg[5:] for arg in args if arg.startswith('-out=')))
        elif cmd == 'savejpg':
            Path(args[0] + '.jpg').write_bytes(b'\xff\xd8\xff\xd9')


if __name__ == '__main__':
    main()
