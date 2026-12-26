"""疊合流程的指令入口。"""

import argparse
from pathlib import Path
import sys
import unittest


class Parser(argparse.ArgumentParser):
    def format_usage(self):
        return super().format_usage().replace('usage: ', '用法：', 1)

    def format_help(self):
        return super().format_help().replace('usage: ', '用法：', 1)

    def error(self, message):
        if message.startswith('unrecognized arguments:'):
            message = '無法辨識的引數：' + message.partition(':')[2].strip()
        elif message.startswith('the following arguments are required:'):
            message = '缺少必要的引數：' + message.partition(':')[2].strip()
        elif 'invalid choice' in message:
            message = '無法辨識的子指令，請用 --help 查看可用的指令。'
        else:
            message = '指令引數有誤，請用 --help 查看用法。'
        self.print_usage(sys.stderr)
        self.exit(2, f'{self.prog}：{message}\n')


def add_help(parser):
    parser.add_argument('-h', '--help', action='help', help='顯示說明並離開')
    for group, title in zip(parser._action_groups, ('位置引數', '選項')):
        group.title = title


def run_tests(_args):
    repo_root = Path(__file__).resolve().parents[2]
    tests = unittest.defaultTestLoader.discover(str(repo_root / 'tests' / 'backyard'))
    result = unittest.TestResult()
    tests.run(result)
    for test, details in result.failures + result.errors:
        print(f'測試失敗：{test.id()}\n{details}', file=sys.stderr)
    for test, reason in result.skipped:
        print(f'略過：{test.id()}，{reason}')
    print(f'執行 {result.testsRun} 項測試，失敗 {len(result.failures)} 項，'
          f'錯誤 {len(result.errors)} 項，略過 {len(result.skipped)} 項。')
    return 0 if result.wasSuccessful() else 1


def run_ingest(args):
    from .ingest import ingest, print_summary

    try:
        plan, output = ingest(args.path)
    except (OSError, ValueError) as exc:
        print(f'盤點失敗：{exc}', file=sys.stderr)
        return 2
    print_summary(plan, output)
    return 0


def run_answer(args):
    from .answer import answer

    try:
        changed, pending, stops = answer(args.ingest, args.answers)
    except (OSError, ValueError) as exc:
        print(f'填答失敗：{exc}', file=sys.stderr)
        return 2
    if changed:
        print(f'已填答 {"、".join(changed)}。')
    if pending:
        print(f'已記下補拍決定，仍待補入校正主檔：{"、".join(pending)}。')
    print(f'重新檢查後仍有 {len(stops)} 項 STOP。')
    for item in stops:
        print(f'STOP {item["id"]} {item["message"]}')
    return 0


def run_move(args):
    from .move import move, unmove

    try:
        if args.command == 'move':
            move(args.ingest, dry_run=args.dry_run)
        else:
            unmove(args.batch)
    except (OSError, ValueError) as exc:
        action = '搬移' if args.command == 'move' else '還原'
        print(f'{action}失敗：{exc}', file=sys.stderr)
        return 2
    return 0


def run_stacking(args):
    from . import run

    try:
        if args.command == 'status':
            return run.status(args.night)
        if args.command == 'clean':
            run.clean(args.night, args.yes)
            return 0
        return run.run(args.night, args.stack, args.until, args.scripts_only, args.redo, args.keep_work)
    except (OSError, ValueError) as exc:
        print(f'執行失敗：{exc}', file=sys.stderr)
        return 2


def main(argv=None):
    parser = Parser(prog='python -m telescopes.backyard', description='Siril 疊合流程工具', add_help=False)
    add_help(parser)
    commands = parser.add_subparsers(dest='command', required=True, title='子指令', metavar='子指令')
    scan = commands.add_parser('ingest', help='唯讀盤點原始影像', add_help=False)
    add_help(scan)
    scan.add_argument('path', type=Path, metavar='路徑', help='資料夾或單一未壓縮檔案')
    scan.set_defaults(run=run_ingest)
    fill = commands.add_parser('answer', help='填寫盤點問題並重新檢查', add_help=False)
    add_help(fill)
    fill.add_argument('ingest', type=Path, metavar='盤點資料夾')
    fill.add_argument('answers', nargs='+', metavar='題號=答案')
    fill.set_defaults(run=run_answer)
    move = commands.add_parser('move', help='依盤點草稿搬移原始影像', add_help=False)
    add_help(move)
    move.add_argument('ingest', type=Path, metavar='盤點資料夾')
    move.add_argument('--dry-run', action='store_true', help='只列印搬移計畫')
    move.set_defaults(run=run_move)
    undo = commands.add_parser('unmove', help='依 move_journal.jsonl 的批次紀錄還原', add_help=False)
    add_help(undo)
    undo.add_argument('batch', metavar='批次編號')
    undo.set_defaults(run=run_move)
    stack = commands.add_parser('run', help='從斷點執行夜間疊合', add_help=False)
    add_help(stack)
    stack.add_argument('night', metavar='夜間資料夾或編號')
    stack.add_argument('--stack', action='append', metavar='編號', help='指定要處理的疊合，可重複使用')
    stack.add_argument('--until', metavar='階段', help='完成指定階段後停止')
    stack.add_argument('--scripts-only', action='store_true', help='產生 Siril 腳本與輸入捷徑')
    stack.add_argument('--redo', metavar='階段', help='自指定階段重跑，stack 可發佈新版並保留舊 FITS')
    stack.add_argument('--keep-work', action='store_true', help='發佈成功後保留工作檔')
    stack.set_defaults(run=run_stacking)
    status = commands.add_parser('status', help='查詢疊合進度與剩餘磁碟', add_help=False)
    add_help(status)
    status.add_argument('night', nargs='?', metavar='夜間資料夾或編號')
    status.set_defaults(run=run_stacking)
    clean = commands.add_parser('clean', help='預演或清除夜間工作檔', add_help=False)
    add_help(clean)
    clean.add_argument('night', metavar='夜間資料夾或編號')
    clean.add_argument('--yes', action='store_true', help='實際清除 inputs 與 work')
    clean.set_defaults(run=run_stacking)
    test = commands.add_parser('test', help='執行單元測試', add_help=False)
    add_help(test)
    test.set_defaults(run=run_tests)
    args = parser.parse_args(argv)
    return args.run(args)


if __name__ == '__main__':
    sys.exit(main())
