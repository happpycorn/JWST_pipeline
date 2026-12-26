"""疊合流程的資料與程式路徑（對齊 astro-pipeline 先目標、頂層直放規範）。"""

import os
from pathlib import Path

import config as root_config

ROOT = root_config.ROOT_DIR.resolve()  # PIPE_ROOT、ASTRO_ROOT 由根目錄的 config.py 讀取
WORK = ROOT / 'Work'
DARKLIB = ROOT / 'DarkLibrary'
MOVE_LOG = WORK / 'move_journal.jsonl'
RESERVED_DIRS = frozenset({
    'work',
    'darklibrary',
    'external_manifests',
    'siril-scripts',
    'starnetv2cli_macos',
    '.git',
})
SIRIL_CLI = Path(os.environ.get('PIPE_SIRIL', '/Applications/Siril.app/Contents/MacOS/siril-cli')).expanduser().absolute()
CATALOG = Path(__file__).resolve().parent / 'catalog' / 'targets.csv'
SIRIL_PREFERENCES = Path.home() / 'Library/Application Support/org.siril.Siril/siril/config.1.4.ini'
