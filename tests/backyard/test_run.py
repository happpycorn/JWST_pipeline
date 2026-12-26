"""用暫存 PIPE_ROOT 和假的 siril-cli 驗證疊合的各階段。"""

from contextlib import redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import shlex
import sys
from unittest.mock import patch

import numpy as np

from telescopes.backyard import config, fitsio, run, ssf
from telescopes.backyard.masters import synth_master
from telescopes.backyard.night import work_name
from tests.backyard.test_ingest import IngestFixture, REPO_ROOT


class RunTests(IngestFixture):
    def test_disk_check_keeps_margin_and_names_options(self):
        # 公式估計剛好等於剩餘空間時也要停：實測峰值比公式多約 9%（limits.DISK_MARGIN 的註解）。
        GiB = 2 ** 30
        usage = lambda free: type('Usage', (), dict(free=free))()
        with patch('telescopes.backyard.run.drizzle_space', return_value=60 * GiB):
            with patch('telescopes.backyard.run.shutil.disk_usage', return_value=usage(60 * GiB)), \
                    self.assertRaisesRegex(ValueError, r'磁碟空間不足.*公式 60\.00 GiB.*餘裕 1\.2.*\n選項一.*\n選項二'):
                run.space_check(None, {})
            with patch('telescopes.backyard.run.shutil.disk_usage', return_value=usage(73 * GiB)):
                run.space_check(None, {})

    def setUp(self):
        super().setUp()
        self.name = '261130_ZS73+2600'
        self.night = self.root / 'M33' / 'Raw' / self.name
        self.night.mkdir(parents=True)
        self.work = config.WORK / 'M33' / self.name / 'm33'
        self.target = self.root / 'M33' / 'Stacks'
        self.fake = Path(os.environ['PIPE_SIRIL'])
        self.fake.write_text(f'#!/bin/sh\nPYTHONPATH={shlex.quote(str(REPO_ROOT))} exec '
                             f'{shlex.quote(sys.executable)} -B {shlex.quote(str(REPO_ROOT / "tests/backyard/fake_siril_stack.py"))} "$@"\n')
        self.fake.chmod(0o755)
        self.sets = {}
        self.lights = {}
        self.masters = dict(dark=dict(kind='dark', frames='dark'), flat=dict(kind='flat', frames='flat', calibrate_with='dark'))
        self.create_set('light', 'Lights/M33', 'light', 5)
        self.create_set('dark', 'Darks', 'dark', 2)
        self.create_set('flat', 'Flats', 'flat', 2)
        self.lights['light'] = dict(frames='light', dark='dark', flat='flat', filter='none')
        self.stack = dict(rig='ZS73+2600', target='M33', lightsets=['light'], recipe='auto')

    def create_set(self, key, folder, kind, count):
        names = []
        for idx in range(count):
            name = f'{key}_#{idx + 1:02d}.fits'
            path = self.fits(f'{folder}/{name}', IMAGETYP=kind, EXPTIME=.5 if kind == 'flat' else 30,
                             adu=51 if kind == 'dark' else 32000 if kind == 'flat' else 500)
            if kind == 'flat':
                data, header = fitsio.read_image(path)
                data[:2] *= .75
                data[-2:] *= .75
                fitsio.write_image(path, data, header.items())
            dest = self.night / folder / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            path.rename(dest)
            names.append(name)
        self.sets[key] = dict(dir=folder, files=names, count=count, kind=kind, camera='ATR2600C', night='261130',
                              exposure_s=.5 if kind == 'flat' else 30, gain=100, binning=1, offset=50,
                              width_px=30, height_px=24, exclude={})

    def write(self, **overrides):
        data = dict(NIGHT='261130', RIG='ZS73+2600', SITE='測試',
                    SETS=self.sets, MASTERS=self.masters, LIGHTSETS=self.lights, STACKS={'m33': self.stack}, accept={})
        (self.night / 'night.py').write_text(''.join(f'{k} = {v!r}\n' for k, v in (data | overrides).items()))

    def check_run(self, **kwargs):
        with redirect_stdout(StringIO()):
            return run.run(self.name, **kwargs)

    def test_scripts_and_select_base_for_all_recipes(self):
        for combine, filter_name in [('drizzle', 'triband'), ('debayer', 'none'), ('extract_haoiii', 'C1')]:
            with self.subTest(combine=combine):
                self.lights['light']['filter'] = filter_name
                self.stack.pop('combine', None)
                if combine == 'debayer':
                    self.stack['combine'] = combine
                self.write()
                state = self.work / 'state.json'
                before = state.read_bytes() if state.exists() else None
                logs = {p.name: p.stat().st_mtime_ns for p in (self.work / 'logs').glob('*')}
                self.assertEqual(self.check_run(scripts_only=True), 0)
                self.assertEqual(state.read_bytes() if state.exists() else None, before)
                self.assertEqual({p.name: p.stat().st_mtime_ns for p in (self.work / 'logs').glob('*')}, logs)
                self.assertEqual(self.check_run(until='qc' if combine != 'extract_haoiii' else 'align', keep_work=True), 0)
                scripts = {path.name: path.read_text() for path in (self.work / 'siril').glob('*.ssf')}
                self.assertTrue(all(not ssf.lint(value) for value in scripts.values()))
                self.assertIn('1 5', scripts['select.ssf'])
                self.assertRegex(scripts['select.ssf'], r'unselect .* 3 3')
                self.assertIn('-cc=dark 3 3', scripts['calibrate_light.ssf'])
                if combine == 'drizzle':
                    self.assertIn('-drizzle -scale=1 -pixfrac=1 -kernel=square', scripts['apply.ssf'])
                elif combine == 'debayer':
                    self.assertIn('-debayer', scripts['calibrate_light.ssf'])
                    self.assertNotIn('-rgb_equal', scripts['stack.ssf'])
                else:
                    self.assertIn('seqextract_HaOIII pp_light -resample=ha', scripts['extract.ssf'])
                    self.assertIn('unselect Ha_pp_light 3 3', scripts['select.ssf'])
                    self.assertIn('setref al 1', scripts['align.ssf'])

    def test_settings_only_stale_from_affected_stage(self):
        self.write()
        self.assertEqual(self.check_run(until='stack'), 0)
        self.stack['weight'] = 'wfwhm'
        self.write()
        with redirect_stdout(StringIO()) as screen:
            self.assertEqual(run.status(self.name), 0)
        report = screen.getvalue()
        self.assertRegex(report, r'calibrate\s+done')
        self.assertRegex(report, r'apply\s+done')
        self.assertRegex(report, r'stack\s+stale')
        self.assertRegex(report, r'publish\s+stale')
        self.assertEqual(self.check_run(until='stack'), 0)

    def test_placeholder_typo_mixed_iso_and_exposure_units_stop(self):
        self.write(SITE='<<填>>')
        with self.assertRaisesRegex(ValueError, '<<填>>.*SITE'):
            self.check_run(scripts_only=True)
        self.lights['light']['filter'] = 'broaband'
        self.write()
        with self.assertRaisesRegex(ValueError, '濾鏡名稱.*broaband'):
            self.check_run()
        self.lights['light']['filter'] = 'none'
        self.sets['light']['exposure_s'] = 30000
        self.write()
        with self.assertRaisesRegex(ValueError, '曝光單位.*毫秒'):
            self.check_run()
        self.sets['light'].update(exposure_s=30, iso=100)
        self.create_set('other', 'Lights/M33', 'light', 2)
        self.sets['other']['iso'] = 800
        self.lights['other'] = dict(self.lights['light'], frames='other')
        self.stack['lightsets'].append('other')
        self.write()
        with self.assertRaisesRegex(ValueError, r'ISO.*noise'):
            self.check_run()
        self.assertFalse(self.work.exists())

    def test_no_space_reports_both_choices(self):
        self.write()
        with patch('telescopes.backyard.run.shutil.disk_usage', return_value=type('Disk', (), {'free': 1})()):
            with self.assertRaisesRegex(ValueError, r'(?s)空間不足.*clean.*0 位元組.*combine=.debayer'):
                self.check_run()
        self.assertFalse(self.work.exists())

    def test_synth_and_bad_float_master(self):
        source = self.fits('base.fits', adu=51)
        output = self.root / 'synth.fits'
        synth_master(source, output, 3597)
        pixels, header = fitsio.read_image(output)
        self.assertAlmostEqual(float(np.median(pixels)) * 65535, 3648, places=3)
        self.assertEqual(header['OFFSET'], 3647)
        self.assertIn(b'3597 ADU', output.read_bytes())
        fitsio.write_image(source, np.full((24, 30), 50, np.float32))
        with self.assertRaisesRegex(ValueError, 'Siril float32'):
            synth_master(source, output, 2)
        header, _ = fitsio.read_header(output)
        self.assertEqual(header['OFFSET'], 3647)

    def test_report_fail_and_redo_with_backup(self):
        self.write()
        with patch.dict(os.environ, PIPE_TEST_STACK_MISMATCH='1'):
            self.assertEqual(self.check_run(), 1)
        stem = f'{self.name}_linear'
        report = self.target / f'{stem}.md'
        self.assertTrue(report.read_text().splitlines()[0].startswith('**FAIL**：'))
        with redirect_stdout(StringIO()) as screen:
            self.assertEqual(run.status(self.name), 1)
        self.assertRegex(screen.getvalue(), r'publish\s+FAIL')
        self.assertTrue((self.work / 'work').is_dir())
        old = (self.target / f'{stem}.fits').read_bytes()
        self.stack['weight'] = 'wfwhm'
        self.write()
        with self.assertRaisesRegex(ValueError, '同名成品.*--redo stack'):
            self.check_run()
        self.assertEqual(self.check_run(redo='stack'), 0)
        self.assertFalse(report.read_text().splitlines()[0].startswith('**FAIL**：'))
        backup, = self.target.glob(f'{stem}.*.old.fits')
        self.assertEqual(backup.read_bytes(), old)
        self.assertFalse((self.work / 'work').exists())
        with redirect_stdout(StringIO()) as screen:
            self.assertEqual(run.status(self.name), 0)
        self.assertRegex(screen.getvalue(), r'publish\s+done')

    def test_merged_lightsets_qc_and_cleanup(self):
        self.create_set('other', 'Lights/M33', 'light', 2)
        self.lights['other'] = dict(self.lights['light'], frames='other')
        self.stack.update(lightsets=['light', 'other'], qc={'enabled': False})
        self.sets['light']['exclude'] = {self.sets['light']['files'][0]: '試拍'}
        self.write()
        self.assertEqual(self.check_run(keep_work=True), 0)
        state = json.loads((self.work / 'state.json').read_text())
        self.assertEqual(state['verify']['data']['channels']['RGB']['actual'], 6)
        self.assertIn('merge ../../calibrate/light/pp_light ../../calibrate/other/pp_light pp_lights',
                      (self.work / 'siril/register.ssf').read_text())
        self.assertNotIn('light_#01.fits', (self.work / 'inputs/files.csv').read_text())
        with redirect_stdout(StringIO()):
            run.clean(self.name, False)
            self.assertTrue((self.work / 'work').is_dir())
            run.clean(self.name, True)
        self.assertTrue((self.target / f'{self.name}_linear.fits').is_file())
        self.assertTrue((self.root / 'M33' / 'Masters' / self.name / 'dark.fits').is_file())
        self.assertFalse((self.work / 'work').exists())

    def test_target_name_with_space_runs_and_cleans(self):
        (self.root / 'M33').rename(self.root / 'Heart Nebula')
        self.night = self.root / 'Heart Nebula' / 'Raw' / self.name
        self.stack['target'] = 'Heart Nebula'
        self.write()
        label = f'Heart Nebula/{self.name}'
        with redirect_stdout(StringIO()):
            self.assertEqual(run.run(label, keep_work=True), 0)
        self.assertTrue((self.root / 'Heart Nebula/Stacks' / f'{self.name}_linear.fits').is_file())
        work = config.WORK / work_name('Heart Nebula') / self.name
        self.assertTrue((work / 'm33' / 'work').is_dir())
        for value in (label, str(self.night), f'{work.parent.name}/{self.name}'):
            self.assertEqual(run.resolve_work(value), work)
        with redirect_stdout(StringIO()):
            run.clean(label, True)
        self.assertFalse((work / 'm33' / 'work').exists())

    def test_work_names_stay_unique_and_inside_work(self):
        for name in ('M33', 'Sh2-155', '心狀星雲'):
            self.assertEqual(work_name(name), name)
        names = ['Heart Nebula', 'Heart_Nebula', 'Heart  Nebula', "Barnard's Loop", '..', '.siril']
        folders = [work_name(name) for name in names]
        self.assertEqual(len(set(folders)), len(names))
        for folder in folders:
            self.assertRegex(folder, ssf.TOKEN_RE)
            self.assertNotIn(folder, {'.', '..', '.siril'})

    def test_write_paths_reject_external_symlink(self):
        self.write()
        with patch.object(config, 'WORK', self.root.parent / 'pipe_test_outside'):
            with self.assertRaisesRegex(ValueError, 'PIPE_ROOT'):
                self.check_run(scripts_only=True)

    # 成品像素尺度只有一個定義：雙窄頻 = 序列實測尺度；drizzle = 原生 / scale；debayer = 原生。
    def report_scale_lines(self, combine, filter_name, drizzle_scale=None):
        self.lights['light']['filter'] = filter_name
        self.stack.pop('combine', None)
        self.stack.pop('drizzle', None)
        if combine == 'debayer':
            self.stack['combine'] = 'debayer'
        if drizzle_scale:
            self.stack['drizzle'] = dict(scale=drizzle_scale)
        self.write()
        import shutil
        shutil.rmtree(self.target, ignore_errors=True)
        self.assertEqual(self.check_run(redo='masters'), 0)
        channel = '_Ha' if combine == 'extract_haoiii' else ''
        text = (self.target / f'{self.name}{channel}_linear.md').read_text()
        return [line for line in text.splitlines() if '角秒／px' in line]

    def test_output_scale_by_recipe(self):
        from telescopes.backyard.rigs import RIGS
        native = RIGS['ZS73+2600']['native_scale_arcsec_px']
        cases = [('extract_haoiii', 'C1', None, native), ('drizzle', 'triband', 1.0, native),
                 ('drizzle', 'triband', 2.0, native / 2), ('debayer', 'none', None, native)]
        for combine, filter_name, scale, expected in cases:
            with self.subTest(combine=combine, scale=scale):
                lines = self.report_scale_lines(combine, filter_name, scale)
                joined = '\n'.join(lines)
                self.assertIn(f'成品像素 {expected:.5f} 角秒／px', joined)
                self.assertNotIn(f'{native / 2:.5f}', joined if expected != native / 2 else '')
                if combine == 'extract_haoiii':
                    self.assertIn(f'{2 * native:.5f} 角秒／px', joined)

    def test_frame_csv_background_units(self):
        """16 位元序列的背景已經是 ADU，不能再乘 65535；32 位元序列是正規化值。"""
        import csv
        from telescopes.backyard import qc
        base = dict(pos=0, lightset='l', display='a.fits', reg=True, fwhm=5.0, wfwhm=6.0, roundness=0.7,
                    nstars=100, rot_deg=0.0, decision='keep', reason='')
        path = self.root / 'frames.csv'
        qc.frame_csv(path, 's', 'Ha', [dict(base, bg=692.593), dict(base, pos=1, bg=692.593 / 65535)], 1.8)
        rows = list(csv.reader(path.open(encoding='utf-8')))
        header = rows[0]
        adu, norm = header.index('背景（原始 ADU）'), header.index('背景（Siril 正規化）')
        for row in rows[1:]:
            self.assertEqual(row[adu], '693')
            self.assertAlmostEqual(float(row[norm]), 692.593 / 65535, places=6)
