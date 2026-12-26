"""以合成檔案及暫存根目錄驗證轉檔、解星匯入、填答及搬移。"""

from contextlib import redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np

from telescopes.backyard import astrometry, config, fitsio, measure, siril
from telescopes.backyard.answer import answer
from telescopes.backyard.ingest import measure_raw_groups, raw_level
from telescopes.backyard.manifest import Draft
from telescopes.backyard.move import filter_draft_data, move, rename, split_draft, unmove
from telescopes.backyard.night import Night
from tests.backyard.test_ingest import IngestFixture, pipe_cli


class SirilTests(IngestFixture):
    def test_siril_error_excerpt_and_lint(self):
        executable = Path(os.environ['PIPE_SIRIL'])
        executable.write_text(
            '#!/bin/sh\n'
            'i=1\n'
            'while [ "$i" -le 25 ]; do echo "error $i"; i=$((i + 1)); done\n'
            'echo "RED ERROR from stderr" >&2\n'
            'exit 7\n',
            encoding='utf-8')
        executable.chmod(0o755)
        log_path = self.root / 'siril.log'
        code, log = siril.run_script(['close'], self.root, log_path, 5)
        self.assertEqual(code, 7)
        self.assertEqual(log_path.read_text(encoding='utf-8'), log)
        with self.assertRaisesRegex(siril.SirilError, 'RED ERROR from stderr') as failure:
            siril.require_success(code, log, log_path)
        self.assertNotIn('\nerror 1\n', str(failure.exception))
        self.assertEqual(len(str(failure.exception).splitlines()[1:]), 20)
        script, = self.root.glob('*.ssf')
        lines = script.read_text(encoding='utf-8').splitlines()
        self.assertEqual(lines[:2], ['requires 1.4.0', f'cd {self.root}'])
        self.assertEqual(lines[-1], 'close')
        for line in ('load relative.fits', 'load /tmp/source#01.fits',
                     'convert f -out=/tmp/invalid path', 'convert f -out=fits',
                     'platesolve -blindpos', 'close # 註解'):
            with self.subTest(line=line), self.assertRaises(siril.SirilError):
                siril.run_script([line], self.root, log_path, 5)

    def test_raw_cfa_classification_and_units(self):
        self.assertEqual(raw_level([510, 512, 514, 516], 512), (513, '相機原始標頭各位置中位數'))
        bottom, white = 2047, 16383
        dark = np.full((120, 120), bottom + 2, dtype=np.float32)
        dark[0, 0] = white
        flat = np.full_like(dark, 9000)
        light = flat.copy()
        light[:, 60:] = 3000
        for label, image, exposure in (('dark', dark, 30), ('bias', dark, 0.005),
                                       ('flat', flat, 1), ('light', light, 1)):
            with self.subTest(label=label):
                path = self.root / f'{label}.fits'
                values = (image.astype(np.int32) - 32768).astype('>i2')
                cards = [('SIMPLE', True), ('BITPIX', 16), ('NAXIS', 2), ('NAXIS1', 120), ('NAXIS2', 120),
                         ('BSCALE', 1), ('BZERO', 32768), ('BAYERPAT', 'RGGB')]
                header = ''.join(fitsio._card(k, v) for k, v in cards) + 'END'.ljust(80)
                path.write_bytes(header.ljust(fitsio.BLOCK).encode('ascii') + values.tobytes())
                sample = measure.pixel_stats(path, white, central=True, raw_black_adu=bottom, raw_cfa=True)
                self.assertEqual((sample['width'], sample['height']), (120, 120))
                self.assertEqual(sample['median_adu'], float(np.median(image)))
                self.assertEqual(measure.raw_kind(sample, bottom, white, exposure), label)
                self.assertAlmostEqual(sample['saturated_fraction'], int(label in {'dark', 'bias'}) / image.size)

    def cfa_fits(self, name, image):
        # 模擬 Siril 1.4.5 的 6D CR2 無去馬賽克轉檔：BITPIX=16、BZERO=32768、保留 BAYERPAT。
        height, width = image.shape
        path = self.root / name
        values = (image.astype(np.int32) - 32768).astype('>i2')
        cards = [('SIMPLE', True), ('BITPIX', 16), ('NAXIS', 2), ('NAXIS1', width), ('NAXIS2', height),
                 ('BSCALE', 1), ('BZERO', 32768), ('BAYERPAT', 'RGGB')]
        header = ''.join(fitsio._card(k, v) for k, v in cards) + 'END'.ljust(80)
        path.write_bytes(header.ljust(fitsio.BLOCK).encode('ascii') + values.tobytes())
        return path

    def test_colour_flat_is_flat_on_odd_tiles(self):
        # 彩色平場 R、G、B 差很多；中央九宮格每格 9 px（奇數），直接取中位數會在 R 和 G 之間跳，
        # 必須先合成 2×2 超像素才會判成平場。
        bottom, white = 2047, 16383
        image = np.empty((135, 135), dtype=np.float32)
        image[0::2, 0::2], image[0::2, 1::2], image[1::2, 0::2], image[1::2, 1::2] = 5000, 11000, 11000, 4000
        path = self.cfa_fits('colour_flat.fits', image)
        sample = measure.pixel_stats(path, white, central=True, raw_black_adu=bottom, raw_cfa=True)
        self.assertLess(sample['center_variation_fraction'], 0.01)
        self.assertEqual(measure.raw_kind(sample, bottom, white, 1), 'flat')

    def test_raw_kind_keyword_versus_image(self):
        bottom, white = 2047, 16383
        dark = np.full((120, 120), bottom + 2, dtype=np.float32)
        light = np.full((120, 120), 9000, dtype=np.float32)
        light[:, 60:] = 3000
        cases = [  # (資料夾關鍵字, 影像, 曝光秒, 預期類型, 預期 STOP)
            ('flatdark', dark, 2, 'flatdark', False),  # 影像看起來是暗場，同屬暗幀，關鍵字為準
            ('bias', dark, 2, 'bias', False),
            ('flat', light, 2, 'light', True),        # 資料夾寫平場、影像像光場：停下來問
            (None, dark, 2, 'dark', False),
        ]
        for named, image, exposure, expected, stop in cases:
            with self.subTest(named=named, expected=expected):
                path = self.cfa_fits(f'{named}_{expected}.fits', image)
                frames = [dict(path=str(self.root / f'IMG_{i}.CR2'), kind_name=named,
                               meta=dict(black_level=bottom, white_level=white, exposure_s=exposure))
                          for i in range(3)]
                group = dict(id='g', format='raw', camera='6D', kind=None, frames=frames, settings={})
                results = []
                with patch('telescopes.backyard.siril.convert_samples',
                           side_effect=lambda chosen, folder: {f['path']: path for f in chosen}):
                    measure_raw_groups([group], self.root, results)
                self.assertEqual(group['kind'], expected)
                codes = {(r['status'], r['code']) for r in results}
                self.assertEqual(('STOP', 'raw_kind_conflict') in codes, stop)
                if stop:
                    conflict, = [r for r in results if r['code'] == 'raw_kind_conflict']
                    self.assertTrue(conflict['message'].startswith('請核對資料夾或檔名'))

    def test_missing_coordinates_use_clean_link_and_import_wcs(self):
        original = self.fits('Light/Light_Target_#0001.fits', RA=None, DEC=None, adu=1000)
        seen = []

        def solve(commands, workdir, log, timeout):
            seen.extend(commands)
            self.assertEqual((workdir / 'frame.fits').resolve(), original)
            self.assertFalse(any('#' in line for line in commands))
            if '-localasnet' in commands[1]:
                return 1, 'The local astrometry.net solver was not found'
            path = Path(commands[2].split()[1])
            fitsio.write_image(path, np.ones((24, 30)), cards=[
                ('CRVAL1', 23.46), ('CRVAL2', 30.66), ('CTYPE1', 'RA---TAN'), ('CTYPE2', 'DEC--TAN'),
                ('CD1_1', -0.0005), ('CD1_2', 0), ('CD2_1', 0), ('CD2_2', 0.0005),
            ])
            return 0, 'Siril solve succeeded'

        with patch('telescopes.backyard.siril.run_script', side_effect=solve):
            plan, _ = self.run_ingest()
        group, = plan['groups']
        self.assertTrue(any('-localasnet -blindpos' in line for line in seen))
        self.assertEqual(group['target'], 'M33')
        self.assertEqual(group['plate_solution']['coordinate_system'], 'J2000')
        self.assertAlmostEqual(group['plate_solution']['pixel_scale_arcsec_px'], 1.8)

    def test_wcs_rejects_wrong_coordinate_system_and_unit(self):
        path = self.root / 'solved.fits'
        base = dict(CRVAL1=23.46, CRVAL2=30.66, CTYPE1='RA---TAN', CTYPE2='DEC--TAN',
                    CD1_1=-0.0005, CD1_2=0, CD2_1=0, CD2_2=0.0005)
        for wrong in (dict(EQUINOX=1950), dict(CUNIT1='rad'), dict(CRVAL2=-95)):
            with self.subTest(wrong=wrong):
                fitsio.write_image(path, np.zeros((12, 12)), cards=(base | wrong).items())
                with self.assertRaisesRegex(ValueError, 'J2000.*單位與正負號'):
                    astrometry.read_solution(path)

    def test_off_center_catalog_targets_are_selectable(self):
        self.fits('Light/Light_01.fits', RA=None, DEC=None, adu=350)
        solved = dict(ra_deg=311.66, dec_deg=46.47, coordinate_system='J2000',
                      pixel_scale_arcsec_px=5.25, width_px=5496, height_px=3670,
                      matrix_deg_px=[-5.25 / 3600, 0, 0, 5.25 / 3600], reference_px=[2748.5, 1835.5],
                      tested_rig=None, source='測試解星')
        with patch('telescopes.backyard.astrometry.solve_group', return_value=solved):
            plan, output = self.run_ingest()
        question, = [q for q in plan['questions'] if q['code'] == 'target']
        self.assertIsNone(plan['groups'][0]['target_match'])
        names = [item['name'] for item in question['options']]
        self.assertIn('NGC7000', names)
        self.assertIn('IC5070', names)
        distances = [item['distance_deg'] for item in plan['groups'][0]['field_targets']]
        self.assertEqual(distances, sorted(distances))
        answer(output, [f'{question["id"]}={chr(97 + names.index("NGC7000"))}'])
        draft, _ = self.draft(plan, output)
        self.assertEqual(next(iter(draft['STACKS'].values()))['target'], 'NGC7000')


class AnswerMoveTests(IngestFixture):
    def staged(self, *, bad_bin=True, retained=False):
        self.fits('M33_Light/Light_#0001.fits', adu=350)
        if bad_bin:
            self.fits('M33_Light/Light_#0002.fits', size=(10, 8), adu=350)
        self.fits('Dark/Dark_01.fits', IMAGETYP='Dark')
        self.fits('Flats/Flat_01.fits', IMAGETYP='Flat', EXPTIME=0.7, OFFSET=3647, adu=35000)
        self.library_file('BIAS_G100_O50.fits', 'bias', 0.001, 50, 10)
        if retained:
            (self.source / '留在原處.txt').write_text('拍攝紀錄', encoding='utf-8')
            self.fits('衍生.fits', STACKCNT=10)
        (self.source / 'M33_Light' / '.DS_Store').write_bytes(b'finder metadata')
        plan, output = self.run_ingest()
        qids = {item['code']: item['id'] for item in plan['questions']}
        return plan, output, qids

    def filled(self, *, retained=False):
        plan, output, ids = self.staged(retained=retained)
        _, _, stops = answer(output, [f'{ids["filter"]}=C1', f'{ids["site"]}=測試',
                                      f'{ids["binning_mismatch"]}=exclude:沒有 bin3 校正檔',
                                      f'{ids["flat_bias"]}=a'])
        self.assertEqual(stops, [])
        return plan, output

    def snapshot(self):
        return {path.relative_to(self.source): path.read_bytes() for path in self.source.rglob('*') if path.is_file()}

    def test_move_dry_run_and_placeholder_refusal(self):
        _, output, _ = self.staged()
        before = self.snapshot()
        with self.assertRaisesRegex(ValueError, '還有 <<填>>'):
            move(output, dry_run=True)
        self.assertEqual(self.snapshot(), before)
        self.assertFalse((self.root / 'M33' / 'Raw').exists())

    def test_move_blocks_unaccepted_stop_and_allows_accept_reason(self):
        plan, output, ids = self.staged()
        answer(output, [f'{ids["filter"]}=C1', f'{ids["site"]}=測試', f'{ids["flat_bias"]}=a'])
        path = output / plan['drafts'][0]
        draft = Draft(path)
        gid = next(gid for gid in draft.data['SETS'] if 'bin3' in gid)
        draft.data['SETS'][gid].update(binning=1, review='確認尺寸', exclude={})
        draft.data['LIGHTSETS'][gid]['dark'] = draft.data['LIGHTSETS'][gid.removesuffix('_bin3')]['dark']
        path.write_text(draft.render(), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'STOP binning_mismatch'):
            move(output, dry_run=True)
        draft = Draft(path)
        draft.data['accept'] = {'binning_mismatch': '已確認裁切來源'}
        path.write_text(draft.render(), encoding='utf-8')
        with redirect_stdout(StringIO()):
            move(output, dry_run=True)
        self.assertFalse((self.root / 'M33' / 'Raw').exists())

    def test_wrong_filter_reports_names_and_keeps_draft(self):
        plan, output, ids = self.staged()
        path = output / plan['drafts'][0]
        before = path.read_bytes()
        result = pipe_cli('answer', str(output), f'{ids["filter"]}=Cl')
        self.assertEqual(result.returncode, 2)
        self.assertIn('可用名稱：none、triband、C1', result.stderr)
        self.assertEqual(path.read_bytes(), before)

    def test_wrong_exposure_units_stop_move(self):
        plan, output = self.filled()
        draft = Draft(output / plan['drafts'][0])
        gid = next(gid for gid in draft.data['LIGHTSETS'])
        draft.data['SETS'][gid]['exposure_s'] *= 1000
        draft.path.write_text(draft.render(), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, '曝光單位是否把毫秒當成秒'):
            move(output, dry_run=True)

    def test_flat_and_dark_synthesis_are_written(self):
        plan, output = self.filled()
        draft = Draft(output / plan['drafts'][0])
        synth, = [entry['synth'] for entry in draft.data['MASTERS'].values() if 'synth' in entry]
        self.assertEqual((synth['base'], synth['add_adu']), ('master_library_BIAS_G100_O50', 3599))
        self.assertIn('synth=dict(', draft.source)
        self.assertIn('使用者回答（', draft.source)
        self.fits('M31_Light/Light_99.fits', RA=10.68, DEC=41.27, OFFSET=3647, adu=4000)
        plan, output = self.run_ingest()
        question, = [q for q in plan['questions'] if q['code'] == 'dark']
        answer(output, [f'{question["id"]}=a'])
        draft = Draft(output / plan['drafts'][0])
        synth, = [entry['synth'] for entry in draft.data['MASTERS'].values() if 'synth' in entry]
        self.assertIn('master_dark_', synth['base'])
        self.assertEqual(synth['add_adu'], 3599)

    def test_move_rejects_existing_different_file(self):
        _, output = self.filled()
        destination = self.root / 'M33/Raw/261130_ZS73+2600/Lights/M33/Light_#0001.fits'
        destination.parent.mkdir(parents=True)
        destination.write_text('不同內容', encoding='utf-8')
        before = self.snapshot()
        with self.assertRaisesRegex(ValueError, '同名檔的內容不同'):
            move(output)
        self.assertEqual(self.snapshot(), before)
        self.assertEqual(destination.read_text(encoding='utf-8'), '不同內容')
        self.assertFalse(config.MOVE_LOG.exists())

    def test_identical_existing_file_keeps_source(self):
        _, output = self.filled()
        origin = self.source / 'M33_Light/Light_#0001.fits'
        destination = self.root / 'M33/Raw/261130_ZS73+2600/Lights/M33/Light_#0001.fits'
        destination.parent.mkdir(parents=True)
        destination.write_bytes(origin.read_bytes())
        before = self.snapshot()
        with redirect_stdout(StringIO()):
            batch = move(output)
            unmove(batch)
        self.assertEqual(self.snapshot(), before)
        self.assertEqual(destination.read_bytes(), origin.read_bytes())
        self.assertIn('"kind": "duplicate"', config.MOVE_LOG.read_text())

    def test_move_dry_run_symlinks_and_exact_undo(self):
        _, output = self.filled()
        directory_link = self.root / 'project' / 'raw'
        directory_link.parent.mkdir()
        directory_link.symlink_to('../incoming')
        file_link = self.root / 'original_frame'
        file_link.symlink_to(self.source / 'M33_Light/Light_#0001.fits')
        before = self.snapshot()
        with redirect_stdout(StringIO()) as screen:
            move(output, dry_run=True)
            self.assertEqual(self.snapshot(), before)
            self.assertEqual(os.readlink(directory_link), '../incoming')
            self.assertFalse((self.root / 'M33' / 'Raw').exists())
            batch = move(output)
        self.assertIn('改指捷徑', screen.getvalue())
        night = self.root / 'M33/Raw/261130_ZS73+2600'
        self.assertEqual(directory_link.resolve(), night)
        self.assertEqual(file_link.resolve(), night / 'Lights/M33/Light_#0001.fits')
        self.assertFalse(self.source.exists())
        self.assertEqual((night / 'Lights/M33/Light_#0002.fits').read_bytes(),
                         before[Path('M33_Light/Light_#0002.fits')])
        self.assertFalse((night / 'Unsorted/Light_#0002.fits').exists())
        manifest = Draft(night / 'night.py').data
        excluded = next(group['exclude'] for group in manifest['SETS'].values() if group['exclude'])
        self.assertEqual(excluded, {'Light_#0002.fits': '沒有 bin3 校正檔'})
        self.assertTrue((night / 'night.py').is_file())
        records = [json.loads(line) for line in config.MOVE_LOG.read_text().splitlines()]
        self.assertEqual(records[-1]['event'], 'complete')
        self.assertTrue(all(record['batch'] == batch for record in records))
        with redirect_stdout(StringIO()):
            unmove(batch)
        self.assertEqual(self.snapshot(), before)
        self.assertEqual(os.readlink(directory_link), '../incoming')
        self.assertEqual(os.readlink(file_link), str(self.source / 'M33_Light/Light_#0001.fits'))
        self.assertFalse(night.exists())

    def test_move_unassigned_set_goes_to_unsorted(self):
        plan, output = self.filled()
        path = output / plan['drafts'][0]
        draft = Draft(path)
        gid = next(gid for gid in draft.data['SETS'] if 'bin3' in gid)
        del draft.data['SETS'][gid]
        path.write_text(draft.render(), encoding='utf-8')
        with redirect_stdout(StringIO()):
            move(output)
        night = self.root / 'M33/Raw/261130_ZS73+2600'
        self.assertTrue((night / 'Unsorted/Light_#0002.fits').is_file())
        self.assertTrue((night / 'Lights/M33/Light_#0001.fits').is_file())

    def test_move_retains_non_astronomy_and_derived_fits(self):
        _, output = self.filled(retained=True)
        before = self.snapshot()
        with redirect_stdout(StringIO()) as screen:
            batch = move(output)
        self.assertEqual(set(self.snapshot()), {Path('留在原處.txt'), Path('衍生.fits')})
        self.assertIn('留在原處', screen.getvalue())
        with redirect_stdout(StringIO()):
            unmove(batch)
        self.assertEqual(self.snapshot(), before)

    def test_move_rolls_back_after_rename_failure(self):
        _, output = self.filled()
        before = self.snapshot()

        def fail_one_movement(origin, destination):
            if origin.name == 'Light_#0001.fits' and destination.is_relative_to(self.root / 'M33/Raw'):
                raise OSError('測試注入的搬移失敗')
            rename(origin, destination)

        with redirect_stdout(StringIO()), patch('telescopes.backyard.move.rename', side_effect=fail_one_movement):
            with self.assertRaisesRegex(ValueError, '已還原'):
                move(output)
        self.assertEqual(self.snapshot(), before)
        self.assertFalse((self.root / 'M33/Raw/261130_ZS73+2600').exists())
        records = [json.loads(line) for line in config.MOVE_LOG.read_text().splitlines()]
        self.assertEqual(records[-1]['event'], 'rolled_back')

    def two_targets(self, exposure):
        """同一晚的 M33（30 秒）與 NGC1499，兩者共用平場與偏壓，曝光不同時各有自己的暗場。"""
        self.fits('M33_Light/Light_#0001.fits', adu=500)
        self.fits('Cal_Light/Light_#0001.fits', RA=60.8, DEC=36.4, EXPTIME=exposure, adu=500)
        self.fits('Flats/Flat_#0001.fits', IMAGETYP='Flat Frame', EXPTIME=.5, adu=32000)
        for seconds in {30, exposure}:
            self.fits(f'Darks/Dark_{seconds}s.fits', IMAGETYP='Dark Frame', EXPTIME=seconds)
        self.fits('Biases/Bias_#0001.fits', IMAGETYP='Bias Frame', EXPTIME=0.001)
        plan, output = self.run_ingest()
        replies = dict(filter='none', site='測試')
        _, _, stops = answer(output, [f'{q["id"]}={replies[q["code"]]}' for q in plan['questions']])
        self.assertEqual(stops, [])
        return output

    def test_move_gives_each_target_only_its_own_darks(self):
        output = self.two_targets(60)
        before = self.snapshot()
        with redirect_stdout(StringIO()):
            batch = move(output)
        for target, seconds in (('M33', 30), ('NGC1499', 60)):
            path = self.root / target / 'Raw/261130_ZS73+2600'
            self.assertEqual([p.name for p in (path / 'Darks').iterdir()], [f'Dark_{seconds}s.fits'])
            self.assertTrue((path / 'Flats/Flat_#0001.fits').is_file())
            self.assertTrue((path / 'Biases/Bias_#0001.fits').is_file())
            night = Night(path)
            night.check()
            night.stack(next(iter(night.stacks)))
        with redirect_stdout(StringIO()):
            unmove(batch)
        self.assertEqual(self.snapshot(), before)

    def test_failed_calibration_copy_is_rolled_back(self):
        output = self.two_targets(30)
        before = self.snapshot()

        def disk_full(_source, destination):
            Path(destination).write_bytes(b'partial')
            raise OSError(28, 'No space left on device')

        with redirect_stdout(StringIO()), patch('telescopes.backyard.move.sys.platform', 'linux'), \
                patch('telescopes.backyard.move.shutil.copy2', side_effect=disk_full):
            with self.assertRaisesRegex(ValueError, '已還原'):
                move(output)
        self.assertEqual(self.snapshot(), before)
        self.assertFalse((self.root / 'M33').exists())
        self.assertFalse((self.root / 'NGC1499').exists())

    def test_borrowed_master_points_to_target_that_owns_it(self):
        lender = dict(
            SETS=dict(a=dict(kind='light'), b=dict(kind='light'), dark_a=dict(kind='dark'), dark_b=dict(kind='dark'),
                      spare=dict(kind='flat')),
            MASTERS=dict(ma=dict(kind='dark', frames='dark_a'), mb=dict(kind='dark', frames='dark_b')),
            LIGHTSETS=dict(a=dict(frames='a', dark='ma'), b=dict(frames='b', dark='mb')),
            STACKS=dict(a=dict(target='M33', lightsets=['a']), b=dict(target='M31', lightsets=['b'])))
        tables, owners = split_draft(lender, dict(a='M33', b='M31'), ['M33', 'M31'])
        self.assertEqual(owners, dict(a='M33', b='M31', dark_a='M33', dark_b='M31', spare='M33'))
        self.assertEqual(tables['M31']['SETS'], {'b', 'dark_b'})
        borrower = dict(
            SETS=dict(c=dict(kind='light')),
            MASTERS=dict(mb=dict(kind='dark', frames='dark_b', source_manifest='night_1.py')),
            LIGHTSETS=dict(c=dict(frames='c', dark='mb')), STACKS=dict(c=dict(target='M45', lightsets=['c'])))
        tables, _ = split_draft(borrower, dict(c='M45'), ['M45'])
        roots = {('night_1.py', sid): self.root / owner / 'Raw/night1' for sid, owner in owners.items()}
        filtered = filter_draft_data(borrower, tables['M45'], self.root / 'M45/Raw/night2', roots)
        self.assertEqual(filtered['MASTERS']['mb']['source_manifest'], '../../../M31/Raw/night1/night.py')
        self.assertEqual(borrower['MASTERS']['mb']['source_manifest'], 'night_1.py')

    def test_move_splits_multitarget_night_with_shared_calibrations(self):
        self.fits('M33_Light/Light_#0001.fits', RA=23.29, DEC=29.89, OFFSET=50, adu=500)
        self.fits('Cal_Light/Light_#0001.fits', RA=60.8, DEC=36.4, OFFSET=50, adu=500)
        self.fits('Flats/Flat_#0001.fits', IMAGETYP='Flat Frame', EXPTIME=.5, OFFSET=50, adu=32000)
        self.fits('Darks/Dark_#0001.fits', IMAGETYP='Dark Frame', EXPTIME=30, OFFSET=50, adu=51)
        self.fits('FlatDarks/Bias_#0001.fits', IMAGETYP='Bias Frame', EXPTIME=0.001, OFFSET=50, adu=51)
        plan, output = self.run_ingest()
        answers = []
        for q in plan['questions']:
            if q['code'] == 'filter':
                answers.append(f'{q["id"]}=none')
            elif q['code'] == 'site':
                answers.append(f'{q["id"]}=測試')
            elif q['code'] == 'target':
                answers.append(f'{q["id"]}=NGC1499')
            elif q['code'] == 'flat_bias':
                answers.append(f'{q["id"]}=a')
        _, _, stops = answer(output, answers)
        self.assertEqual(stops, [])
        before = self.snapshot()
        with redirect_stdout(StringIO()):
            batch = move(output)
        m33_night = self.root / 'M33/Raw/261130_ZS73+2600'
        ngc_night = self.root / 'NGC1499/Raw/261130_ZS73+2600'
        for night_dir, target_name in ((m33_night, 'M33'), (ngc_night, 'NGC1499')):
            self.assertTrue((night_dir / 'night.py').is_file())
            self.assertTrue((night_dir / f'Lights/{target_name}/Light_#0001.fits').is_file())
            self.assertTrue((night_dir / 'Flats/Flat_#0001.fits').is_file())
            self.assertTrue((night_dir / 'Darks/Dark_#0001.fits').is_file())
            self.assertTrue((night_dir / 'Biases/Bias_#0001.fits').is_file())
            data = Draft(night_dir / 'night.py').data
            self.assertEqual({s['target'] for s in data['STACKS'].values()}, {target_name})
        self.assertFalse(self.source.exists())
        with redirect_stdout(StringIO()):
            unmove(batch)
        self.assertEqual(self.snapshot(), before)
        self.assertFalse((self.root / 'M33').exists())
        self.assertFalse((self.root / 'NGC1499').exists())
