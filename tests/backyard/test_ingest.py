"""使用合成 FITS 與 TIFF 標頭驗證唯讀盤點。"""

import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from telescopes.backyard.rigs import CAMERAS
from telescopes.backyard import config, fitsio, limits
from telescopes.backyard.exif import read_exif
from telescopes.backyard.headers import read_meta
from telescopes.backyard.ingest import ingest, time_info
from telescopes.backyard.measure import inferred_binning, pixel_stats, sample_frames
from telescopes.backyard.targets import angular_distance_deg, load_targets, match_target, normalize_name

REPO_ROOT = Path(__file__).resolve().parents[2]
PIPELINE = REPO_ROOT / 'telescopes' / 'backyard'
NOW = datetime(2026, 12, 7, tzinfo=timezone.utc)


def pipe_cli(*args):
    return subprocess.run([sys.executable, '-B', '-m', 'telescopes.backyard', *args], cwd=REPO_ROOT,
                          capture_output=True, text=True)


class IngestFixture(unittest.TestCase):
    def setUp(self):
        workspace = TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name).resolve()
        self.source = self.root / 'incoming'
        self.source.mkdir()
        self.library = self.root / 'DarkLibrary'
        self.library.mkdir()
        (self.library / 'index.csv').write_text(
            'file,type,camera,exposure_s,gain,offset,bin,temp_setpoint_c\n', encoding='utf-8')
        environment = patch.dict(os.environ, PIPE_ROOT=str(self.root), PIPE_SIRIL=str(self.root / 'siril-cli'))
        environment.start()
        self.addCleanup(environment.stop)
        paths = patch.multiple(config, ROOT=self.root, WORK=self.root / 'Work',
                               DARKLIB=self.library, MOVE_LOG=self.root / 'Work' / 'move_journal.jsonl',
                               SIRIL_CLI=self.root / 'siril-cli', SIRIL_PREFERENCES=self.root / 'config.ini')
        paths.start()
        self.addCleanup(paths.stop)
        camera = patch.dict(CAMERAS['ATR2600C'], {'width': 30, 'height': 24})
        camera.start()
        self.addCleanup(camera.stop)

    def fits(self, path, *, adu=51, size=(30, 24), saturated=False, **cards):
        settings = {
            'IMAGETYP': 'Light Frame', 'EXPTIME': 30, 'GAIN': 100, 'OFFSET': 50,
            'XBINNING': 1, 'CCD-TEMP': -10, 'SET-TEMP': -10, 'DATE-OBS': '2026-11-30T15:25:00',
            'INSTRUME': 'ToupTek ATR2600C', 'FOCALLEN': 430, 'RA': 23.29, 'DEC': 29.89,
        }
        settings.update(cards)
        output = self.source / path
        output.parent.mkdir(parents=True, exist_ok=True)
        width, height = size
        data = np.full((height, width), adu / 65535, dtype=np.float32)
        if saturated:
            data[0, 0] = 1
        fitsio.write_image(output, data, cards=[(key, value) for key, value in settings.items() if value is not None])
        return output

    def run_ingest(self, path=None):
        plan, output = ingest(path or self.source, now=NOW)
        self.assertEqual(plan, json.loads((output / 'plan.json').read_text(encoding='utf-8')))
        return plan, output

    def results(self, plan, code):
        return [result for result in plan['checks'] if result['code'] == code]

    def draft(self, plan, output):
        path = output / plan['drafts'][0]
        source = path.read_text(encoding='utf-8')
        manifest = {}
        exec(compile(source, str(path), 'exec'), manifest)
        return manifest, source

    def library_file(self, filename, kind, exposure, offset, temp):
        path = self.library / filename
        path.touch()
        with (self.library / 'index.csv').open('a', encoding='utf-8', newline='') as stream:
            csv.writer(stream).writerow([filename, kind, 'ToupTek ATR2600C', exposure, 100, offset, 1, temp])
        return path


class IngestTests(IngestFixture):
    def test_folder_offset_ranges_and_cross_folder_changes(self):
        for name, offset in [('01', 50), ('02', 50), ('03', 3647), ('04', 3647)]:
            self.fits(f'Lights/Light_{name}.fits', OFFSET=offset)
        self.fits('Flats/Flat_01.fits', IMAGETYP='Flat', OFFSET=3647, adu=35000)
        plan, _ = self.run_ingest()
        changed = [result for result in self.results(plan, 'settings_changed') if result['field'] == 'offset']
        self.assertEqual({entry['scope'] for entry in changed}, {'folder', 'night'})
        self.assertIn('是不是拍到一半改了設定', changed[0]['message'])
        self.assertEqual([(entry['value'], entry['ranges'][0]['count']) for entry in changed[0]['values']],
                         [(50, 2), (3647, 2)])
        self.assertEqual(changed[0]['values'][0]['ranges'][0]['last'], 'Light_02.fits')
        self.assertIn('Flat_01.fits', changed[1]['message'])

    def test_wrong_binning_infers_three_and_flags_draft(self):
        path = self.fits('Lights/Light_01.FTS', size=(10, 8))
        plan, output = self.run_ingest(path)
        result, = self.results(plan, 'binning_mismatch')
        self.assertEqual(result['status'], 'STOP')
        self.assertEqual(result['inferred_binning'], 3)
        self.assertIn('標頭的 XBINNING 可能是錯的', result['message'])
        draft = (output / plan['drafts'][0]).read_text(encoding='utf-8')
        self.assertIn("binning='<<填>>'", draft)
        self.assertEqual(inferred_binning(2064, 1386, {'width': 6224, 'height': 4168}), 3)
        self.assertIsNone(inferred_binning(2064, 1440, {'width': 6224, 'height': 4168}))

    def test_light_mislabeled_dark_and_matching_bias_baseline(self):
        self.fits('Biases/Bias_01.fits', adu=53, IMAGETYP='Bias Frame', EXPTIME=0.0001)
        self.fits('Lights/Light_01.fits', adu=140, saturated=True, IMAGETYP='Dark Frame')
        plan, output = self.run_ingest()
        result, = self.results(plan, 'dark_type')
        self.assertEqual(result['status'], 'STOP')
        self.assertIn('被標成 Dark 的 light', result['message'])
        self.assertEqual(result['excess_adu'], 87)
        conflict, = self.results(plan, 'kind_conflict')
        self.assertEqual((conflict['kind_header'], conflict['kind_name']), ('Dark Frame', 'light'))
        check_doc = (output / 'check.md').read_text(encoding='utf-8')
        self.assertLess(check_doc.index('## STOP'), check_doc.index('## WARN'))

    def test_warn_and_stop_flat_levels(self):
        self.fits('TwilightFlats/01.fit', adu=59000, IMAGETYP=None, EXPTIME=0.5)
        self.fits('TwilightFlats/02.fit', adu=52000, IMAGETYP='Flat', EXPTIME=0.6)
        self.fits('TwilightFlats/03.fit', adu=16000, IMAGETYP='Flat', EXPTIME=0.7)
        self.fits('TwilightFlats/04.fit', adu=33000, IMAGETYP='Flat', EXPTIME=0.8)
        plan, _ = self.run_ingest()
        levels = {item['groups'][0]: item for item in self.results(plan, 'flat_level')}
        self.assertEqual([levels[group['id']]['status'] for group in plan['groups']], ['STOP', 'WARN', 'WARN', 'OK'])
        first = levels[plan['groups'][0]['id']]
        self.assertGreater(first['fraction'], 0.85)
        self.assertIn('Siril 正規化', first['message'])

    def test_single_saturated_flat_stops_sampled_group(self):
        for index, adu in enumerate((32000, 59500, 31000)):
            self.fits(f'Flats/Flat_{index}.fit', adu=adu, IMAGETYP='Flat', EXPTIME=0.5)
        plan, _ = self.run_ingest()
        result, = self.results(plan, 'flat_level')
        self.assertEqual(result['status'], 'STOP')
        self.assertLess(result['fraction'], 0.75)
        self.assertGreater(result['fraction_range'][1], 0.85)

    def test_integer_scale_and_estimated_offset(self):
        image = self.fits('Darks/Dark_01.fit', adu=42, OFFSET=40, IMAGETYP='Dark')
        header, data_start = fitsio.read_header(image)
        shape = (header['NAXIS2'], header['NAXIS1'])
        content = image.read_bytes()
        block = content[:data_start].replace(fitsio._card('BITPIX', -32).encode(),
                                             fitsio._card('BITPIX', 16).encode())
        end = next(pos for pos in range(0, len(block), 80) if block[pos:pos + 8] == b'END     ')
        cards = (fitsio._card('BZERO', 32768) + fitsio._card('BSCALE', 2)).encode()
        block = block[:end] + cards + block[end:-len(cards)]
        payload = np.full(shape, (42 - 32768) // 2, dtype='>i2').tobytes()
        image.write_bytes(block + payload + b'\0' * (-len(payload) % fitsio.BLOCK))
        self.assertEqual(pixel_stats(image, 65535)['median_adu'], 42)
        plan, _ = self.run_ingest()
        result, = self.results(plan, 'pedestal')
        self.assertEqual(result['status'], 'OK')
        self.assertIn('估計值', result['message'])

    def test_night_boundary_and_invalid_clocks(self):
        self.fits('Lights/Light_01.fit', **{'DATE-OBS': '2026-11-30T15:25:00'})
        self.fits('Lights/Light_02.fit', **{'DATE-OBS': '2026-11-30T20:00:00'})
        self.fits('Lights/Light_03.fit', **{'DATE-OBS': '2000-01-01T03:25:00'})
        self.fits('Lights/Light_04.fit', **{'DATE-OBS': '2099-01-01T03:25:00'})
        plan, _ = self.run_ingest()
        by_name = {Path(frame['path']).name: frame for group in plan['groups'] for frame in group['frames']}
        self.assertEqual(by_name['Light_01.fit']['local'], '2026-11-30T23:25:00+08:00')
        self.assertEqual(by_name['Light_02.fit']['local'], '2026-12-01T04:00:00+08:00')
        self.assertEqual(by_name['Light_01.fit']['night'], '261130')
        self.assertEqual(by_name['Light_02.fit']['night'], '261130')
        self.assertNotEqual(by_name['Light_01.fit']['group'], by_name['Light_02.fit']['group'])
        self.assertIsNone(by_name['Light_03.fit']['night'])
        self.assertIsNone(by_name['Light_04.fit']['night'])
        self.assertTrue(any('相機時鐘可能不準' in result['message'] for result in plan['checks']))
        meta = {'date_obs_utc': None, 'local_time': '2026-12-01T12:00:00'}
        self.assertEqual(time_info(meta, NOW)[2], '261201')

    def test_invalid_clock_attaches_only_nearby_flat(self):
        # 相機時鐘不準（2000 年）時拍攝晚算不出來；平場和光場的相機時間相隔不到 SESSION_GAP_H 才算同一晚。
        for name, stamp in [('01', '2000-01-01T13:00:00'), ('02', '2000-01-01T14:00:00')]:
            self.fits(f'Lights/Light_{name}.fit', **{'DATE-OBS': stamp})
        flat = self.fits('Flats/Flat_01.fit', IMAGETYP='Flat', EXPTIME=0.7, adu=30000,
                         **{'DATE-OBS': '2000-01-01T15:30:00'})
        plan, output = self.run_ingest()
        attached, = self.results(plan, 'calibration_clock')
        self.assertIn('90 分鐘', attached['message'])
        self.assertNotIn('flat', [q['code'] for q in plan['questions']])
        manifest, _ = self.draft(plan, output)
        light, = manifest['LIGHTSETS'].values()
        self.assertEqual(light['flat'], 'master_flat_0.7s_G100_O50')
        self.assertIn('night', [q['code'] for q in plan['questions']])

        flat.unlink()
        self.fits('Flats/Flat_01.fit', IMAGETYP='Flat', EXPTIME=0.7, adu=30000,
                  **{'DATE-OBS': '2000-01-02T02:00:00'})
        plan, _ = self.run_ingest()
        self.assertEqual(self.results(plan, 'calibration_clock'), [])
        self.assertIn('flat', [q['code'] for q in plan['questions']])

    def test_targets_coordinate_validation_priority_and_catalog(self):
        self.fits('Lights/Light_01.fit')
        self.fits('Lights/Light_02.fit', EQUINOX=1950)
        self.fits('Lights/Light_03.fit', DEC=129)
        plan, _ = self.run_ingest()
        self.assertEqual(plan['targets'], ['M33'])
        self.assertTrue(any('J2000' in item['reason'] for item in plan['questions'] if item['code'] == 'target'))
        self.assertTrue(any('正負號' in item['reason'] for item in plan['questions'] if item['code'] == 'target'))
        _, catalog, _ = load_targets()
        entries = {item['name']: item for item in catalog}
        self.assertEqual(len(catalog), 150)
        self.assertEqual(entries['IC1396']['size_arcmin'], 170)
        self.assertEqual(entries['IC1396A']['size_arcmin'], 14)
        self.assertEqual(normalize_name('ic 1396a'), 'IC1396A')
        self.assertEqual({entry['name'] for entry in catalog if entry['name'][1:].isdigit() and entry['name'].startswith('M')},
                         {f'M{i}' for i in range(1, 111)})
        custom = {'name': 'NGC598', 'ra_deg': 24.0, 'dec_deg': 30.0}
        self.assertEqual(match_target(23.29, 29.89, [custom], catalog)['source'], 'target.json')
        self.assertAlmostEqual(angular_distance_deg(359.9, 0, 0.1, 0), 0.2)
        self.assertEqual(normalize_name('Sh 2 - 0240'), 'Sh2-240')

    def test_ambiguous_rig_is_a_question(self):
        self.fits('Lights/Light_01.fits', FOCALLEN=431)
        overlap = dict(camera='ATR2600C', optics='FL80s')
        with patch.dict('telescopes.backyard.ingest.RIGS', {'FL80s+2600': overlap}):
            self.fits('Lights/Light_02.fits', FOCALLEN=440)
            plan, _ = self.run_ingest()
        groups = {group['rig']: group for group in plan['groups']}
        self.assertIn('ZS73+2600', groups)
        self.assertEqual(groups[None]['rig_candidates'], ['ZS73+2600', 'FL80s+2600'])
        question, = [item for item in plan['questions'] if item['code'] == 'rig']
        self.assertIn('FL80s+2600', question['reason'])

    def test_temperature_and_exposure_mismatches_split_drafts(self):
        self.fits('Lights/Light_01.fit', FILTER='C1')
        self.fits('Lights/Light_02.fit', EXPTIME=30000, FILTER='C1')
        self.fits('Darks/Dark_01.fit', IMAGETYP='Dark', **{'CCD-TEMP': -4})
        plan, output = self.run_ingest()
        self.assertTrue(any(result['status'] == 'WARN' and result['delta_c'] == 6
                            for result in self.results(plan, 'temperature_match')))
        self.assertTrue(any('毫秒當成秒' in item['message'] for item in self.results(plan, 'settings_changed')))
        self.assertEqual(len(self.results(plan, 'mixed_light_settings')), 1)
        path = output / 'night_261130_ZS73+2600.py'
        source = path.read_text(encoding='utf-8')
        manifest = {}
        exec(compile(source, str(path), 'exec'), manifest)
        self.assertEqual(len(manifest['LIGHTSETS']), 2)
        self.assertTrue(all(len(stack['lightsets']) == 1 for stack in manifest['STACKS'].values()))
        self.assertIn('不可與不同 GAIN、ISO、曝光的組混用 noise 加權', source)
        self.assertIn('來源為 FITS FILTER', source)
        self.assertEqual(manifest['SITE'], '<<填>>')

    def test_dark_library_uses_setpoint_instead_of_measured_temperature(self):
        self.fits('Lights/Light_01.fit', **{'SET-TEMP': -10, 'CCD-TEMP': -7})
        master = self.library_file('dark.fit', 'dark', 30, 50, -12)
        self.library_file('outside.fit', 'dark', 30, 50, -13)
        plan, output = self.run_ingest()
        self.assertEqual(plan['groups'][0]['dark_library']['candidates'], [str(master)])
        self.assertIn('來源為暗場資料庫索引', (output / plan['drafts'][0]).read_text(encoding='utf-8'))

    def test_exposure_tolerance_does_not_chain_groups(self):
        for index, exposure in enumerate((0.684812, 0.693397, 0.684526, 0.72)):
            self.fits(f'TwilightFlats/Flat_{index}.fit', IMAGETYP='Flat', adu=30000, EXPTIME=exposure)
        plan, output = self.run_ingest()
        first, second = plan['groups']
        self.assertEqual((first['id'], first['count']), ('flat_0.685s_G100_O50', 3))
        self.assertEqual(first['exposure_range_s'], [0.684526, 0.693397])
        self.assertEqual(second['count'], 1)
        manifest, draft = self.draft(plan, output)
        self.assertEqual(manifest['SETS'][first['id']]['exposure_s'], 0.684812)
        self.assertIn('組內範圍 0.684526–0.693397 秒', draft)
        self.assertTrue(limits.exposure_matches(100, 103))
        self.assertFalse(limits.exposure_matches(100, 103.001))

    def test_calibration_moves_to_nearest_light_night_within_one_week(self):
        self.fits('Lights/Light_near.fit', **{'DATE-OBS': '2026-11-30T15:25:00'})
        self.fits('Lights/Light_far.fit', **{'DATE-OBS': '2026-11-26T15:25:00'})
        self.fits('Darks/Dark_near.fit', IMAGETYP='Dark', **{'DATE-OBS': '2026-11-29T02:00:00'})
        self.fits('Darks/Dark_far.fit', IMAGETYP='Dark', **{'DATE-OBS': '2026-11-18T15:00:00'})
        plan, output = self.run_ingest()
        self.assertEqual(plan['nights'], ['261118', '261126', '261130'])
        destinations = {group['capture_night']: group['night'] for group in plan['groups'] if group['kind'] == 'dark'}
        self.assertEqual(destinations, {'261118': '261118', '261128': '261130'})
        for path in [output / 'check.md', output / 'night_261130_ZS73+2600.py']:
            self.assertIn('拍攝晚 261128，歸給 261130', path.read_text(encoding='utf-8'))

    def test_local_dark_and_flat_dark_avoid_reading_library(self):
        self.fits('Lights/Light_01.fit', EXPTIME=180, **{'SET-TEMP': None, 'CCD-TEMP': -9.5})
        self.fits('Darks/Dark_01.fit', IMAGETYP='Dark', EXPTIME=180, **{'SET-TEMP': None})
        self.fits('Flats/Flat_01.fit', IMAGETYP='Flat', EXPTIME=0.685, adu=30000)
        self.fits('Biases/Bias_01.fit', IMAGETYP='Bias', EXPTIME=0.0001)
        self.fits('FlatDarks/FlatDark_01.fit', IMAGETYP='Flat Dark', EXPTIME=0.685)
        with patch('telescopes.backyard.calibration.library_entries') as library:
            plan, output = self.run_ingest()
        library.assert_not_called()
        manifest, text = self.draft(plan, output)
        lights = manifest['LIGHTSETS']['light_M33_180s']
        self.assertEqual(lights['dark'], 'master_dark_180s_G100_O50')
        self.assertEqual(lights['flat'], 'master_flat_0.685s_G100_O50')
        self.assertEqual(manifest['MASTERS'][lights['flat']]['calibrate_with'], 'master_flatdark_0.685s_G100_O50')
        self.assertIn('master_bias_0.0001s_G100_O50', manifest['MASTERS'])
        self.assertEqual(manifest['STACKS']['stack_M33']['recipe'], 'auto')
        self.assertEqual(manifest['SETS']['light_M33_180s']['temp_set_c'], -10)
        self.assertNotIn('iso', manifest['SETS']['light_M33_180s'])
        self.assertIn('由 CCD-TEMP 推估', text)
        self.assertIn('同晚唯一平場', text)
        self.assertEqual([q['code'] for q in plan['questions']], ['filter', 'site'])

    def test_library_bias_and_multiple_flats(self):
        self.fits('M33_Light/Light_01.fit')
        self.fits('Flats/Flat_01.fit', IMAGETYP='Flat', EXPTIME=0.7, adu=30000)
        self.fits('Flats/Flat_02.fit', IMAGETYP='Flat', EXPTIME=0.8, adu=30000)
        bias = self.library_file('bias.fit', 'bias', '', 50, -12)
        self.library_file('wrong_offset.fit', 'bias', 0, 3647, -10)
        self.library_file('wrong_temp.fit', 'bias', 0, 50, -13)
        plan, output = self.run_ingest()
        manifest, _ = self.draft(plan, output)
        masters = manifest['MASTERS']
        for mid in ('master_flat_0.7s_G100_O50', 'master_flat_0.8s_G100_O50'):
            self.assertEqual(masters[masters[mid]['calibrate_with']]['path'], str(bias))
        light = manifest['LIGHTSETS']['light_M33_30s']
        self.assertEqual(light['flat'], '<<填>>')
        item, = [q for q in plan['questions'] if q['code'] == 'flat']
        self.assertIn('flat_0.7s_G100_O50', item['reason'])
        self.assertIn('flat_0.8s_G100_O50', item['reason'])

    def test_synthesis_choices_merge_with_historical_note(self):
        self.fits('Lights/Light_01.fit', OFFSET=3647)
        self.fits('Lights/Light_02.fit', OFFSET=3647, RA=60.8, DEC=36.4)
        self.fits('Darks/Dark_01.fit', IMAGETYP='Dark')
        (self.source / 'NOTES.md').write_text('- dark = offset-50 master dark + 3597 ADU\n', encoding='utf-8')
        plan, output = self.run_ingest()
        question, = [q for q in plan['questions'] if q['code'] == 'dark']
        self.assertEqual(len(question['groups']), 2)
        self.assertEqual([entry['action'] for entry in question['options']], ['synthesize', 'exclude', 'capture'])
        self.assertEqual(question['options'][0]['add_adu'], 3599)
        text = (output / 'questions.md').read_text(encoding='utf-8')
        self.assertIn('3650 − 51 = 3599 ADU', text)
        self.assertIn('實測採用 3597 ADU', text)

    def test_draft_placeholders_unknown_camera_and_readonly_scan(self):
        original = self.fits('Lights/Light_01.fit', INSTRUME='ATR2600C-typo', FILTER=None, **{'SET-TEMP': None})
        self.fits('Stacks/master.fit', STACKCNT=10)
        note = self.source / 'note.txt'
        note.write_text('拍攝紀錄', encoding='utf-8')
        before = [(p, p.stat().st_mtime_ns, p.read_bytes()) for p in self.source.rglob('*') if p.is_file()]
        plan, output = self.run_ingest()
        path = output / plan['drafts'][0]
        source = path.read_text(encoding='utf-8')
        manifest = {}
        exec(compile(source, str(path), 'exec'), manifest)
        self.assertEqual(manifest['RIG'], '<<填>>')
        self.assertEqual(manifest['SETS']['light_M33_30s']['dir'], 'Lights/M33/')
        self.assertEqual(manifest['SETS']['light_M33_30s']['files'], [original.name])
        self.assertEqual(manifest['SETS']['light_M33_30s']['filter'], '<<填>>')
        self.assertIn('FILTER', (output / 'questions.md').read_text(encoding='utf-8'))
        self.assertEqual(len(plan['derived_fits']), 1)
        self.assertEqual(plan['non_astronomy'], [str(note)])
        self.assertEqual(before, [(p, p.stat().st_mtime_ns, p.read_bytes()) for p in self.source.rglob('*') if p.is_file()])
        self.assertEqual(output.parent, config.WORK / 'ingest')

    def test_samples_cover_group_and_truncated_fits_stops(self):
        self.assertEqual(sample_frames(list(range(13))), [0, 3, 6, 9, 12])
        self.assertEqual(len(sample_frames(list(range(20)))), limits.SAMPLE_FRAMES)
        image = self.fits('Lights/Light_01.fit')
        image.write_bytes(image.read_bytes()[:fitsio.BLOCK + 4])
        plan, _ = self.run_ingest()
        result, = self.results(plan, 'pixel_read')
        self.assertEqual(result['status'], 'STOP')

    def test_dng_ifd0_and_exif_tags(self):
        path = self.source / 'Lights' / 'raw.DNG'
        path.parent.mkdir()
        tiff = bytearray(b'II*\0\x08\0\0\0')
        model_offset, exif_offset, rational_offset, time_offset = 200, 240, 300, 320
        tags = [
            (0x0100, 4, 1, struct.pack('<I', 4224)), (0x0101, 4, 1, struct.pack('<I', 3024)),
            (0x0110, 2, 10, struct.pack('<I', model_offset)), (0x8769, 4, 1, struct.pack('<I', exif_offset)),
            (0x829A, 5, 1, struct.pack('<I', rational_offset)), (0x8827, 3, 1, struct.pack('<Hxx', 400)),
            (0x828E, 1, 4, bytes([2, 1, 1, 0])), (0xC61A, 3, 1, struct.pack('<Hxx', 528)),
            (0xC61D, 3, 1, struct.pack('<Hxx', 4095)),
        ]

        def write_ifd(items):
            tiff.extend(struct.pack('<H', len(items)))
            for key, typ, count, data in items:
                tiff.extend(struct.pack('<HHI', key, typ, count) + data)
            tiff.extend(bytes(4))

        def pad(offset):
            tiff.extend(bytes(offset - len(tiff)))

        write_ifd(tags)
        pad(model_offset)
        tiff.extend(b'iPhone 17\0')
        pad(exif_offset)
        write_ifd([(0x9003, 2, 20, struct.pack('<I', time_offset))])
        pad(rational_offset)
        tiff.extend(struct.pack('<II', 1, 2))
        pad(time_offset)
        tiff.extend(b'2026:11:30 23:25:00\0')
        path.write_bytes(tiff)
        info = read_exif(path)
        self.assertEqual((info['exposure_s'], info['iso'], info['bayerpat']), (0.5, 400, 'BGGR'))
        self.assertEqual((info['black_level'], info['white_level']), (528, 4095))
        self.assertIsNone(read_meta(path)['date_obs_utc'])
        plan, output = self.run_ingest()
        self.assertEqual(plan['rigs'], ['iPhone17'])
        self.assertEqual(plan['observing_nights'], ['261130'])
        problem, = self.results(plan, 'raw_convert')
        self.assertEqual(problem['status'], 'STOP')
        self.assertIn('請先修正 Siril 轉檔', problem['message'])
        manifest, _ = self.draft(plan, output)
        phone, = manifest['SETS'].values()
        self.assertFalse({'gain', 'offset', 'temp_set_c'} & phone.keys())

    def test_cli_rejects_archive_and_typo(self):
        archive = self.source / 'archive.zip'
        archive.touch()
        with self.assertRaisesRegex(ValueError, '先解壓縮'):
            ingest(archive, now=NOW)
        result = pipe_cli('ingets')
        self.assertEqual(result.returncode, 2)
        self.assertIn('無法辨識的子指令', result.stderr)

    @unittest.skipUnless(shutil.which('zsh'), 'pipe 需要 zsh')
    def test_pipe_wrapper_reaches_cli(self):
        result = subprocess.run([str(PIPELINE / 'pipe'), 'ingets'], capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn('無法辨識的子指令', result.stderr)

    def test_measured_offset_read_from_target_night_folder(self):
        self.fits('Lights/Light_01.fit', OFFSET=3647)
        self.fits('Darks/Dark_01.fit', IMAGETYP='Dark')
        notes = self.root / 'M33/Raw/261130_ZS73+2600/NOTES.md'
        notes.parent.mkdir(parents=True)
        notes.write_text('- dark = offset-50 master dark + 3597 ADU\n', encoding='utf-8')
        plan, _ = self.run_ingest()
        question, = [q for q in plan['questions'] if q['code'] == 'dark']
        self.assertIn('實測採用 3597 ADU', question['options'][0]['description'])


if __name__ == '__main__':
    unittest.main()
