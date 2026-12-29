import configparser
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import h5py
import pyarrow as pa

from icesat2.utils.atl03_utils import ATL03Analyzer
from icesat2.utils.icesat2_utils import ICESat2Downloader


class ExistingGranulesTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.config = configparser.ConfigParser()
        self.config.read_dict({'GENERAL_PATHS': {'project_dir': tmp.name}})
        self.downloader = ICESat2Downloader(self.config)
        self.area = Path(tmp.name) / 'area'
        self.beam = self.area / 'ATL03_Data' / 'gt1r'
        self.beam.mkdir(parents=True)
        self.stem = 'ATL03_20230504030000_01100102_006_01'
        self.legacy = self.area / f'{self.stem}_subsetted.h5'
        self.cached = self.beam / f'{self.stem}_subsetted_gt1r.h5'

    def reuse(self, *answers):
        with (
            patch('builtins.input', side_effect=answers),
            patch('getpass.getpass', side_effect=AssertionError('Unexpected login')),
        ):
            return self.downloader.download(None, 'area', 'ATL03')

    def test_reuse_only_the_beam_files_counted_by_the_prompt(self):
        self.cached.touch()
        self.legacy.touch()
        backup = self.beam.parent / 'backup'
        backup.mkdir()
        (backup / self.cached.name).touch()
        for answer in ('y', ' YES '):
            with self.subTest(answer=answer):
                self.assertEqual(self.reuse(answer), [str(self.cached)])
        self.assertEqual(self.reuse('?', 'yes'), [str(self.cached)])

    def test_reprocess_legacy_granule_into_per_beam_parquet(self):
        with h5py.File(self.legacy, 'w') as granule:
            granule['orbit_info/sc_orient'] = [1]
            granule['gt1r/heights/h_ph'] = [1.0]
        (self.area / 'ATL08_other.h5').touch()
        files = self.reuse('yes')
        self.assertEqual(files, [str(self.legacy)])
        analyzer = ATL03Analyzer(self.config)
        with patch.object(analyzer, '_read_beam', return_value=pa.table({'height': [1.0]})):
            output = analyzer.process('area', files)
        self.assertEqual(
            [p.name for p in Path(output).rglob('*.parquet')],
            [f'{self.stem}_gt1r.parquet'],
        )

    def test_declining_reuse_keeps_cached_file_if_download_fails(self):
        self.cached.write_bytes(b'previous')
        for answer in ('n', ' NO '):
            with (
                self.subTest(answer=answer),
                patch('builtins.input', side_effect=[answer]) as prompt,
                patch('getpass.getpass', return_value=''),
                patch('harmony.Client', side_effect=ConnectionError),
            ):
                with self.assertRaises(ConnectionError):
                    self.downloader.download(None, 'area', 'ATL03')
                prompt.assert_called_once()
                self.assertEqual(self.cached.read_bytes(), b'previous')

    def test_refresh_replaces_previous_beam_file(self):
        self.cached.write_bytes(b'previous')
        downloaded = self.beam / self.legacy.name
        downloaded.write_bytes(b'new')
        files = self.downloader._clean_file_list('ATL03', [str(downloaded)], 'gt1r')
        self.assertEqual(files, [str(self.cached)])
        self.assertEqual(self.cached.read_bytes(), b'new')
