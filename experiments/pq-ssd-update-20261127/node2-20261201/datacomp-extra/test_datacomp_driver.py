import contextlib
import hashlib
import http.server
import io
import json
from pathlib import Path
import struct
import tempfile
import threading
import unittest
from unittest import mock
import zipfile

import datacomp_driver as d
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


class Handler(http.server.BaseHTTPRequestHandler):
    objects = {}
    seen = []
    lock = threading.Lock()

    def log_message(self, *args):
        pass

    def do_GET(self):
        path = self.path.split('?')[0]
        body = self.objects[path]
        value = self.headers.get('Range')
        if value and path != '/reject':
            begin, end = map(int, value.removeprefix('bytes=').split('-'))
            self.send_response(206)
            self.send_header('Content-Range', f'bytes {begin}-{end}/{len(body)}')
            data = body[begin:end + 1]
        else:
            begin, end = 0, len(body) - 1
            self.send_response(200)
            data = body
        with self.lock:
            self.seen.append((path, begin, end))
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = 'http://127.0.0.1:' + str(cls.server.server_port)
        cls.arrays = {name: np.full((80, dim), i, dtype=dtype)
                      for i, (name, (dtype, dim)) in enumerate(d.ALL_FIELDS.items(), 1)}
        b = io.BytesIO()
        np.savez(b, **cls.arrays)
        cls.archive = b.getvalue()
        Handler.objects['/sample.npz'] = cls.archive
        b = io.BytesIO()
        pq.write_table(pa.table({'uid': list(range(80))}), b)
        Handler.objects['/sample.parquet'] = b.getvalue()
        b = io.BytesIO()
        pq.write_table(pa.table({'uid': list(range(79))}), b)
        Handler.objects['/wrong.parquet'] = b.getvalue()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='datacomp-test-')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_zip_ranges_preserve_only_selected_fields_and_dtype(self):
        Handler.seen.clear()
        url = self.base + '/sample.npz'
        members, directory = d.zip_directory(url, len(self.archive))
        plans = {field: d.member_plan(url, directory['offset'], members[field + '.npy']) for field in d.FIELDS}
        with zipfile.ZipFile(io.BytesIO(self.archive)) as z:
            for field, plan in plans.items():
                dest = self.root / (field + '.npy')
                sha, crc, meta = d.selected_member(url, plan, dest)
                self.assertEqual(dest.read_bytes(), z.read(field + '.npy'))
                self.assertEqual(sha, hashlib.sha256(dest.read_bytes()).hexdigest())
                loaded = np.load(dest, mmap_mode='r')
                self.assertEqual(loaded.dtype, self.arrays[field].dtype)
                np.testing.assert_array_equal(loaded, self.arrays[field])
        # Tail reads touch only the final (selected dedup) payload in this fixture.
        for name in ('l14_img.npy', 'l14_txt.npy'):
            member = members[name]
            h = struct.unpack('<4s5H3L2H', self.archive[member['local_header_offset']:member['local_header_offset'] + 30])
            start = member['local_header_offset'] + 30 + h[9] + h[10]
            end = start + member['compressed_bytes'] - 1
            self.assertFalse(any(path == '/sample.npz' and a <= end and b >= start
                                 for path, a, b in Handler.seen))

    def test_zip64_directory(self):
        pos = self.archive.rfind(b'PK\x05\x06')
        e = struct.unpack('<4s4H2LH', self.archive[pos:pos + 22])
        z64 = struct.pack('<4sQ2H2L4Q', b'PK\x06\x06', 44, 45, 45, 0, 0, e[4], e[4], e[5], e[6])
        loc = struct.pack('<4sLQL', b'PK\x06\x07', 0, pos, 1)
        end = struct.pack('<4s4H2LH', b'PK\x05\x06', 0, 0, 65535, 65535, 0xffffffff, 0xffffffff, 0)
        data = self.archive[:pos] + z64 + loc + end
        Handler.objects['/zip64.npz'] = data
        members, directory = d.zip_directory(self.base + '/zip64.npz', len(data))
        self.assertEqual(set(members), {field + '.npy' for field in self.arrays})
        self.assertEqual(directory['offset'], e[6])

    def test_partial_chunk_resume(self):
        payload = b'x' * d.CHUNK + b'last 123 bytes' * 10
        Handler.objects['/resume'] = payload
        Handler.seen.clear()
        dest = self.root / 'resume.bin'
        parts = dest.with_name(dest.name + '.parts')
        parts.mkdir()
        (parts / '00000000').write_bytes(payload[:10000])
        d.transfer(self.base + '/resume', 0, len(payload), dest)
        self.assertEqual(dest.read_bytes(), payload)
        self.assertIn(('/resume', 10000, d.CHUNK - 1), Handler.seen)
        self.assertNotIn(('/resume', 0, d.CHUNK - 1), Handler.seen)

    def test_range_200_response_is_rejected(self):
        Handler.objects['/reject'] = b'0123456789'
        with self.assertRaisesRegex(ValueError, 'Invalid HTTP range'):
            d.range_bytes(self.base + '/reject', 1, 3)

    def test_corrupt_member_is_rejected(self):
        url = self.base + '/sample.npz'
        members, directory = d.zip_directory(url, len(self.archive))
        plan = d.member_plan(url, directory['offset'], members['b32_img.npy'])
        broken = bytearray(self.archive)
        broken[plan['payload_offset'] + 200] ^= 1
        Handler.objects['/broken.npz'] = bytes(broken)
        with self.assertRaisesRegex(ValueError, 'CRC32 mismatch'):
            d.selected_member(self.base + '/broken.npz', plan, self.root / 'broken.npy')

    def test_small_rows_and_official_sha256(self):
        entries = {ext: dict(path='sample.' + ext, size=len(Handler.objects['/sample.' + ext]),
                            sha256=hashlib.sha256(Handler.objects['/sample.' + ext]).hexdigest())
                   for ext in ('npz', 'parquet')}
        with mock.patch.object(d, 'ROOT', self.root), mock.patch.object(d, 'source_url',
                side_effect=lambda cat, entry, **kwargs: self.base + '/' + entry['path']):
            result = d.small_shard({'repo': 'fixture', 'revision': 'v1'}, 'sample', entries)
            self.assertEqual(result['rows'], 80)
            self.assertTrue(all(x['official_sha256_verified'] for x in result['files'].values()))
            entries['parquet'] = dict(path='wrong.parquet', size=len(Handler.objects['/wrong.parquet']),
                                     sha256=hashlib.sha256(Handler.objects['/wrong.parquet']).hexdigest())
            with self.assertRaisesRegex(ValueError, 'Shape/dtype mismatch'):
                d.small_shard({'repo': 'fixture', 'revision': 'v1'}, 'sample', entries)

    def test_medium_end_to_end_only_selected_fields(self):
        entries = {ext: dict(path='sample.' + ext, size=len(Handler.objects['/sample.' + ext]),
                            sha256=hashlib.sha256(Handler.objects['/sample.' + ext]).hexdigest())
                   for ext in ('npz', 'parquet')}
        with mock.patch.object(d, 'ROOT', self.root), mock.patch.object(d, 'source_url',
                side_effect=lambda cat, entry, **kwargs: self.base + '/' + entry['path']):
            result = d.medium_shard({'repo': 'fixture', 'revision': 'v1'}, 'sample', entries)
            self.assertEqual(result['rows'], 80)
            self.assertFalse(result['whole_npz_sha256_verified'])
            self.assertEqual(set(result['fields']), set(d.FIELDS))
            self.assertFalse(list(self.root.rglob('*.npz')))
            self.assertFalse(list(self.root.rglob('l14*.npy')))
            for field, info in result['fields'].items():
                source = json.loads(Path(info['source_manifest']).read_text())
                self.assertEqual(source['source_shard'], 'sample.npz')
                start, length = source['payload_offset'], source['payload_length']
                self.assertEqual(Path(info['path']).read_bytes(), self.archive[start:start + length])
                self.assertTrue(source['downloaded_member_crc32_verified'])

    def test_shard_initial_plus_three_retries_then_skip(self):
        with mock.patch.object(d, 'ROOT', self.root), mock.patch.object(d.time, 'sleep'), \
                mock.patch.object(d, 'small_shard', side_effect=ValueError('fixture failure')) as run:
            result = d.run_shard('small', {}, 'broken', {})
            self.assertEqual(run.call_count, 4)
            self.assertEqual(result['status'], 'failed')
            self.assertEqual(result['attempts'], 4)
            d.run_shard('small', {}, 'broken', {})
            self.assertEqual(run.call_count, 4)

    def test_gate_blocks_medium(self):
        d.atomic_json(self.root / 'run.json', dict(started_unix=d.time.time(), step2_allowed=False))
        summary = dict(failed_shards=0, rows=80)
        with mock.patch.object(d, 'ROOT', self.root), mock.patch.object(d.sys, 'argv', ['driver']), \
                mock.patch.object(d, 'catalogue', return_value={}) as cat, \
                mock.patch.object(d, 'phase', return_value=summary) as phase:
            d.main()
            cat.assert_called_once_with('small')
            phase.assert_called_once_with('small', {})
            self.assertEqual(json.loads((self.root / 'status.json').read_text())['state'], 'small_only_complete')

    def test_exhausted_small_shard_is_skipped_and_medium_continues(self):
        d.atomic_json(self.root / 'run.json', dict(started_unix=d.time.time(), step2_allowed=True))
        with mock.patch.object(d, 'ROOT', self.root), mock.patch.object(d.sys, 'argv', ['driver']), \
                mock.patch.object(d, 'catalogue', return_value={}) as cat, \
                mock.patch.object(d, 'phase', side_effect=[dict(failed_shards=1, failures=[{'scale': 'small', 'shard': 'broken'}]),
                                                         dict(failed_shards=0, failures=[])]) as phase:
            d.main()
            self.assertEqual([c.args[0] for c in cat.call_args_list], ['small', 'medium'])
            self.assertEqual([c.args[0] for c in phase.call_args_list], ['small', 'medium'])
            result = json.loads((self.root / 'status.json').read_text())
            self.assertEqual(result['state'], 'complete_with_failures')
            self.assertEqual(result['failure_count'], 1)


if __name__ == '__main__':
    unittest.main(verbosity=2)
