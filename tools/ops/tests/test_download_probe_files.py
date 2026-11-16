"""HTTP/SFTP transfer fault tests; no network, credentials, or dataset access."""

# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[3]
    sys.path[:0] = [str(_root), str(_root / "implementation")]

import hashlib
import io
import stat
from types import SimpleNamespace
import unittest
from unittest import mock
import urllib.error

import tools.ops.download_probe_files as download


class FakeResponse(io.BytesIO):
    def __init__(self, payload, status=200, content_range=None):
        super().__init__(payload)
        self.status = status
        self.headers = {} if content_range is None else {'Content-Range': content_range}


class FakeSFTP:
    def __init__(self):
        self.files = {}
        self.writer_open = False

    def lstat(self, path):
        if self.writer_open:
            raise AssertionError('SFTP metadata queried with a pending pipelined writer')
        if path == '/staging':
            return SimpleNamespace(st_mode=stat.S_IFDIR)
        if path not in self.files:
            raise FileNotFoundError(path)
        return SimpleNamespace(st_mode=stat.S_IFREG, st_size=len(self.files[path]))

    def open(self, path, mode):
        if mode == 'wx' and path in self.files:
            raise FileExistsError(path)
        if mode not in ('wx', 'ab'):
            raise AssertionError('Unexpected file mode')
        self.files.setdefault(path, b'')
        owner = self

        class Writer:
            def __enter__(self):
                owner.writer_open = True
                return self

            def __exit__(self, *args):
                owner.writer_open = False

            def set_pipelined(self, enabled):
                assert enabled

            def write(self, data):
                owner.files[path] += data

        return Writer()

    def rename(self, source, target):
        if target in self.files:
            raise FileExistsError(target)
        self.files[target] = self.files.pop(source)


class DownloadTests(unittest.TestCase):
    def setUp(self):
        self.sftp = FakeSFTP()
        self.payload = b'abcdefghij'
        self.target = '/staging/source.hdf5'
        self.partial = self.target + '.part'
        self.item = {'url': 'https://example.invalid/pinned/file', 'bytes': len(self.payload),
                     'sha256': hashlib.sha256(self.payload).hexdigest()}
        checksum = mock.patch.object(download, 'remote_sha256',
                                     side_effect=lambda client, path: hashlib.sha256(self.sftp.files[path]).hexdigest())
        checksum.start()
        self.addCleanup(checksum.stop)
        wait = mock.patch.object(download.time, 'sleep')
        wait.start()
        self.addCleanup(wait.stop)

    def transfer(self, **kwargs):
        return download.relay_file(None, self.sftp, self.item, self.target, **kwargs)

    def test_short_body_resumes_with_range_and_full_hash(self):
        responses = [FakeResponse(b'abc'), FakeResponse(b'defghij', 206, 'bytes 3-9/10')]
        with mock.patch.object(download.urllib.request, 'urlopen', side_effect=responses) as request:
            result = self.transfer()
        self.assertEqual(request.call_args_list[1].args[0].get_header('Range'), 'bytes=3-')
        self.assertEqual(self.sftp.files[self.target], self.payload)
        self.assertNotIn(self.partial, self.sftp.files)
        self.assertEqual(result['http_attempts'], 2)
        self.assertEqual(result['resumed_bytes'], 0)
        self.assertTrue(result['remote_sha256_verified'])

    def test_existing_partial_and_zero_byte_partial_both_resume(self):
        for prefix in (b'', b'abc'):
            with self.subTest(prefix=prefix):
                self.sftp.files = {self.partial: prefix}
                response = FakeResponse(self.payload[len(prefix):], 206 if prefix else 200,
                                        f'bytes {len(prefix)}-9/10' if prefix else None)
                with mock.patch.object(download.urllib.request, 'urlopen', return_value=response):
                    result = self.transfer()
                self.assertEqual(result['resumed_bytes'], len(prefix))
                self.assertEqual(self.sftp.files[self.target], self.payload)

    def test_wrong_content_range_does_not_append_or_publish(self):
        self.sftp.files[self.partial] = b'abc'
        with mock.patch.object(download.urllib.request, 'urlopen', return_value=FakeResponse(b'defghij', 206, 'bytes 2-9/10')):
            with self.assertRaisesRegex(ValueError, 'Content-Range'):
                self.transfer()
        self.assertEqual(self.sftp.files, {self.partial: b'abc'})

    def test_complete_wrong_hash_is_not_retried_or_published(self):
        with mock.patch.object(download.urllib.request, 'urlopen', return_value=FakeResponse(b'X' * 10)) as request:
            with self.assertRaisesRegex(ValueError, 'Complete remote file failed'):
                self.transfer()
        self.assertEqual(request.call_count, 1)
        self.assertEqual(self.sftp.files, {self.partial: b'X' * 10})

    def test_retry_bound_preserves_short_partial_with_explicit_size_error(self):
        responses = [FakeResponse(b'a'), FakeResponse(b'b', 206, 'bytes 1-9/10')]
        with mock.patch.object(download.urllib.request, 'urlopen', side_effect=responses) as request:
            with self.assertRaisesRegex(RuntimeError, 'after 2 attempts: 2/10 bytes'):
                self.transfer(max_attempts=2)
        self.assertEqual(request.call_count, 2)
        self.assertEqual(self.sftp.files, {self.partial: b'ab'})

    def test_transient_http_error_retries_without_creating_extra_files(self):
        responses = [urllib.error.HTTPError(self.item['url'], 503, 'temporary', {}, None), FakeResponse(self.payload)]
        with mock.patch.object(download.urllib.request, 'urlopen', side_effect=responses):
            result = self.transfer()
        self.assertEqual(result['interruptions'][0]['reason'], 'HTTP 503')
        self.assertEqual(self.sftp.files, {self.target: self.payload})

    def test_nontransient_http_error_stops_without_retry(self):
        with mock.patch.object(download.urllib.request, 'urlopen',
                               side_effect=urllib.error.HTTPError(self.item['url'], 404, 'missing', {}, None)) as request:
            with self.assertRaises(urllib.error.HTTPError):
                self.transfer()
        self.assertEqual(request.call_count, 1)
        self.assertEqual(self.sftp.files, {})

    def test_complete_partial_only_needs_remote_hash_then_rename(self):
        self.sftp.files[self.partial] = self.payload
        with mock.patch.object(download.urllib.request, 'urlopen') as request:
            result = self.transfer()
        request.assert_not_called()
        self.assertEqual(result['http_attempts'], 0)
        self.assertEqual(self.sftp.files, {self.target: self.payload})

    def test_oversized_response_never_writes_beyond_pinned_size(self):
        with mock.patch.object(download.urllib.request, 'urlopen', return_value=FakeResponse(self.payload + b'oversized')):
            with self.assertRaisesRegex(ValueError, 'exceeds approved size'):
                self.transfer()
        self.assertEqual(self.sftp.files, {self.partial: b''})


if __name__ == '__main__':
    unittest.main()
