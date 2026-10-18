"""The storage-budget walk must tolerate files / directories removed concurrently by other runs (a Combination
M0_tempo baseline died at an epoch end: FileNotFoundError while another run directory was deleted, 2026-10-17)."""
import os

from tsbpp import epoch_resume as er


def test_tree_file_bytes_counts_regular_files(tmp_path):
    (tmp_path / 'a').mkdir(); (tmp_path / 'a' / 'x.bin').write_bytes(b'1234'); (tmp_path / 'y.bin').write_bytes(b'12')
    assert er.tree_file_bytes(tmp_path) == 6


def test_tree_file_bytes_skips_files_that_vanish(tmp_path, monkeypatch):
    (tmp_path / 'keep.bin').write_bytes(b'123'); (tmp_path / 'gone.bin').write_bytes(b'12345')
    real = os.stat

    def flaky(path, *a, **k):
        if str(path).endswith('gone.bin'):
            raise FileNotFoundError(path)
        return real(path, *a, **k)
    monkeypatch.setattr(er.os, 'stat', flaky)
    assert er.tree_file_bytes(tmp_path) == 3


def test_tree_file_bytes_missing_root_is_zero(tmp_path):
    assert er.tree_file_bytes(tmp_path / 'not_there') == 0
