import os
import unittest
from unittest import mock

from tsbpp.stat_identity import mtime_matches


class MtimeToleranceTests(unittest.TestCase):
    def test_exact_by_default(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("TSBPP_MTIME_TOLERANCE_NS", None)
            self.assertTrue(mtime_matches(1790758820390402898, 1790758820390402898))
            self.assertFalse(mtime_matches(1790758820390402000, 1790758820390402898))   # NAS-truncated copy

    def test_microsecond_filesystem_with_tolerance(self):
        with mock.patch.dict(os.environ, {"TSBPP_MTIME_TOLERANCE_NS": "1000"}):
            self.assertTrue(mtime_matches(1790758820390402000, 1790758820390402898))
            self.assertFalse(mtime_matches(1790758820390401000, 1790758820390402898))   # > 1 us off
            self.assertFalse(mtime_matches(1790758820390402001, 1790758820390402898))   # not truncated: no excuse


if __name__ == "__main__":
    unittest.main()
