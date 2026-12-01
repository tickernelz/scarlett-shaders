import os
import struct
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import rpf9_shaders


def record_header_one_byte_past_the_end():
    buf = bytearray(178)
    struct.pack_into("<4sIII", buf, 0, b"9FPR", 16, 16, 160)
    name = b"aaaa_Wrapped"
    start = 149
    buf[start - 1] = len(name) + 1
    buf[start:start + len(name)] = name
    nul = start + len(name)
    buf[nul + 6:nul + 10] = rpf9_shaders.RECORD_MAGIC
    return bytes(buf)


class RecordBoundsTest(unittest.TestCase):
    def test_header_that_runs_past_the_buffer_is_refused(self):
        data = record_header_one_byte_past_the_end()
        with self.assertRaises(rpf9_shaders.Rpf9Error) as caught:
            rpf9_shaders.scan(data)
        self.assertIn("unreadable record", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
