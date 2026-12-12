"""Run the Section 1 acceptance checks with ``python src/check_primitives.py``."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from primitives import (
    exp_golomb_decode,
    exp_golomb_encode,
    quantize,
    read_bits,
    to_signed,
    to_unsigned,
    write_bits,
)


class PrimitiveChecks(unittest.TestCase):
    def test_file_bit_io_and_padding(self):
        for bits in ("", "0", "1", "10100110", "10100110101"):
            with self.subTest(bits=bits), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "bits.bin"
                disk_bits = write_bits(bits, path)
                expected = bits + "0" * ((-len(bits)) % 8)
                self.assertEqual(disk_bits, path.stat().st_size * 8)
                self.assertEqual(read_bits(path), expected)

    def test_quantization(self):
        np.testing.assert_array_equal(quantize(np.array([-5, -4, -1, 0, 1, 4, 5]), 4),
                                     [-1, -1, 0, 0, 0, 1, 1])
        self.assertEqual(quantize(-2, 4), 0)

    def test_signed_mapping_and_inverse(self):
        signed = np.array([0, -1, 1, -2, 2, -3, 3])
        np.testing.assert_array_equal(to_unsigned(signed), [0, 1, 2, 3, 4, 5, 6])
        values = np.arange(-100, 101)
        np.testing.assert_array_equal(to_signed(to_unsigned(values)), values)

    def test_brief_exp_golomb_examples(self):
        self.assertEqual([exp_golomb_encode(n, 0) for n in range(4)],
                         ["1", "010", "011", "00100"])
        self.assertEqual(exp_golomb_encode(0, 1), "10")
        self.assertEqual(exp_golomb_encode(2, 1), "0100")

    def test_back_to_back_decode(self):
        values = [0, 1, 2, 3, 0, 2]
        codes = [exp_golomb_encode(n, 0) for n in values]
        bits = "".join(codes)
        decoded, pos = [], 0
        while pos < len(bits):
            value, pos = exp_golomb_decode(bits, pos, 0)
            decoded.append(value)
        self.assertEqual(decoded, values)
        self.assertEqual(pos, len(bits))


if __name__ == "__main__":
    unittest.main()
