"""CPU smoke tests: compress and decompress small inputs.

compressor.py hard-codes `.cuda()`. Here `.cuda()` is patched to a no-op so the
unmodified encode/decode path runs on a machine without a GPU, with a model
small enough to finish in seconds.

Run: python test_cpu_smoke.py

The compressed bytes depend on the PyTorch build and the hardware, so they are
not compared against a stored hash; the tests check that decompressing the
compressed file gives back the input byte for byte.
"""
import os
import tempfile
import unittest
from unittest import mock

import torch

import compressor

REPO_DIR = os.path.dirname(os.path.abspath(__file__))

# seq_len becomes 4 * (hidden_dim // vocab_dim) = 16 inside compressor.main.
SEQ_LEN = 16
BATCH_SIZE = 4
ARGS = ['--batch_size', str(BATCH_SIZE), '--hidden_dim', '64', '--vocab_dim', '16', '--ffn_dim', '128',
        '--seq_len', '4', '--print_step', '100', '--prefix', 'smoke']
COMBINED_FILE = 'smoke_16_64_128_bs4_1_seq4.compressed.combined'


def _stay_on_cpu(self, *args, **kwargs):
  return self


def _read_dickens(n_bytes):
  with open(os.path.join(REPO_DIR, 'dickens'), 'rb') as f:
    return f.read(n_bytes)


def _run_compressor(data):
  """Runs compressor.main on `data`; returns (compressed bytes, decompressed bytes)."""
  cwd = os.getcwd()
  # compressor.py writes its outputs to the current directory.
  with tempfile.TemporaryDirectory() as work_dir:
    os.chdir(work_dir)
    try:
      with open('input', 'wb') as f:
        f.write(data)
      compressor.FLAGS(['compressor.py', '--input_dir', 'input'] + ARGS)
      with mock.patch.object(torch.Tensor, 'cuda', _stay_on_cpu), \
           mock.patch.object(torch.nn.Module, 'cuda', _stay_on_cpu):
        compressor.main(None)
      with open(COMBINED_FILE, 'rb') as f:
        compressed = f.read()
      with open('tttdecompressed_out', 'rb') as f:
        return compressed, f.read()
    finally:
      os.chdir(cwd)


class CpuSmokeTest(unittest.TestCase):

  def test_round_trip(self):
    # (2051 - SEQ_LEN) % BATCH_SIZE != 0: the usual case, with a partial last batch.
    data = _read_dickens(2051)
    compressed, decompressed = _run_compressor(data)
    self.assertGreater(len(compressed), 0)
    self.assertEqual(decompressed, data)

  def test_all_byte_values(self):
    data = bytes(range(256)) * 4 + b'\x00\x01\x02'
    _, decompressed = _run_compressor(data)
    self.assertEqual(decompressed, data)

  def test_batch_aligned_length(self):
    # (816 - SEQ_LEN) % BATCH_SIZE == 0: the input splits into full batches.
    # The two inputs differ only in their last SEQ_LEN bytes.
    data = _read_dickens(816)
    other = data[:-SEQ_LEN] + bytes(range(200, 200 + SEQ_LEN))
    compressed, decompressed = _run_compressor(data)
    other_compressed, other_decompressed = _run_compressor(other)
    self.assertEqual(decompressed, data)
    self.assertEqual(other_decompressed, other)
    self.assertNotEqual(compressed, other_compressed)


if __name__ == '__main__':
  unittest.main()
