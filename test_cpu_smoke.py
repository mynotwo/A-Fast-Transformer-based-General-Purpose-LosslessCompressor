"""CPU smoke test: compress and decompress the first 2 KB of `dickens`.

compressor.py hard-codes `.cuda()`. Here `.cuda()` is patched to a no-op so the
unmodified encode/decode path runs on a machine without a GPU, with a model
small enough to finish in seconds.

Run: python test_cpu_smoke.py

The compressed bytes depend on the PyTorch build and the hardware, so they are
not compared against a stored hash; the test checks that decoding the
compressed file gives back the input.
"""
import os
import tempfile
import unittest
from unittest import mock

import torch

import compressor
import utils

REPO_DIR = os.path.dirname(os.path.abspath(__file__))

# seq_len becomes 4 * (hidden_dim // vocab_dim) = 16 inside compressor.main.
# (INPUT_BYTES - 16) % batch_size != 0, so the uniformly coded '.last' stream is covered as well.
INPUT_BYTES = 2051
ARGS = ['--batch_size', '4', '--hidden_dim', '64', '--vocab_dim', '16', '--ffn_dim', '128',
        '--seq_len', '4', '--print_step', '100', '--prefix', 'smoke']
COMBINED_FILE = 'smoke_16_64_128_bs4_1_seq4.compressed.combined'


def _stay_on_cpu(self, *args, **kwargs):
  return self


class CpuSmokeTest(unittest.TestCase):

  def test_round_trip(self):
    with open(os.path.join(REPO_DIR, 'dickens'), 'rb') as f:
      data = f.read(INPUT_BYTES)

    # compressor.py writes its outputs to the current directory.
    work_dir = tempfile.TemporaryDirectory()
    self.addCleanup(work_dir.cleanup)
    self.addCleanup(os.chdir, os.getcwd())
    os.chdir(work_dir.name)
    with open('input', 'wb') as f:
      f.write(data)

    compressor.FLAGS(['compressor.py', '--input_dir', 'input'] + ARGS)
    with mock.patch.object(torch.Tensor, 'cuda', _stay_on_cpu), \
         mock.patch.object(torch.nn.Module, 'cuda', _stay_on_cpu):
      compressor.main(None)

    self.assertGreater(os.path.getsize(COMBINED_FILE), 0)
    # The decoder writes text, with every byte below 32 shown as a space.
    with open('tttdecompressed_out') as f:
      self.assertEqual(f.read(), utils.decode_tokens(data))


if __name__ == '__main__':
  unittest.main()
