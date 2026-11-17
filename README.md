## TRACE: A Fast Transformer-based General-Purpose Lossless Compressor

### Introduction

This repository contains the source code and dataset link mentioned in WWW 2022 accepted paper "TRACE:A Fast Transformer-based General-Purpose Lossless Compressor". TRACE is a deep-learning based lossless compressor which compresses byte streams. The model estimates probability of incoming bytes and arithmetic coder utilize this probability to encode.  We want to focus at model sequencial representation ability so **our method do not have pretraining stage**, which mean the program start compression when model knows nothing, and adaptively adjust model parameters during compression. If you want higher compression ratio, do several epochs pretraining would help a lot.  

The code of performer is from https://github.com/google-research/google-research/tree/master/performer/models/slim_performer
 
### Requirements

Nvidia-driver 455.38
CUDA 11.1
cudnn 7605
pytorch==1.7.0
numpy==1.18.5

The Python packages the code imports (PyTorch, NumPy older than 1.23, absl-py) are listed in `requirements.txt`:

```
pip install -r requirements.txt
```

### Usage

```
git clone https://github.com/mynotwo/A-Fast-Transformer-based-General-Purpose-LosslessCompressor.git
cd ./A-Fast-Transformer-based-General-Purpose-LosslessCompressor
mkdir data
cd data
```

Then download dataset from https://drive.google.com/file/d/18qvfbeeOwD1Fejq9XtgAJwYoXjSV8UaC/view?usp=sharing and put it into  `\data`.
Then do
`tar zxf compression_data.tar.gz`

To compress data, e.g. file named 'dickens' which is already provided in this repository
```
python compressor.py --input_dir ./dickens --batch_size 512 --gpu_id 0 --prefix dickens --hidden_dim 256 --ffn_dim 4096 --seq_len 8 --learning_rate 1e-3 --vocab_dim 64
```
and the compressed file would be `dickens_64_256_4096_bs512_1_seq8.compressed.combined`.

The same run then decompresses that file again and writes the decompressed bytes to `tttdecompressed_out`. It leaves the per-batch streams in `dickens_64_256_4096_bs512_1_seq8_temp`; remove that directory before running the same configuration again.

### CPU smoke test

`compressor.py` needs a CUDA GPU. To check an installation without one:

```
python test_cpu_smoke.py
```

This compresses and decompresses a 2 KB prefix of `dickens`, an input containing all 256 byte values and an input with a batch-aligned length with a small model on CPU, and checks that each decompressed output is byte-identical to its input.

### Limitations

- One run of `compressor.py` both compresses and decompresses; there is no separate decompression command.
- The compressed stream depends on the exact PyTorch build and the hardware: the same input gives different `.combined` bytes under different builds, so a `.combined` file decodes only in the environment that wrote it.
- An input has a batch-aligned length when its length minus `seq_len * (hidden_dim // vocab_dim)` is a multiple of `batch_size`. Files with a batch-aligned length compressed by earlier versions of this code do not contain their final bytes: those versions did not encode the last `seq_len * (hidden_dim // vocab_dim)` bytes, which cannot be recovered from the `.combined` file.

### License

The code in this repository is licensed under the Apache License, Version 2.0; see `LICENSE`. `numerator_and_denominator.py` keeps its Google Research Apache-2.0 header. `arithmeticcoding_fast.py` is Project Nayuki's reference arithmetic coding (https://www.nayuki.io/page/reference-arithmetic-coding) and keeps its own header, "Copyright (c) Project Nayuki".
