# SRCNN Implemtation using OpenMP

This repo contains a tiny CNN framework (Tensor, Layer, Model) and four mains:

- `_1_main_tensor.cpp` — tensor sanity check
- `_2_main_layer.cpp` — single-layer tests (e.g., ReLU / Conv)
- `_3_main_model_mean.cpp` — mean-initialized demo model
- `_4_main_model_srcnn.cpp` — SRCNN-style model (3 convs + ReLUs)

> Image I/O uses BMP via `Imagelib.h`. SRCNN expects weight/bias text files.

---

## 1) Prerequisites

- **Visual Studio 2022** (or **Build Tools 2022**) with:
  - **Desktop development with C++**
  - **Windows 10/11 SDK**
- Use the **x64 Native Tools Command Prompt for VS 2022** (this sets INCLUDE/LIB/SDK paths).

Sanity check:
```bat
cl /Bv
```
This should print MSVC and linker versions.

## 2) Layout

```
  CTensor.h
  CLayer.h
  CModel.h
  Imagelib.h
  _1_main_tensor.cpp
  _2_main_layer.cpp
  _3_main_model_mean.cpp
  _4_main_model_srcnn.cpp

  model/                         <-- required for SRCNN
    weights_conv1_9x9x1x64.txt
    biases_conv1_64.txt
    weights_conv2_5x5x64x32.txt
    biases_conv2_32.txt
    weights_conv3_5x5x32x1.txt
    biases_conv3_1.txt

  baby_512x512_input.bmp         <-- example input
```


## 3) Quick Build (no OpenMP)
```bat
md bin 2>nul

:: 1) Tensor demo
cl /EHsc /std:c++17 /O2 /W3 /D_CRT_SECURE_NO_WARNINGS ^
  _1_main_tensor.cpp /Fe:bin\tensor_demo.exe

:: 2) Layer demo
cl /EHsc /std:c++17 /O2 /W3 /D_CRT_SECURE_NO_WARNINGS ^
  _2_main_layer.cpp /Fe:bin\layer_demo.exe

:: 3) Mean-initialized model
cl /EHsc /std:c++17 /O2 /W3 /D_CRT_SECURE_NO_WARNINGS ^
  _3_main_model_mean.cpp /Fe:bin\model_mean.exe

:: 4) SRCNN (single-threaded)
cl /EHsc /std:c++17 /O2 /W3 /DNDEBUG /D_CRT_SECURE_NO_WARNINGS ^
  _4_main_model_srcnn.cpp /Fe:bin\model_srcnn.exe
```

## 4) Quick Build (OpenMP)

```bat
:: If you gated SIMD pragmas with OPENMP_SIMD as suggested:
cl /EHsc /std:c++17 /O2 /DNDEBUG /arch:AVX2 ^
  /openmp:llvm /DOPENMP_SIMD=1 ^
  _4_main_model_srcnn.cpp /Fe:bin\model_srcnn_omp.exe
```

### Common Pitfalls & Fixes

- `fatal error C1034: stdlib.h: no include path set`
You’re not in the x64 Native Tools prompt. Open it from Start and try again.

- `C7660 'simd': requires '-openmp:experimental'`
You compiled without `/openmp:llvm` or `/openmp:experimental` while the code has `#pragma omp simd`.
Fix: build with one of those flags, or guard/remove the `simd` pragmas.

- `C4849: collapse ignored`
Classic `/openmp` doesn’t implement `collapse`; use `/openmp:llvm` or remove `collapse`.