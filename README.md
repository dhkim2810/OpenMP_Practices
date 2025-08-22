# C++ Deep Learning Examples (MSVC / OpenMP)

A collection of small, self-contained C++ examples that implement deep-learning-adjacent ideas: toy tensors, layers (ReLU/Conv), simple models (e.g., SRCNN), and benchmarking helpers.  
The goal is **learning by building**: understand memory layout, kernels, threading, and performance in plain C++ on Windows.

> All examples compile with **Visual Studio 2022 (MSVC)** and can optionally use **OpenMP** for parallelism. Image I/O is via simple BMP helpers.

---

## What’s inside
- Example projects (each folder keeps its own `*_main_*.cpp`)
  - `SRCNN/` — 3-layer SRCNN-style model; optional OpenMP acceleration
    - Took `42086.6ms` without OpenMP, Took `2.01ms` with OpenMP.

---

## Prerequisites (Windows 11)

- **Visual Studio 2022** (or **Build Tools 2022**) with:
  - _Desktop development with C++_
  - Windows 10/11 SDK
- Use the **x64 Native Tools Command Prompt for VS 2022** to compile (sets INCLUDE/LIB/SDK).

Sanity check:
```bat
cl /Bv
```