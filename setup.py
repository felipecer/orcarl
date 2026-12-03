"""Builds the C++ engine (RVO2 plus the RL extensions) as the ``rvo2_rl`` module."""
import glob
import os
import sys

import pybind11
from setuptools import Extension, setup

ENGINE = "engine"

sources = [os.path.join(ENGINE, "main_bindings.cpp")]
for folder in ("bindings", "impl", os.path.join("rvo2", "impl")):
    sources += sorted(glob.glob(os.path.join(ENGINE, folder, "*.cpp")))

headers = []
for folder in ("include", os.path.join("rvo2", "include")):
    headers += sorted(glob.glob(os.path.join(ENGINE, folder, "*.h")))

compile_args = ["-O3", "-march=native", "-ffast-math", "-std=c++17"]
link_args = []

if sys.platform == "darwin":
    # OpenMP comes from Homebrew's LLVM
    llvm_dir = "/opt/homebrew/opt/llvm" if os.uname().machine == "arm64" else "/usr/local/opt/llvm"
    compile_args += ["-Xpreprocessor", "-fopenmp", f"-I{llvm_dir}/include"]
    link_args += [f"-L{llvm_dir}/lib", "-lomp"]
else:
    compile_args += ["-fopenmp"]
    link_args += ["-fopenmp"]

setup(
    ext_modules=[
        Extension(
            name="rvo2_rl",
            sources=sources,
            depends=headers,
            include_dirs=[
                os.path.join(ENGINE, "include"),
                os.path.join(ENGINE, "rvo2", "include"),
                pybind11.get_include(),
            ],
            language="c++",
            extra_compile_args=compile_args,
            extra_link_args=link_args,
        )
    ],
    zip_safe=False,
)
