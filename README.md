# Lamina

Lamina 是一门静态类型的数学脚本语言，支持符号运算和高精度数值计算。

```text
use std.math.{sin, sqrt, evalf}
use std.cas.{diff, solve}

sym x
print(diff(sin(x), x))
print(solve(x^2 == 1, x))
print(evalf(sqrt(2), 50))
```

[下载 Nightly](https://github.com/Lamina-dev/Lamina/releases/tag/nightly)，解压后将上面的代码保存为 `demo.lm`，运行 `bin/lamina demo.lm`。

更多示例：[正态分布](examples/cas_normal.lm) [方程、矩阵与级数](examples/cas_workflows.lm)

## 从源码构建

需要 CMake 3.26+、Ninja 和支持 C++23 的 GCC 或 Clang。Windows 推荐使用 MSYS2 UCRT64。

```sh
git submodule update --init --recursive
cmake --preset strict-debug
cmake --build --preset strict-debug --target lamina
./build/strict-debug/lamina examples/cas_normal.lm
```

[语言规范](https://lsr.laminasys.org/)
