# Lamina

Lamina 是一个静态强类型、表达式导向的数学 DSL / 脚本语言，设计目标是"静态、模块化、数学"。
本仓库是 Lamina 语言的编译器前端与寄存器式虚拟机的参考实现（单仓库：`compiler/` + `runtime/`）。

语言规范由 [Lamina Standard Recommendation（LSR）](https://lsr.laminasys.org) 定义，当前核心规范为
[LSR 000 - Lamina 核心语言规范（草案）](https://lsr.laminasys.org/store/LSR-000.html)。
本实现目前覆盖 LSR 000 的核心子集，详细进度见文末 [LSR 实现进度](#lsr-实现进度)。

## 快速开始

依赖：CMake ≥ 3.26、Ninja、C++23 编译器（GCC、Clang 或 AppleClang；Windows 使用 MinGW
或 GNU-driver Clang，MSVC ABI 前端包括 clang-cl 不受支持）。仓库使用递归 submodule
提供 `dyncall`、LMCAS、LMMC 与 LMMP。

支持 Windows x86_64、Linux x86_64，以及原生 macOS Apple Silicon (`arm64`) 和 Intel
(`x86_64`)。日常开发使用 Ninja 预设：

```bash
git submodule update --init --recursive
cmake --preset strict-debug
cmake --build --preset strict-debug --target lamina
```

根工程的开发预设共用 `build/strict-debug`，默认并发为 2；数学依赖为
Kernel → LMMC Numeric / Decimal → LMMP，编译器、运行时和桥均链接新内核。
首次配置后，按需选择 `--target lmcas_kernel`、`--target lmmc_numeric`、
`--target lmmc_decimal` 或具体测试目标。各预设串行复用同一构建树，
切换消毒器等编译选项时重新配置，Ninja 会重建受影响的目标。

macOS 构建必须选择单一原生架构。Apple Silicon 使用 LMMP 的自动 ARM64 后端；Intel 使用
通用 C 后端：

```bash
# Apple Silicon
cmake -S . -B build/strict-debug -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_OSX_ARCHITECTURES=arm64 -DLMMP_ASM=AUTO

# Intel
cmake -S . -B build/strict-debug -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_OSX_ARCHITECTURES=x86_64 -DLMMP_ASM=GENERIC
```

`LMX_ENABLE_LTO=ON` 在 Apple Release 构建中启用 ThinLTO；`strict-debug` preset 明确关闭
LTO。发布归档为 `lamina-linux-x86_64.tar.gz`、`lamina-macos-arm64.tar.gz`、
`lamina-macos-x86_64.tar.gz` 和 `lamina-windows-x64.zip`。每个归档包含 `bin/` 运行时、
`lib/` 静态库与 `include/lmx.h` 公共 C ABI 头。macOS 可执行文件以 `@loader_path` 查找
同目录动态库，Kernel、Numeric、Decimal 与 LMMP 使用 `@rpath` 安装名。

产物：

| 目标                         | 类型           | 说明                                   |
|------------------------------|----------------|----------------------------------------|
| `lamina`                     | 可执行文件     | CLI 入口，`./lamina <file.lm>`         |
| `lamina_shared`               | 共享库         | 产物 `liblamina`，运行时 + 编译器，导出 C ABI（`lmx.h`） |
| `laminac` / `lamina_runtime` | OBJECT 库      | 编译器前端 / 虚拟机                    |
| `lmcas_kernel`                | CAS 库         | 安装目标 `LMCASKernel::kernel`          |
| `lmmc_numeric`                | 数值算法库     | 安装目标 `LMMCNumeric::numeric`         |
| `lmmc_decimal`                | 十进制数值库   | 安装目标 `LMMCDecimal::decimal`         |
| `liblmmp`                     | 整数运算库     | 数学内核的 LMMP 依赖                    |
运行：

```bash
./build/strict-debug/lamina examples/fib.lm          # 斐波那契
./build/strict-debug/lamina examples/bernoulli.lm    # 伯努利数（分数精确计算）
./build/strict-debug/lamina examples/99.lm           # 99 乘法表
./build/strict-debug/lamina test.lm                  # 数组/函数/模块 import 冒烟测试
./build/strict-debug/lamina examples/cas_calculator_suite.lm > calculator-results.tsv
python scripts/check_calculator_suite.py --lamina ./build/strict-debug/lamina > calculator-results.tsv
python scripts/check_calculator_suite.py --lamina ./build/strict-debug/lamina --verify > calculator-results.tsv
```

`cas_calculator_suite.lm` 用 Lamina 标准库逐题运行计算器对照表的 85 道题，
输出原题编号、完整请求、实际结果与条件。入口文件的 `selected` 可指定单题编号；
空字符串运行全部题目。默认只计算，状态为 `SOLVED`、`CONDITIONAL`、
`UNEVALUATED`、`NO_SOLUTION` 或 `ERROR`；其中完成状态
`SOLVED`、`CONDITIONAL`、`NO_SOLUTION` 使启动器正常退出。
`--verify` 另行记录符号证明、条件证明或数值抽样诊断；未知证明保留为诊断，
核验反例和执行失败使启动器返回失败，并保留已打印的实际结果。
Python 启动器负责逐题进程隔离和汇总；完整数学请求、原题假设和初值由 Lamina
传给通用接口。ODE 题库保存方程数据，求解策略由方程结构决定。
参考答案用于可选核验；图二第六、七题按答案对应的二阶导数测试，
不定积分通过对实际返回的原函数求导验证。

数学请求默认允许全部可表示的执行计数；调用方指定的预算和取消操作继续生效。
原函数、定积分和 ODE 分支保留输入表达式的实定义域；参数条件随实际结果返回。

图形示例需另装 SDL3 3.2 或更新版本的开发包，并独立构建 `snake_sdl` 插件；
它不属于 Lamina 发布包或数学库依赖。以下命令均从仓库根目录执行：

```bash
# MSYS2 UCRT64：pacman -S mingw-w64-ucrt-x86_64-SDL3
# macOS：brew install sdl3
# Linux：安装发行版提供的 SDL3 开发包，或自行安装 SDL3 >= 3.2。
cmake -S examples -B build/snake-plugin -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/snake-plugin --target snake_sdl --parallel 2
```

若 SDL3 安装在自定义位置，配置时加 `-DCMAKE_PREFIX_PATH=/path/to/SDL3`。
Windows 构建会将 `SDL3.dll` 复制到插件目录；在 MSYS2 UCRT64 中运行：

```bash
PATH="$PWD/build/snake-plugin:$PATH" ./build/strict-debug/lamina.exe examples/sdl.lm
PATH="$PWD/build/snake-plugin:$PATH" ./build/strict-debug/lamina.exe examples/snake.lm
```

Linux 使用 `LD_LIBRARY_PATH="$PWD/build/snake-plugin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"`，
macOS 使用 `DYLD_LIBRARY_PATH="$PWD/build/snake-plugin${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"`，
再运行 `./build/strict-debug/lamina examples/sdl.lm` 或 `examples/snake.lm`。
自定义安装的 SDL3 动态库目录也须加入对应搜索路径。CI 的 Windows UCRT64
Debug/Release 任务会独立重建该插件，不将 SDL3 加入发布包的运行时依赖。

普通测试和 sanitizer 测试均运行至完成或人工取消，CTest 测试项、预设与 CI
命令显式使用 `TIMEOUT=0`。验证脚本和 CI 作业的显式限时已移除；托管运行器
仍受平台自身的执行上限约束。性能预算按完成后的实测结果核验。

默认构建已接入自有数学内核。Windows Debug 全量 CTest 已通过 298/298 项，
Windows/Linux 生产安装消费已通过；Linux ASan/UBSan 和 TSan 各累计通过全部
298 个用例。

## 当前功能快照（已实现）

> 与 LSR 000 完整规范的差异对照见下节。

- **词法**：关键字 `func return if else let var const unit module use and or loop break continue as
  while for in not import sym static`、数字（`_` 分隔）、字符串转义、`#` 行注释、运算符
  `+ - * / % ^ == != < <= > >= === = |> -> => ! . ...`。
- **语法**：
  - 绑定：`let`（只读）/ `var`（可变），支持显式类型标注。
  - 函数：`func f(a int, b text, ...) -> frac { ... }`，末尾表达式作隐式返回值；
    可变参数 `...`；原生函数绑定 `func f(...) -> int = "symbol"`；动态库绑定 `static "lib"`。
  - 控制流：表达式化 `if / else if / else`、`loop`（可选循环次数）、`break`、`continue`、
    `return`、块表达式。
  - 表达式：调用、数组字面量 `[a, b, c]`、下标 `a[i]`、`.` 成员访问（模块导出）、
    管道 `|>`（语法糖）、一元 `-` `!` `not`、二元 `+ - * / % ^ == != < <= > >= and or`。
  - 模块：`import a.b.c`（`.lm` 源模块）、模块内符号通过 `a.b` 访问。
- **类型与数学值**：`num` 承载标量数学表达式与命题，`int`、`frac`、`real`、`complex`
  为数域约束；另有 `bool`、`text`、`cptr`、`null`、可空 `T?`、数组、元组、集合、
  区间、向量、矩阵、量纲数值和代数数据类型。十进制源码字面量保持精确，
  近似值使用带工作精度的自有 Decimal；`===` 返回 `Equivalent`、`Different` 或 `Unknown`。
- **数学模块**：`std.math`、`std.linalg`、`std.stats`、`std.random`、`std.units` 与 CAS
  模块通过新内核提供数值与符号计算。raw 接口以 `Result<T, MathError>` 区分执行失败；
  raising 接口解包成功结果并抛出失败，数学条件与未求值结果仍保留在任务载体中。
  积分等使用 `conditions.ExpressionResult`，坐标微分等使用 `GeometryResult<T>`；
  详细规则见 [CAS 契约](docs/cas-contracts.md)。
- **运行时**：寄存器虚拟机、引用计数对象、函数/递归、模块对象、代数数据类型匹配，以及基于
  `dyncall` 的 FFI（含 C 变参，如 `printf`）。

## 与 LSR 000 的差距（尚未实现）

- `const` 编译期常量、`while`、`for ... in ...` 循环与推导式。
- `table`，以及广播运算符 `.* .+ .- ./ .^`、关系广播 `.== .< ...`、整除 `//`、
  转置 `'` 和 `\` 左除。
- Lambda（LSR-006）。
- 元组解构与完整的 LSR 标准库覆盖。

## 架构

### 编译流水线

```
源文件 (*.lm)
   │  Lexer（compiler/lexer.cpp）
   ▼
Token 流
   │  Parser（compiler/parser.cpp）
   ▼
AST（compiler/ast）
   │  TypeCkContext（compiler/hir/type_checker.cpp）
   ▼
HIR 类型检查 / 模块符号表
   │  MirBuilder（compiler/mir/mir_builder.cpp）
   ▼
MIR（compiler/mir/，定义见 docs/mir.md）
   │  Assembler（compiler/assembler.cpp）
   ▼
字节码模块 CodeModuleObj（格式见 docs/binary.md）
   │  LaminaVM::run（runtime/vm.cpp）
   ▼
执行（虚拟机 + dyncall FFI）
```

各阶段可通过 `Compiler`（`compiler/compiler.hpp`）状态机组合：
`lex → parse → sema → build → assemble`。`lmx.cpp` 以 C ABI（`include/lmx.h`）暴露
`lmx_doFile / lmx_doString / lmx_vmRunModule / lmx_moduleToFile` 等接口。

### 运行时

- `Value`（`runtime/object/value.hpp`）：带 kind 标签的值容器，承载标量、对象引用和
  FFI 调用数据。
- `Object` 体系（`runtime/object/`）：引用计数对象，覆盖字符串、数组、模块、代数数据类型、
  数学容器和符号表达式包装。
- `LaminaVM`（`runtime/vm.cpp`）：执行算术、容器、控制流、函数、模块和原生调用指令。
- 函数帧按字节码使用的局部槽和实参数量分配空间，退出时释放槽中的对象引用；FFI
  调用复用每个虚拟机的 `DCCallVM`。
- 原生 `bool` 返回值按 C++ ABI 的低字节读取：`dyncall` 的 `DCbool` 是 `int`，
  x86_64 上返回寄存器的高位可能保留其他数据。

## 目录结构

```
compiler/         编译器前端
  lexer.cpp       词法分析
  parser.cpp      语法分析
  ast/            AST 定义、TypePool（类型单例化）、AST 打印
  hir/            HIR 类型、类型检查器
  mir/            MIR 定义、MIR 生成器、MIR 打印
  cas/            CAS（符号计算）接入
  assembler.cpp   MIR → 字节码
  compiler.cpp    编译流水线封装
runtime/          运行时
  vm.cpp          寄存器虚拟机
  opcode.hpp      指令集
  binary.cpp      字节码读写
  gc.cpp          引用计数 GC
  object/         运行时对象和值包装
modules/std/      数学、线性代数、统计、随机数、单位与 CAS 标准模块
examples/         示例：fib / 99 / bernoulli / pipe / sdl / snake
docs/             设计文档：binary.md（字节码格式）、mir.md（MIR 定义）
include/lmx.h     运行时 C ABI（发行包中的公开头）
lmx.cpp           C ABI 实现，内建函数
main.cpp          lamina CLI
```

## 文档

- LSR 标准全集：<https://lsr.laminasys.org>
- LSR 000 核心语言规范（草案）：<https://lsr.laminasys.org/store/LSR-000.html>
- 字节码格式：`docs/binary.md`
- MIR 定义：`docs/mir.md`

---

## LSR 实现进度

> 状态列使用 LSR-001 定义的三态（Draft / Accepted / Applied）；"实现进度"为本仓库当前完成度。
> LSR 001 为流程规范，不涉及语言实现。

| LSR     | 标题                 | 状态    | 实现进度                                                                                                                                                           |
|---------|----------------------|---------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| LSR 000 | 核心语言规范（草案） | Draft   | **部分实现**：核心语言、模块、容器、`num`、可空类型、量纲、集合、CAS 与 FFI 有实现和注册测试；全量验收未完成 |
| LSR 001 | LSR 流程规范         | Applied | 不适用（流程文档，本仓库遵循其状态机约定） |
| LSR 002 | 标准常量             | Draft   | **部分实现**：数学与物理常量通过标准模块导出 |
| LSR 003 | C 扩展与插件         | Draft   | **部分实现**：保留 `lmx.h` 值句柄和外部 int64/double ABI；新数学桥为 `lmx_kernel_*`，Windows Release 安装消费与旧名拒绝通过，插件已重编验证 |
| LSR 004 | 标准库               | Draft   | **部分实现**：数学模块已接入自有 Kernel/Numeric/Decimal；raw/raising 接口保留条件与未求值载体，Windows Debug 全量测试通过，其余平台验收继续进行 |
| LSR 005 | 模式匹配             | Draft   | **部分实现**：代数数据类型构造器、通配分支、穷尽性与不可达分支检查已实现 |
| LSR 006 | Lambda 与类型推导    | Draft   | Lambda 尚未实现 |
| LSR 007 | `===` 数学等价判定   | Draft   | **部分实现**：`===` 与 CAS API 返回三态等价结果；注册 `compiler_syntax_equivalence` 回归 |
| LSR 008 | 量纲剥离             | Draft   | **部分实现**：量纲类型、单位声明、换算和剥离由正反语言测试覆盖 |
| LSR 009 | 集合与多结果返回     | Draft   | **部分实现**：集合运算、类型推导及 `Result` 返回已实现 |
| LSR 010 | 虚数单位与复数       | Draft   | **部分实现**：大写 `I`、符号分量、Decimal 复运算及主值分支接入新内核；组件验收不等同于全平台语言验收 |
| LSR 011 | 代数数据类型         | Draft   | **部分实现**：泛型 ADT、构造器与模式匹配已实现 |
| LSR 012 | 元组类型             | Draft   | **部分实现**：元组值和索引已实现；解构尚未实现 |
| LSR 013 | 集合类型             | Draft   | **部分实现**：集合字面量、运算、推导和 CAS 结果转换已实现 |
| LSR 015 | LMMP 接口            | Draft   | 不适用                                                                                                                                                             |
| [LSR 016](https://lsr.laminasys.org/store/LSR-016.html) | 数学值与符号操作 | Draft | **部分实现**：精确字面量、Decimal 工作精度、条件/未求值结果、机器编码与离线迁移已实现；最终整套集成验收待完成 |
