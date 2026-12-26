# Lamina 字节码格式

版本 `0x00000008`，多字节整数按小端序编码。长度和偏移均以字节计。

## 文件布局

| 顺序 | 字段 | 编码 |
| --- | --- | --- |
| 1 | Magic | `u32 = 0x434D4C00` |
| 2 | Version | `u32 = 0x00000008` |
| 3 | Functions | `u64 payload_size`，随后为函数记录 |
| 4 | Constants | `u64 payload_size`，随后为常量记录 |
| 5 | Native functions | `u64 payload_size`，随后为原生库名和函数记录 |
| 6 | Imports | `u64 payload_size`，随后为导入模块路径 |
| 7 | Entry code | `u64 bytecode_size`，随后为模块入口指令 |
| 8 | Source map（可选） | `u64 payload_size`，随后为源码文件名及位置记录 |

各段长度只计载荷，读取记录直到段尾。源码映射以 `u32` 长度和文件名字节开头，随后按指令偏移递增记录 `(u64 offset, u32 line, u32 column)`。偏移从文件头算起，行号和字节列号从 1 开始。

## Functions

每条函数记录依次包含：

| 字段 | 编码 | 含义 |
| --- | --- | --- |
| BytecodeLen | `u32` | 指令序列的字节数 |
| Arity | `u8` | 源码形参数量 |
| Contract | `u16` | 函数签名的 NumericContract 常量池索引 |
| Bytecode | `u8[BytecodeLen]` | 函数指令 |

## Constants

每条记录以 `u8 tag` 开始。

| Tag | 类型 | 载荷 |
| --- | --- | --- |
| 0 | Str | `u32 length`、`u8[length]` |
| 1 | Arr | `u32 count`、紧凑常量记录表、附属载荷 |
| 2 | ExactNumber | `u32 length`、有限精确整数或有理数的 Kernel 编码 |
| 3 | NumericContract | `u32 length`、递归类型约束描述符 |
| 4 | NumericConversion | `u32 length`、递归形状和精确比例转换描述符 |
| 5 | MathConstant | `u32 length`、闭合有限标量的 Kernel 编码，保留近似负载与工作精度 |
| 6 | NativeArgumentKinds | `u32 length`、每个调用实参对应的 NativeAbiKind 字节 |

`Arr` 表项由 `u8 tag` 和一个指针宽度的重定位槽组成，在 64 位平台上共 9 字节。字符串和数值的长度及内容按表项顺序紧随其后。见 [binary.hpp](../runtime/binary.hpp)。

### NumericContract

基础 tag 0–4 分别表示任意位置、标量数域、数组、元组和 nullable；标量数域为 `Any=0`、`Integer=1`、`Rational=2`、`Real=3`、`Complex=4`。标量描述字节的最高位 `0x80` 要求原生具体数值物化，适用于 Rational/Complex。

单位 tag 5 保存长度前缀的显示标签、精确比例图、量纲幂列表及标量子描述符。量纲幂的名称和指数均有显式长度。`NumericConversion` 只存递归形状和精确比例。

基础类型 tag 6 后接 `u8 ValueKind` 和 `u8 ObjectKind`，无对象子类型时后者为 `255`。有序 Gröbner 基 `basis` 的契约是 `6, 20, 255`；它与 `set<num>` 不可互换。

完整编码见 [write_cp_contract](../compiler/assembler.cpp)，解码见 [parse_contract](../runtime/numeric.cpp)。

## Native functions

section 首先保存 NUL 结尾的库名；空库名表示空原生声明。随后每条函数记录包含：

| 字段 | 编码 | 含义 |
| --- | --- | --- |
| name | NUL 结尾字符串 | C 符号名，或 `liblamina` 中以 `@` 开头的稳定内建键 |
| arg_count | `u8` | ABI 参数项数量 |
| arg_types | `u8[arg_count]` | NativeAbiKind |
| ret_type | `u8` | NativeAbiKind |
| arg_contracts | `u16[arg_count]` | 参数 NumericContract 常量池索引，包含 VarArgs 标记对应项 |
| ret_contract | `u16` | 返回值 NumericContract 常量池索引 |

| 值 | NativeAbiKind | C ABI 表示 |
| --- | --- | --- |
| 0 | Void | void 返回值 |
| 1 | Int64 | `int64_t` |
| 2 | Bool | bool |
| 3 | Double | binary64 |
| 4 | Text | C 字符串 |
| 5 | Value | 借用 `const LmValue*` 参数、拥有的 `LmValue*` 返回值 |
| 6 | Pointer | 私有指针绑定 |
| 7 | VarArgs | 末尾可变参数标记 |
| 8 | TextObject | 私有字符串对象绑定 |

内建记录的参数和返回类型均为 `Value`。加载器按键查表，逐项核对参数与返回契约。调用时按源码顺序借用寄存器中的值，结果由调用方持有。外部库仍按 C 符号解析。版本 8 更新了 `std.cas.equation_solving` 的函数槽和返回契约，版本 7 及更早的模块须从源码重新编译。

外部 C 函数的 `int` 和 `real` 分别使用 `Int64` 和 `Double`，`num`、`frac`、`complex`、`basis` 和容器使用 `Value`。内部数学调用按 `@模块.键` 查内建表，参数和返回类型均为 `Value`。`Text` 以 NUL 结尾，`TextObject` 按长度读取，可含 NUL。

## Imports

每项是以 NUL 结尾的相对路径，指向模块源根目录下的 `_lm_cache/<path>`。记录顺序决定模块索引。

## 指令

首字节为 [opcode](../runtime/opcode.hpp)。除 `CallVariadic` 占 8 字节外，每条指令占 4 字节。下表列出部分指令的其余字段。

| 指令 | 操作数字段 | 行为 |
| --- | --- | --- |
| PathStore | `root_local:u8, index_count:u8, value_reg:u8` | 对真实局部绑定执行路径写时复制 |
| EqvConst | `dst:u8, state:u8, reserved:u8` | 写入 Equivalent=0、Different=1、Unknown=2 |
| Equivalent | `dst:u8, lhs:u8, rhs:u8` | 使用默认证明配置计算三态等价 |
| CheckNumeric | `dst:u8, src:u8, constraint:u8` | 检查源码数学数域，constraint 为 0–4 |
| CheckContract | `value_reg:u8, constant_index:u16` | 应用递归 NumericContract |
| CheckInt64 | `dst:u8, src:u8, reserved:u8` | 求具体整数并检查 int64 范围 |
| CheckCondition | `dst:u8, src:u8, reserved:u8` | 消费 bool 或数学关系，未决条件报 Inconclusive |
| Approximate | `dst:u8, value_reg:u8, precision_reg:u8` | 按显式正整数十进制有效位数执行部分近似 |
| CountInit | `dst:u8, src:u8, reserved:u8` | 求具体非负机器循环计数 |
| CountNext | `counter_local:u8, exit_offset:i16` | 零时按当前 ip 相对偏移退出，否则减一并继续 |
| Not | `dst:u8, src:u8, reserved:u8` | 布尔取反或数学关系逻辑取反 |
| Symbol | `dst:u8, name_reg:u8, reserved:u8` | 创建默认复标量符号 |
| ImaginaryUnit | `dst:u8, reserved:u16` | 取得精确虚数单位 |
| GetNativeFunc | `dst:u8, native_index:u16` | 取得当前模块原生函数 |
| GetModuleNativeAttr | `dst:u8, native_index:u16` | 从寄存器 0 指向的导入模块取得原生函数 |
| New | `dst:u8, constant_index:u16` | 读取模块拥有的常量 |
| DeclareType | `value_reg:u8, contract_index:u16` | 检查并保留声明类型身份 |
| ConvertNumericContract | `value_reg:u8, conversion_index:u16` | 按精确比例和递归形状转换系数 |
| CallVariadic | `callable:u8, argc:u8, reserved:u8, argument_kinds_index:u16, reserved:u16` | 按调用处 ABI 元数据执行可变参数调用，共八字节 |

`PathStore` 的第 `i` 个下标存放在 `regs[255-i]`。`CallVariadic` 的 `argument_kinds_index` 指向常量池中的 `NativeArgumentKinds`。
