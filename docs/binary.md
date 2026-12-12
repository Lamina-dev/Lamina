# Lamina 二进制字节码定义

当前版本为 `0x00000005`。多字节整数按小端序编码；常规指令占四字节，`CallVariadic` 占八字节。opcode 编号由 `runtime/opcode.hpp` 的枚举顺序决定。加载器检查 magic 和版本，源码编译路径重新生成旧缓存。

## 文件布局

| 顺序 | 字段 | 编码 |
| --- | --- | --- |
| 1 | Magic | `u32 = 0x434D4C00` |
| 2 | Version | `u32 = 0x00000005` |
| 3 | Functions | `u64 payload_size`，随后为函数记录 |
| 4 | Constants | `u64 payload_size`，随后为常量记录 |
| 5 | Native functions | `u64 payload_size`，随后为原生库名和函数记录 |
| 6 | Imports | `u64 payload_size`，随后为导入模块路径 |
| 7 | Entry code | `u64 bytecode_size`，随后为模块入口指令 |

各 section 的 `payload_size` 统计其后有效载荷的字节数。记录数量由 section 边界确定；入口代码使用独立长度。

## Functions

每条函数记录依次包含：

| 字段 | 编码 | 含义 |
| --- | --- | --- |
| BytecodeLen | `u32` | 指令序列的字节数 |
| Arity | `u8` | 源码形参数量 |
| Contract | `u16` | 函数签名的 NumericContract 常量池索引 |
| Bytecode | `u8[BytecodeLen]` | 函数指令 |

VM 使用 arity 检查普通函数和回调调用。模块入口单独存放，局部变量槽数量由指令计算。

## Constants

每条记录以 `u8 tag` 开始。

| Tag | 类型 | 载荷 |
| --- | --- | --- |
| 0 | Str | `u32 length`、`u8[length]` |
| 1 | Arr | `u32 count`、紧凑常量记录表、附属载荷 |
| 2 | AdtConstructor | `u16 type_name_length`、`u16 constructor_length`、`u8 field_count`、类型名和构造器名的字节 |
| 3 | ExactNumber | `u32 length`、有限精确整数或有理数的 Kernel 编码 |
| 4 | NumericContract | `u32 length`、递归类型约束描述符 |
| 5 | NumericConversion | `u32 length`、递归形状和精确比例转换描述符 |
| 6 | MathConstant | `u32 length`、闭合有限标量的 Kernel 编码，保留近似负载与工作精度 |
| 7 | NativeArgumentKinds | `u32 length`、每个调用实参对应的 NativeAbiKind 字节 |

字符串和名称的定长字节字段使用显式长度。原生名称与导入路径使用下文的 NUL 结尾编码。

在当前 64 位平台上，`Arr` 的记录表每项占九字节：一个 tag 和八字节重定位槽。Str、ExactNumber、MathConstant 的长度及实体依次放在记录表之后，加载时重定位记录。布局定义位于 `runtime/binary.hpp`。

所有数值字面量和编译器生成的数组下标使用模块拥有的常量池。ExactNumber 在加载时解码一次，执行 `New` 指令时共享不可变数值；这一生命周期使重复加载常量和唯一数组路径写入保持零数值节点分配。十进制与科学计数字面量保持精确值。非法编码产生模块加载错误，取消和资源失败保留原类别。

v5 统一了整数与其他精确数的常量表示，并移除了立即整数指令。v1–v4 字节码需要从源码重编；持久化数学图继续使用自己的格式标识。

### NumericContract

描述符承载标量数域、数组、元组、nullable、静态单位、具名泛型实例及函数签名。泛型实例身份随值保留，函数擦除边界仍检查其可用契约。编码与解析分别由 `compiler/assembler.cpp` 的 `write_cp_contract` 和 `runtime/numeric.cpp` 的 `parse_contract`、`native_numeric_contract` 定义。

基础 tag 0–4 分别表示任意位置、标量数域、数组、元组和 nullable；标量数域为 `Any=0`、`Integer=1`、`Rational=2`、`Real=3`、`Complex=4`。标量描述字节的最高位 `0x80` 要求原生具体数值物化，适用于 Rational/Complex。

单位 tag 5 保存长度前缀的显示标签、精确比例图、量纲幂列表及标量子描述符。量纲幂的名称和指数均有显式长度。NumericConversion 单独保存递归形状和精确比例，执行已声明的系数归一化；静态量纲信息归属于类型契约。

其余类型 tag 及具名类型定义表由上述编码器和解析器共同维护。函数记录和原生声明通过常量池索引引用完整描述符，加载时解析并检查边界、深度、节点预算及签名元数。

## Native functions

section 首先保存 NUL 结尾的库名；空库名表示空原生声明。随后每条函数记录包含：

| 字段 | 编码 | 含义 |
| --- | --- | --- |
| name | NUL 结尾字符串 | 实际 C 符号名 |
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

源码 int/real 的原生边界分别使用 Int64/Double；num/frac/complex 和容器使用 Value。源码约束、ABI 种类和私有 ValueKind 分别承担类型检查、调用约定和运行时存储职责。

Value 参数借用现有槽。VM 接管返回句柄后先处理错误载荷，再检查返回约束，最后移动值并释放句柄槽；返回 nullptr 传输 ResourceLimit。需要跨调用保存的参数由扩展调用 `lmx_valueCopy` 获得拥有权，最后调用 `lmx_valueRelease`。

参数与返回约束保存在 NativeFuncObj 中。直接调用、函数值调用和 invoke 共用原生分派与契约检查；函数值保留可检查的签名和泛型实例身份。单位定义在模块加载时解码，静态单位值以声明刻度的系数跨越数值 ABI。

内建需要完整文本的绑定使用 TextObject，例如 `lmx_kernel_cas_parse_serialized_expr`；该表示保留嵌入 NUL 和完整字节长度。普通扩展的 text 参数使用 NUL 结尾的 C 字符串，源码 `-> null` 对应 C void。

C 可变参数使用调用处的 NativeArgumentKinds 元数据选择 ABI 表示。外部 Int64/Double 的具体数值物化与范围检查由统一数值入口执行；内建格式化按格式说明处理数学值，所需暂存对象存活至调用返回。显式外部 binary64 转换遵循 [数值契约](numeric-contracts.md)。

导入的原生函数保存在所属模块的 native 表中，按源码绑定名与实际 C 符号选择槽位，保留同一 C 符号的不同声明约束。每个模块持有动态库句柄；`liblamina` 从当前运行库所在目录加载。

## Imports

每项为 NUL 结尾的缓存相对路径。加载位置为模块源根目录下的 `_lm_cache/<path>`；顺序决定模块索引。编译器从源码解析导入，并在生成字节不同于已有产物时更新缓存。

## 路径写入与数学指令

下表列出主要数学及调用指令。第一字节均为 opcode，其余字节按表编码。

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

PathStore 的下标按 `regs[255-i]` 暂存。编译器先计算 RHS，再由外向内计算各下标，每项一次；VM 在验证完整路径后分离共享路径并提交根绑定。
