# Libdevice 接口规格

[返回接口目录](../README.md#libdevice-index)

本页依据 Triton-Ascend 开发提交 [`5670eefeb`](https://github.com/plzttm/triton-ascend/commit/5670eefeb7cad2c379dec09037f6fb667b74fd68) 的 `tla.libdevice` Buffer 接口。接口生成 `hivm.hir.custom`，不接收 Triton block tensor 或 SIMD 寄存器，不执行 GM 搬运，不分配输出，也不提供外部 bitcode 参数。

## 共同约束

- 执行位置为 Vector 核、VF 外，通常放在 `with tla.scope.vector():` 中；不得放在 `tla.scope.simd()`、`tla.scope.simt()` 或 Cube 执行域内。SIMT custom 使用混合启动元数据，不要求调用者创建 SIMT scope。
- 每个参数均为 `tla.buffer`，地址空间为 UB，offset 为 0。三角函数数据 shape 可为 `(N,)` 或 `(M, N)`，strides 分别为 `(1,)` 或 `(N, 1)`；尺寸均为编译期正整数。tanh/rint 仍只接受 `(N,)`。数据缓冲区仅支持 `tl.float32`；三角函数查找表固定为 `(320,)`、strides `(1,)`、`tl.int32`。
- 调用返回 `None`，结果写入指定目的 Buffer。调用者负责输入初始化、流水同步、缓冲区有效范围和底层存储的别名约束；前端只检查能够识别的形状、类型和句柄关系，不是完整的重叠分析器。
- 下述正整数范围表示前端接受条件，不代表任意长度都能在设备上编译或执行。实际长度仍受 UB 容量及对应后端库实现限制。

实现与验证范围：[源码及待决项](../tracking/libdevice.md#libdevice-001)。离线用例覆盖 custom ABI 和前端校验，不等于真卡数值验证。

<a name="api-tla-libdevice-sin"></a>

## tla.libdevice.sin

签名：`tla.libdevice.sin(src, table, dst)`

返回：`None`。按元素计算弧度输入的正弦并写入 `dst`，输出为 `tl.float32`。

编译表示：按数据 rank 生成 `hivm.hir.custom "sin_fp32_simt_1d"` 或 `"sin_fp32_simt_2d"`，VECTOR / SIMT / PIPE_V / always_inline。二维缓冲区保留 rank，不展平成一维。

| 参数名 | 参数含义 | 参数类型 | 合法参数范围 | 其他约束 | 默认值 |
| --- | --- | --- | --- | --- | --- |
| `src` | 弧度输入 | `tla.buffer` | UB，`tl.float32`，`(N,)` 或 `(M, N)`，`M, N > 0` | 满足共同约束 | 必填 |
| `table` | Payne–Hanek 查找表 | `tla.buffer` | UB，`tl.int32`，`(320,)` | 调用者预先装载与编译器库匹配的表数据；不能使用任意整数表代替 | 必填 |
| `dst` | 正弦输出 | `tla.buffer` | UB，`tl.float32`，`(N,)` 或 `(M, N)` | rank 和 shape 与 `src` 一致；三个缓冲区存储必须两两不重叠，不支持原地计算 | 必填 |

**调用示例**

前提：`x`、`y` 指向 64 个 float32 元素，`t` 指向正确的 320 个 int32 表项；搬运和计算间由调用者按流水关系同步。

```python
@tla.jit
def example(x, t, y):
    with tla.scope.vector():
        src = tla.alloc((64,), tl.float32)
        table = tla.alloc((320,), tl.int32)
        dst = tla.alloc((64,), tl.float32)
        tla.load_gm_to_ub(tla.view(x, (64,)), src)
        tla.load_gm_to_ub(tla.view(t, (320,)), table)
        tla.libdevice.sin(src, table, dst)
        tla.store_ub_to_gm(dst, tla.view(y, (64,)))
```

<a name="api-tla-libdevice-cos"></a>

## tla.libdevice.cos

签名：`tla.libdevice.cos(src, table, dst)`

返回：`None`。按元素计算弧度输入的余弦并写入 `dst`，输出为 `tl.float32`。

编译表示：按数据 rank 生成 `hivm.hir.custom "cos_fp32_simt_1d"` 或 `"cos_fp32_simt_2d"`，VECTOR / SIMT / PIPE_V / always_inline。

| 参数名 | 参数含义 | 参数类型 | 合法参数范围 | 其他约束 | 默认值 |
| --- | --- | --- | --- | --- | --- |
| `src` | 弧度输入 | `tla.buffer` | UB，`tl.float32`，`(N,)` 或 `(M, N)`，`M, N > 0` | 满足共同约束 | 必填 |
| `table` | Payne–Hanek 查找表 | `tla.buffer` | UB，`tl.int32`，`(320,)` | 调用者预先装载与编译器库匹配的表数据 | 必填 |
| `dst` | 余弦输出 | `tla.buffer` | UB，`tl.float32`，`(N,)` 或 `(M, N)` | rank 和 shape 与 `src` 一致；三个缓冲区存储必须两两不重叠，不支持原地计算 | 必填 |

调用方式与 [sin 示例](#api-tla-libdevice-sin) 相同，将计算行替换为 `tla.libdevice.cos(src, table, dst)`。

<a name="api-tla-libdevice-sincos"></a>

## tla.libdevice.sincos

签名：`tla.libdevice.sincos(src, table, dst_sin, dst_cos)`

返回：`None`。一个 custom 调用同时计算正弦和余弦，分别写入 `dst_sin` 和 `dst_cos`；两者均为 `tl.float32`，不返回 Python tuple。

编译表示：按数据 rank 生成 `hivm.hir.custom "sincos_fp32_simt_1d"` 或 `"sincos_fp32_simt_2d"`，VECTOR / SIMT / PIPE_V / always_inline；输出顺序为正弦、余弦。无新增 rank 参数，由缓冲区 shape 选择。

| 参数名 | 参数含义 | 参数类型 | 合法参数范围 | 其他约束 | 默认值 |
| --- | --- | --- | --- | --- | --- |
| `src` | 弧度输入 | `tla.buffer` | UB，`tl.float32`，`(N,)` 或 `(M, N)`，`M, N > 0` | 满足共同约束 | 必填 |
| `table` | Payne–Hanek 查找表 | `tla.buffer` | UB，`tl.int32`，`(320,)` | 调用者预先装载与编译器库匹配的表数据 | 必填 |
| `dst_sin` | 正弦输出 | `tla.buffer` | UB，`tl.float32`，`(N,)` 或 `(M, N)` | rank 和 shape 与 `src` 一致 | 必填 |
| `dst_cos` | 余弦输出 | `tla.buffer` | UB，`tl.float32`，`(N,)` 或 `(M, N)` | rank 和 shape 与 `src` 一致；四个缓冲区存储必须两两不重叠 | 必填 |

在 sin 示例中另行分配 `dst_cos = tla.alloc((64,), tl.float32)`，使用 `tla.libdevice.sincos(src, table, dst, dst_cos)`；两份输出各自写回。

二维调用将所有数据 Buffer 和 GM 数据视图统一改为例如 `(2, 32)`，表仍为 `(320,)`。仅支持连续行主序，不支持转置、带行间空隙或非零 offset 的二维视图；底层模板支持的其他布局不代表本接口已经开放。

<a name="api-tla-libdevice-tanh"></a>

## tla.libdevice.tanh

签名：`tla.libdevice.tanh(src, dst, high_precision=False)`

返回：`None`。按元素计算双曲正切，写入 `dst`，输出为 `tl.float32`。

编译表示：`high_precision=False` 生成 `fast_tanh_fp32`，`True` 生成 `tanh_fp32`；均为 VECTOR / SIMD / PIPE_V / always_inline 的 `hivm.hir.custom`。不需要查找表或显式 workspace。

| 参数名 | 参数含义 | 参数类型 | 合法参数范围 | 其他约束 | 默认值 |
| --- | --- | --- | --- | --- | --- |
| `src` | 输入 | `tla.buffer` | UB，`tl.float32`，`(N,)`，`N > 0` | 满足共同约束 | 必填 |
| `dst` | 双曲正切输出 | `tla.buffer` | UB，`tl.float32`，`(N,)` | shape 与 `src` 一致；存储不重叠或与 `src` 为同一缓冲区，不允许部分重叠 | 必填 |
| `high_precision` | 选择库实现 | 编译期 `bool` | `False` / `True` | 可传 `tl.constexpr` 包装的 bool；不接受整数 0/1、字符串或运行时 tensor；误差界未由该接口规定 | `False` |

**调用示例**

前提：`x`、`y` 指向 64 个 float32 元素；示例展示同一缓冲区原地计算。

```python
@tla.jit
def example(x, y):
    with tla.scope.vector():
        src = tla.alloc((64,), tl.float32)
        tla.load_gm_to_ub(tla.view(x, (64,)), src)
        tla.libdevice.tanh(src, src, high_precision=True)
        tla.store_ub_to_gm(src, tla.view(y, (64,)))
```

<a name="api-tla-libdevice-rint"></a>

## tla.libdevice.rint

签名：`tla.libdevice.rint(src, dst)`

返回：`None`。将输入舍入到最近整数，正好居中时取偶数，结果仍为 `tl.float32`，不转换为整数 dtype。

编译表示：`hivm.hir.custom "rint_fp32"`，VECTOR / SIMD / PIPE_V / always_inline。不需要查找表或显式 workspace。

| 参数名 | 参数含义 | 参数类型 | 合法参数范围 | 其他约束 | 默认值 |
| --- | --- | --- | --- | --- | --- |
| `src` | 待舍入输入 | `tla.buffer` | UB，`tl.float32`，`(N,)`，`N > 0` | 满足共同约束 | 必填 |
| `dst` | 浮点格式的舍入结果 | `tla.buffer` | UB，`tl.float32`，`(N,)` | shape 与 `src` 一致；存储不重叠或与 `src` 为同一缓冲区，不允许部分重叠 | 必填 |

调用方式与 [tanh 示例](#api-tla-libdevice-tanh) 相同，将计算行替换为 `tla.libdevice.rint(src, src)`。该语义依据前端声明；当前离线测试不验证舍入的数值实现，后端 `rint_fp32` 符号及特殊值行为见评审待决项。
