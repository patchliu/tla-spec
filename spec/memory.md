# 内存接口规格

[返回接口目录](../README.md)

以下 DMA、L0 搬运、填充、索引收集和累积运算约束面向 Ascend950（RegBase）。

<a name="api-tla-alloc"></a>

## tla.alloc

计划签名：`tla.alloc(shape, dtype, space=None)`

返回：tla.buffer。

分配由 `space` 指定地址空间。多缓冲版本数通过 [tla.annotate_multi_buffer](schedule.md#api-tla-annotate-multi-buffer) 单独标注。

| 参数名 | 参数含义 | 参数类型 | 合法参数范围 | 其他约束 | 默认值 |
| --- | --- | --- | --- | --- | --- |
| `shape` | 逻辑形状 | tuple[int, ...] / list[int] | 非空正整数组 | 按元素计。 | 必填 |
| `dtype` | 元素类型 | 编译期 tl.dtype | 可物化为 memref 元素的整数或浮点 dtype | 分配类型须同时满足该空间的内存规划和后续操作的 dtype 约束。 | 必填 |
| `space` | 指定地址空间 | 编译期 tla.AddressSpace / str / None | 地址空间：UB / L1 / L0C（已确认分配路径） | 省略或传 None 时为 UB。GM 禁止 alloc，L0A_SF/L0B_SF 无映射。其他有空间映射的名字不自动获得分配支持。 | None |

**调用示例**

```python
@tla.jit
def example():
    with tla.scope.vector():
        tile = tla.alloc((16, 16), tl.float16, space='ub')
```

仓库测试：[tla_ut/scope/pointer_abi.py](https://github.com/triton-lang/triton-ascend/blob/074cf62907f815694a01e5cdc4ac78a90610ae82/third_party/ascend/unittest/tla_ut/scope/pointer_abi.py#L15)。

<a name="api-tla-reshape"></a>

## tla.reshape

签名：`tla.reshape(src, shape)`

返回：tla.buffer。

仅支持静态形状：`src` 的 shape 与 strides 须在编译期已知，`shape` 各维须为编译期正整数；不支持运行时计算的形状。

| 参数名 | 参数含义 | 参数类型 | 合法参数范围 | 其他约束 | 默认值 |
| --- | --- | --- | --- | --- | --- |
| `src` | 源数据 | tla.buffer | 地址空间及数据类型继承源缓冲区 | 源的静态 strides 必须等于其形状对应的 row-major strides。允许非零或动态 offset，结果继承 offset。 | 必填 |
| `shape` | 逻辑形状 | tuple[int, ...] / list[int] | 非空正整数组 | 各维须为编译期正整数，reshape 后元素总数相同。 | 必填 |

**调用示例**

x_ub 为连续的 16×16 UB 缓冲区。

```python
@tla.jit
def example(x_ub, y):
    flat = tla.reshape(x_ub, (256,))
    tla.store_ub_to_gm(flat, tla.view(y, (256,)))
```

仓库测试：[tla_ut/vector/subview.py](https://github.com/triton-lang/triton-ascend/blob/074cf62907f815694a01e5cdc4ac78a90610ae82/third_party/ascend/unittest/tla_ut/vector/subview.py#L64)。

<a name="api-tla-view"></a>

## tla.view

签名：`tla.view(src, shape, strides=None, offsets=None)`

返回：tla.buffer。

视图固定为 GM，不提供地址空间参数。`src` 须为 GM kernel 指针，偏移按有符号 64 位元素索引计算，保留指针来源，并允许运行时标量参与指针地址计算。指针源的访问范围由调用者保证。不接受 tla.buffer 源，已有缓冲区的切片使用 [tla.subview](#api-tla-subview)，改秩使用 [tla.reshape](#api-tla-reshape)。

仅支持静态形状与静态步长：`shape` 和 `strides` 须为编译期正整数；`offsets` 可为编译期整数或运行时整数标量。

| 参数名 | 参数含义 | 参数类型 | 合法参数范围 | 其他约束 | 默认值 |
| --- | --- | --- | --- | --- | --- |
| `src` | 源数据 | 标量 Triton 指针 | GM kernel 指针；元素须为整字节宽的整数或浮点 | 指针源继承指针元素类型。 | 必填 |
| `shape` | 逻辑形状 | tuple[int, ...] / list[int] | 非空正整数组 | 各维须为编译期正整数，按元素计。 | 必填 |
| `strides` | 各轴步长 | tuple[int, ...] / list[int] / None | 非空正整数组 / None | 各轴须为编译期正整数。与结果秩相同。省略时使用 row-major。 | None |
| `offsets` | 基于源地址的元素偏移 | 编译期整数或整数标量 tl.tensor 组成的 tuple / None | 按元素计的整数偏移 / None | 维数须匹配结果秩，相对于指针。 | None |

**调用示例**

```python
@tla.jit
def example(x, dst_ub):
    tile = tla.view(x, (16, 16), offsets=(0, 0))
    tla.load_gm_to_ub(tile, dst_ub)
```

仓库测试：[tla_ut/scope/pointer_abi.py](https://github.com/triton-lang/triton-ascend/blob/074cf62907f815694a01e5cdc4ac78a90610ae82/third_party/ascend/unittest/tla_ut/scope/pointer_abi.py#L16)。

<a name="api-tla-subview"></a>

## tla.subview

签名：`tla.subview(src, offsets, sizes, strides=None)`

返回：tla.buffer。

编译表示：memref.subview。

支持 GM 与片上空间：`src` 须为 tla.buffer，结果继承源空间，不改变地址空间。标量指针不能直接传入；GM 缓冲区须先经 [tla.view](#api-tla-view) 从 kernel 指针建立。

仅支持静态形状与静态步长：`sizes` 和 `strides` 须为编译期正整数；`offsets` 可为编译期整数或运行时整数标量。

| 参数名 | 参数含义 | 参数类型 | 合法参数范围 | 其他约束 | 默认值 |
| --- | --- | --- | --- | --- | --- |
| `src` | 源数据 | tla.buffer | 地址空间：GM / UB / L1 / L0C；数据类型继承源缓冲区 | 同秩切片，结果与源共享存储，并保留源地址空间。 | 必填 |
| `offsets` | 相对于源视图的各轴逻辑元素偏移 | 编译期整数或整数标量 tl.tensor 组成的 tuple | 按元素计的整数偏移 | 维数须匹配。静态子视图越界拒绝，动态偏移由调用者保证。 | 必填 |
| `sizes` | 各轴要截取的元素个数 | tuple[int, ...] / list[int] | 非空正整数组 | 各维须为编译期正整数，按元素计。 | 必填 |
| `strides` | 各轴步长 | tuple[int, ...] / list[int] / None | 非空正整数组 / None | 各轴步长须为编译期正整数。与对应视图秩相同。省略时各轴相对步长为 1。结果 stride 为源 stride 与相对步长的乘积。 | None |

**调用示例**

x_ub 为至少 16×16 个元素的二维缓冲区，目的视图与子视图类型一致。

```python
@tla.jit
def example(x_ub, y):
    tile = tla.subview(x_ub, (0, 0), (16, 16))
    tla.store_ub_to_gm(tile, tla.view(y, (16, 16)))
```

仓库测试：[tla_ut/simd/predicate_views.py](https://github.com/triton-lang/triton-ascend/blob/074cf62907f815694a01e5cdc4ac78a90610ae82/third_party/ascend/unittest/tla_ut/simd/predicate_views.py#L39)。

<a name="api-tla-fill"></a>

## tla.fill

签名：`tla.fill(dst, value)`

返回：None。将同一个标量值写入目标缓冲区的每个元素。

| 参数名 | 参数含义 | 参数类型 | 合法参数范围 | 其他约束 | 默认值 |
| --- | --- | --- | --- | --- | --- |
| `dst` | 待填充的缓冲区 | tla.buffer | UB；float32 / bfloat16 / int32 | 连续、offset=0 的直接分配或等价 reshape；不支持 subview（含零偏移）、动态偏移或额外行间距。允许非对齐尾部。 | 必填 |
| `value` | 广播标量 | Python int / Python float | 仅限下表组合 | 整数须在 [-2**31,2**31-1] 内；浮点目的按目的类型舍入。不接受 bool 或 tensor（含标量 tl.tensor）。 | 必填 |

| 目的元素类型 | Python 常量 |
| --- | --- |
| float32 | int32 范围内的整数；float |
| bfloat16 | int32 范围内的整数；暂不支持 Python float |
| int32 | int32 范围内的整数；不接受 float |

**约束**

- 长度：元素数为正，`元素数 × sizeof(dtype)` 不得超过目标实际分配及可用 UB 空间。
- 数值：浮点常量按数值填充，不保证负零符号及 NaN 载荷的位级保持。
- 同步：填充完成后才能消费数据，复用缓冲区前须保证先前消费者完成。

<a name="ub-vector-constraints"></a>

## UB 索引收集与累积运算的共同约束

在 `tla.scope.vector()` 中、SIMD 和 SIMT VF 外调用 [vgather](#api-tla-vgather)、[vcumsum](#api-tla-vcumsum) 和 [vcumprod](#api-tla-vcumprod)。各缓冲区均位于 UB，形状为编译期正整数元组，按行主序连续排列，偏移为 0。`dst` 的存储区不得与任何输入重叠，换用同一块内存的 reshape 视图也不满足要求。

<a name="api-tla-vgather"></a>

## tla.vgather

`tla.vgather(src, indices, dst, axis=0) -> None`

调用作用域、布局和存储要求见 [UB 共同约束](#ub-vector-constraints)。

对每个输出位置读取一个索引。设 `N = src.shape[0]`，索引 `k` 为负时先加一次 `N`。若调整后 `0 <= k < N`，一维时写入 `dst[i] = src[k]`，二维时写入 `dst[i, j] = src[k, j]`。同一行的各列可选取不同的源行。

若调整后仍越界，跳过该位置的写入。需要确定的缺省值时，应先初始化 `dst`。刚分配的 UB 内容未定义。[tla.simd.vgather](simd.md#api-tla-simd-vgather) 接收向量索引并返回寄存器向量，本接口直接写入 UB。

| 参数名 | 参数含义 | 参数类型 | 合法参数范围 | 其他约束 | 默认值 |
| --- | --- | --- | --- | --- | --- |
| `src` | 源缓冲区 | tla.buffer | UB，float32 或 int32 | 一维或二维，与 `dst` 的秩、元素类型及非收集轴长度相同 | 必填 |
| `indices` | 逐元素索引 | tla.buffer | UB，int32 | 与 `dst` 同形状，索引按元素计 | 必填 |
| `dst` | 收集结果 | tla.buffer | UB，float32 或 int32 | 第 0 维长度由 `indices` 决定，可与 `src` 不同 | 必填 |
| `axis` | 收集轴 | 编译期 int | `0` | 从第 0 维选取元素 | `0` |

![负索引与越界保留](images/memory/vgather.svg)

**调用示例**

`x`、`idx`、`y` 分别指向 8 个 float32、int32 和 float32 元素。越界位置保留预填的 `-1.0`。

```python
@tla.jit
def gather(x, idx, y):
    with tla.scope.vector():
        src = tla.alloc((8,), tl.float32)
        indices = tla.alloc((8,), tl.int32)
        dst = tla.alloc((8,), tl.float32)
        tla.load_gm_to_ub(tla.view(x, (8,)), src)
        tla.load_gm_to_ub(tla.view(idx, (8,)), indices)
        tla.fill(dst, -1.0)
        tla.vgather(src, indices, dst)
        tla.store_ub_to_gm(dst, tla.view(y, (8,)))
```

仓库测试见 [buffer_ops.py](https://github.com/wzy1214/triton-ascend/blob/d7fbc63c0dfd0446d437f39a4ed6765b070aeab5/third_party/ascend/unittest/tla_ut/vector/buffer_ops.py#L41)。

<a name="api-tla-vcumsum"></a>

## tla.vcumsum

`tla.vcumsum(src, dst, axis=0, reverse=False, needs_compensation=False) -> None`

调用作用域、布局和存储要求见 [UB 共同约束](#ub-vector-constraints)。

沿第 0 维累加，其他坐标各自独立。位置 `i` 的结果包含当前位置的值。正向取第 0 项到第 `i` 项的和，反向取最后一项到第 `i` 项的和，结果都写在位置 `i`。

在 Ascend 950 上，长度为 `N` 的一维前缀和由编译器额外分配 `2 × ceil(N / 32)` 个 float32 元素的 UB 临时空间。计算 UB 用量时需计入这部分空间，调用方无需传入临时缓冲区。

启用补偿时，累加器保存加法舍入产生的低位误差，并将它带入下一次加法。输出仍为 float32，不保证与逐项顺序相加的结果逐位一致。

| 参数名 | 参数含义 | 参数类型 | 合法参数范围 | 其他约束 | 默认值 |
| --- | --- | --- | --- | --- | --- |
| `src` | 源缓冲区 | tla.buffer | UB，float32 | 一至三维。二维、三维时末维长度须为 8 的倍数 | 必填 |
| `dst` | 累加结果 | tla.buffer | UB，float32 | 与 `src` 同形状 | 必填 |
| `axis` | 累加轴 | 编译期 int | `0` | 沿第 0 维累加 | `0` |
| `reverse` | 反向累加 | 编译期 bool | `False` 或 `True` | 为真时从末项开始 | `False` |
| `needs_compensation` | 启用补偿求和 | 编译期 bool | `False` 或 `True` | 仅二维或三维输入可设为真 | `False` |

![同一列的正向和反向累加](images/memory/vcumsum.svg)

**调用示例**

`x` 和 `y` 均指向 64×16 的行主序 float32 矩阵，逐列从最后一行向上做补偿求和。

```python
@tla.jit
def column_sum(x, y):
    with tla.scope.vector():
        src = tla.alloc((64, 16), tl.float32)
        dst = tla.alloc((64, 16), tl.float32)
        tla.load_gm_to_ub(tla.view(x, (64, 16)), src)
        tla.vcumsum(src, dst, reverse=True, needs_compensation=True)
        tla.store_ub_to_gm(dst, tla.view(y, (64, 16)))
```

仓库测试见 [buffer_ops.py](https://github.com/wzy1214/triton-ascend/blob/d7fbc63c0dfd0446d437f39a4ed6765b070aeab5/third_party/ascend/unittest/tla_ut/vector/buffer_ops.py#L19)。

<a name="api-tla-vcumprod"></a>

## tla.vcumprod

`tla.vcumprod(src, dst, axis=0, reverse=False) -> None`

调用作用域、布局和存储要求见 [UB 共同约束](#ub-vector-constraints)。

沿第 0 维累乘，其他坐标各自独立。位置 `i` 的结果包含当前位置的值。正向取第 0 项到第 `i` 项的积，反向取最后一项到第 `i` 项的积，结果都写在位置 `i`。浮点乘法的结合顺序可能影响舍入结果。

| 参数名 | 参数含义 | 参数类型 | 合法参数范围 | 其他约束 | 默认值 |
| --- | --- | --- | --- | --- | --- |
| `src` | 源缓冲区 | tla.buffer | UB，float32 | 一至三维。二维、三维时末维长度须为 8 的倍数 | 必填 |
| `dst` | 累乘结果 | tla.buffer | UB，float32 | 与 `src` 同形状 | 必填 |
| `axis` | 累乘轴 | 编译期 int | `0` | 沿第 0 维累乘 | `0` |
| `reverse` | 反向累乘 | 编译期 bool | `False` 或 `True` | 为真时从末项开始 | `False` |

![正向和反向累乘](images/memory/vcumprod.svg)

**调用示例**

`x` 和 `y` 均指向 8 个连续的 float32 元素。

```python
@tla.jit
def prefix_product(x, y):
    with tla.scope.vector():
        src = tla.alloc((8,), tl.float32)
        dst = tla.alloc((8,), tl.float32)
        tla.load_gm_to_ub(tla.view(x, (8,)), src)
        tla.vcumprod(src, dst)
        tla.store_ub_to_gm(dst, tla.view(y, (8,)))
```

仓库测试见 [buffer_ops.py](https://github.com/wzy1214/triton-ascend/blob/d7fbc63c0dfd0446d437f39a4ed6765b070aeab5/third_party/ascend/unittest/tla_ut/vector/buffer_ops.py#L45)。
