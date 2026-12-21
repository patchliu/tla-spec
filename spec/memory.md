# 内存接口规格

[返回接口目录](../README.md)

以下内存接口的目标执行约束面向 Ascend950（RegBase）。显式改秩接口按 [PR #3777](https://github.com/triton-lang/triton-ascend/pull/3777) 的实现补充；前端与 IR 验证范围见 [MEMORY-006](../tracking/memory.md#memory-006)。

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

结果与 `src` 共享存储，不分配或复制元素。需要显式指定合并或拆分轴、处理动态尺寸或局部连续的 strided 布局时，分别使用 [tla.collapse_shape](#api-tla-collapse-shape) 和 [tla.expand_shape](#api-tla-expand-shape)；这两个接口不改变 `reshape` 的现有约束。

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

<a name="api-tla-collapse-shape"></a>

## tla.collapse_shape

签名：`tla.collapse_shape(src, reassociation)`

返回：tla.buffer。按显式分组将相邻源轴合并，结果 rank 严格小于源 rank。结果与源共享存储，保持元素类型、地址空间和 offset，不分配或搬运数据。

编译表示：一次 `memref.collapse_shape`；不推断分组，不插入复制、转置或其他补救操作。

| 参数名 | 参数含义 | 参数类型 | 合法参数范围 | 其他约束 | 默认值 |
| --- | --- | --- | --- | --- | --- |
| `src` | 待合并维度的源缓冲区 | tla.buffer | 已有合法缓冲区，rank 至少为 2；地址空间和元素类型继承源 | 不额外转换 dtype 或地址空间；仅要求各合并组内部满足连续性，组间可有间距。后续操作仍须满足各自的空间、dtype 和布局约束。 | 必填 |
| `reassociation` | 每个结果轴对应的源轴组 | 编译期 tuple / list，元素为轴号的 tuple / list | 非空且各组非空；轴号为编译期 int，不接受 bool | 按顺序恰好覆盖 `0..src.rank-1`，不重复、不跳轴、不换序；组数小于源 rank。 | 必填 |

**形状与布局约束**

- 结果每一维为对应组内源尺寸的乘积。组内任一维动态时，该结果维也为动态；调用者无需传入结果 shape。
- 支持静态或动态源尺寸、strides，以及非零或动态 offset。strides 与 offset 均以元素计，结果保留同一基址和 offset。
- 合并组内，忽略长度为 1 的轴后，相邻有效轴 `a`、`b` 须满足 `stride[a] = shape[b] * stride[b]`。最内层 stride 可以大于 1；不要求整个缓冲区为 row-major。长度为 1 的轴的任意 stride 不构成静态不连续。
- 已知的静态不连续在编译期拒绝。动态尺寸或步长导致无法静态判定时，由调用者保证运行时满足组内连续性及访问边界；不插入运行时检查。结果 stride 可能因动态尺寸而保持动态。
- 结果至少为一维，不支持等秩变换、零秩结果或轴置换。

**调用示例**

前提：`x` 指向合法 FP32 GM 存储。源形状为 `(4, 2, 32)`、步长为 `(128, 64, 1)`；仅合并前两轴，结果为形状 `(8, 32)`、步长 `(64, 1)` 的别名。

```python
@tla.jit
def example(x):
    src = tla.view(x, (4, 2, 32), strides=(128, 64, 1))
    merged = tla.collapse_shape(src, ((0, 1), (2,)))
```

仓库测试：[静态 strided 布局、单元素轴与非零 offset](https://github.com/triton-lang/triton-ascend/blob/b7eb678233e3cd2c5a1748dae47ca9b4df6b93be/third_party/ascend/unittest/tla_ut/vector/shape.py#L14)、[UB 连续布局](https://github.com/triton-lang/triton-ascend/blob/b7eb678233e3cd2c5a1748dae47ca9b4df6b93be/third_party/ascend/unittest/tla_ut/vector/shape.py#L39)、[动态组](https://github.com/triton-lang/triton-ascend/blob/b7eb678233e3cd2c5a1748dae47ca9b4df6b93be/third_party/ascend/unittest/tla_ut/vector/shape.py#L58)、[非法分组与不连续拒绝](https://github.com/triton-lang/triton-ascend/blob/b7eb678233e3cd2c5a1748dae47ca9b4df6b93be/third_party/ascend/unittest/tla_ut/vector/shape.py#L119)。这些用例仅验证前端 IR 和 TA lowering。

<a name="api-tla-expand-shape"></a>

## tla.expand_shape

签名：`tla.expand_shape(src, shape, reassociation)`

返回：tla.buffer。将每个源轴拆成显式指定的一组相邻结果轴，结果 rank 严格大于源 rank。结果与源共享存储，保持元素类型、地址空间和 offset，不分配或搬运数据。

编译表示：一次带显式结果尺寸的 `memref.expand_shape`；不自动推断分组或缺省尺寸，不插入复制或转置。

| 参数名 | 参数含义 | 参数类型 | 合法参数范围 | 其他约束 | 默认值 |
| --- | --- | --- | --- | --- | --- |
| `src` | 待拆分维度的源缓冲区 | tla.buffer | 已有合法缓冲区，rank 至少为 1；地址空间和元素类型继承源 | 可有非单位 stride、非零或动态 offset；后续操作仍须满足各自的空间、dtype 和布局约束。 | 必填 |
| `shape` | 完整结果形状，按元素计 | 编译期 tuple / list；每项为 int 或运行时整数标量 tl.tensor | 静态项为正整数；动态项运行时须为正 | 不接受 `-1`、None、Python bool、浮点或非标量 tensor；每组乘积及静态/动态属性须与对应源维匹配。 | 必填 |
| `reassociation` | 每个源轴对应的结果轴组 | 编译期 tuple / list，元素为轴号的 tuple / list | 非空且各组非空；轴号为编译期 int，不接受 bool | 组数等于源 rank，且小于结果 rank；按顺序恰好覆盖 `0..len(shape)-1`，不重复、不跳轴、不换序。 | 必填 |

**形状与布局约束**

- 对静态源维，该组所有结果尺寸须为编译期正整数，乘积等于源尺寸。对动态源维，该组至少含一个动态结果尺寸，允许多个动态尺寸；不允许借改秩将静态维改为动态维或将动态维固定为静态维。
- 动态组的实际乘积须在运行时等于对应源尺寸，动态尺寸须为正；调用者保证这些条件，不插入运行时检查，也不从源尺寸自动解出缺省维。
- 对源轴 `i` 的结果组 `(a, ..., b)`，组内最内层 `stride[b] = src.stride[i]`，其余步长按 `stride[j] = shape[j+1] * stride[j+1]` 向外展开。不同源轴之间原有间距保留；不要求源缓冲区整体连续。
- 地址空间、dtype、基址和 offset 不变。动态尺寸参与的步长可为动态；本接口不提供等秩 reshape 或轴置换。

**调用示例**

前提：`x` 指向合法 FP32 GM 存储。源形状为 `(8, 32)`、步长为 `(64, 1)`；拆分首轴后，结果形状为 `(4, 2, 32)`、步长为 `(128, 64, 1)`。

```python
@tla.jit
def example(x):
    src = tla.view(x, (8, 32), strides=(64, 1))
    split = tla.expand_shape(src, (4, 2, 32), ((0, 1), (2,)))
```

仓库测试：[静态 collapse/expand 往返](https://github.com/triton-lang/triton-ascend/blob/b7eb678233e3cd2c5a1748dae47ca9b4df6b93be/third_party/ascend/unittest/tla_ut/vector/shape.py#L14)、[单组多个动态结果尺寸](https://github.com/triton-lang/triton-ascend/blob/b7eb678233e3cd2c5a1748dae47ca9b4df6b93be/third_party/ascend/unittest/tla_ut/vector/shape.py#L77)、[尺寸、动态属性与 rank 的拒绝用例](https://github.com/triton-lang/triton-ascend/blob/b7eb678233e3cd2c5a1748dae47ca9b4df6b93be/third_party/ascend/unittest/tla_ut/vector/shape.py#L140)。这些用例仅验证前端 IR 和 TA lowering；动态源视图的规格范围仍见 [MEMORY-004](../tracking/memory.md#memory-004)。

<a name="api-tla-view"></a>

## tla.view

签名：`tla.view(src, shape, strides=None, offsets=None)`

返回：tla.buffer。

视图固定为 GM，不提供地址空间参数。`src` 须为 GM kernel 指针，偏移按有符号 64 位元素索引计算，保留指针来源，并允许运行时标量参与指针地址计算。指针源的访问范围由调用者保证。不接受 tla.buffer 源，已有缓冲区的切片使用 [tla.subview](#api-tla-subview)，连续静态缓冲区的 reshape 使用 [tla.reshape](#api-tla-reshape)，显式分组改秩使用 [tla.collapse_shape](#api-tla-collapse-shape) / [tla.expand_shape](#api-tla-expand-shape)。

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
