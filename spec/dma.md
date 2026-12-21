# DMA接口规格

[返回接口目录](../README.md)

以下 DMA、L0 搬运和填充约束面向 Ascend950（RegBase）。

<a name="api-tla-load-gm-to-l1"></a>

## tla.load_gm_to_l1

签名：`tla.load_gm_to_l1(src, dst, params=None)`

返回：None。将 GM 中的矩阵装载到 L1，供后续矩阵运算使用。

| 参数名 | 参数含义 | 参数类型 | 合法参数范围 | 其他约束 | 默认值 |
| --- | --- | --- | --- | --- | --- |
| `src` | 源矩阵 | tla.buffer | GM；float16 / bfloat16 / float32 | 二维矩阵，末维连续；行间距不小于列数，访问范围不得越界。float32 的有效起始地址（含视图偏移）、行间距及每行搬运宽度均须按 32B 对齐，即行间距和每行元素数为 8 的整数倍。 | 必填 |
| `dst` | 目标矩阵 | tla.buffer | L1；与 src 类型相同 | 连续分块存放；以 `C = 32 / sizeof(dtype)` 计，逻辑 `(M,N)` 对应形状 `(N/C,M/16,16,C)`；float32 的有效起始地址（含视图偏移）须按 32B 对齐。 | 必填 |
| `params` | 搬运配置 | tla.LoadGM2L1Params / None | 下列字段 | None 使用默认配置。 | None |
| `params.l2_cache_ctrl` | MTE2 缓存模式 | 编译期 int 或 None | 目标支持的原生模式，包括 `0` 至 `4` | `None` 省略属性，后端使用 mode `0`；显式模式原样传递。 | None |
| `params.mode` | 搬运模式 | tla.LoadGM2L1Mode | `ENABLE_ND2NZ` | 当前仅支持 ND→NZ。 | `ENABLE_ND2NZ` |

**约束**

- 长度：M 为 16 的正整数倍，N 为 C 的正整数倍；M、N 均不超过 65535 个元素。因此 M 最大为 65520；N 最大为 `floor(65535/C) × C`。
- 分块：基本块为 `(16,C)`；例如 float16 的 C=16，float32 的 C=8。类型不同时不能直接沿用相同的分块形状。
- 容量：目标总字节数 `M × N × sizeof(dtype)` 不得超过实际分配及可用 L1 空间；维度上限不代表最大矩阵可整体放入 L1。
- 地址：源偏移、行间距与目标分块须描述同一逻辑矩阵，访问不得越界。
- 转换：当前唯一支持的搬运模式为 ND→NZ。不改变元素类型，不提供反向转换、其他重排格式或非对齐尾块填充。
- 同步：装载完成后才能由矩阵运算读取；复用 L1 缓冲区前须保证先前消费者完成。

![GM 中逐行存放的 ND 矩阵搬入 L1 后转为 NZ](images/dma/load_gm_to_l1.svg)

将 GM 中的矩阵搬到 L1，由逐行存放的 ND 布局转换为块间按列排列、块内按行存放的 NZ 布局。 [Ascend C 算子开发指南 · 数据格式](https://www.hiascend.com/doc_center/source/zh/canncommercial/900/programug/Ascendcopdevg/atlas_ascendc_10_0037.html)

**调用伪代码**

```python
@tla.jit
def example(src, dst):
    # src 为 GM 中的 float16 (32, 32) ND 矩阵
    # dst 为 L1 中的 float16 (2, 2, 16, 16) NZ 视图
    with tla.scope.cube():
        tla.load_gm_to_l1(src, dst)
```

仓库测试：[tla_ut/dma/nd2nz.py](https://github.com/triton-lang/triton-ascend/blob/main/third_party/ascend/unittest/tla_ut/dma/nd2nz.py#L22)。

<a name="api-tla-load-gm-to-ub"></a>

## tla.load_gm_to_ub

签名：`tla.load_gm_to_ub(src, dst, params=None)`

返回：None。

编译表示：hivm.hir.load。

| 参数名 | 参数含义 | 参数类型 | 合法参数范围 | 其他约束 | 默认值 |
| --- | --- | --- | --- | --- | --- |
| `src` | 待搬运的源缓冲区 | tla.buffer | 地址空间：GM<br>数据类型：与 dst 相同（不含 `float64`） | 源地址需要按照对应数据类型所占字节数对齐，与 dst 的 rank、逻辑 shape 相同。 | 必填 |
| `dst` | 接收数据的目标缓冲区 | tla.buffer | 地址空间：UB<br>数据类型：与 src 相同 | 目的地址需要32字节对齐。 | 必填 |
| `params` | L2 缓存配置 | tla.LoadGM2UBParams 或 None | None / tla.LoadGM2UBParams 实例 | None 等价于默认配置。 | None |
| `params.l2_cache_ctrl` | GM→UB 的 L2 缓存策略 | tla.L2CachePolicy | `NORMAL_FV` 表示普通模式优先淘汰<br>`NORMAL_LV` 表示普通模式、优先保留 | 无 | `None`（使用 `NORMAL_FV`） |

本接口在`tla.scope.vector()`内、SIMD/SIMT VF 外区域调用。

硬件可能在 UB 中写入补齐字节。

<a name="gm-ub-capacity"></a>

GM↔UB 搬运须按 UB 端视图的布局预留空间。

- 一维数据连续或二维各行紧密相接时，从 UB 视图起始地址算起，可用空间至少为有效数据总字节数按 32 字节向上对齐后的大小。补齐空间位于整块末尾。
- 二维每行连续且行间留有空隙时，补齐空间位于各行末尾。UB 行距须为 32 字节的整数倍，且能容纳一行有效数据。每行均按该行距分配空间，包括最后一行。

将仅覆盖有效数据的视图作为 `dst`。逐行预留时，用 `tla.subview` 取各行的有效区域。

**调用示例**

前提：`x` 指向连续的 60 个 float32 元素。UB 每行分配 32 个元素，前 30 个为有效数据，末尾 8 字节留给补齐。

```python
@tla.jit
def example(x):
    with tla.scope.vector():
        tile = tla.alloc((2, 32), tl.float32)
        dst = tla.subview(tile, offsets=(0, 0), sizes=(2, 30))
        p: tl.constexpr = tla.LoadGM2UBParams(l2_cache_ctrl=tla.L2CachePolicy.NORMAL_LV)
        tla.load_gm_to_ub(tla.view(x, (2, 30)), dst, p)
```

仓库测试：[tla_ut/dma/load_store.py](https://github.com/triton-lang/triton-ascend/blob/main/third_party/ascend/unittest/tla_ut/dma/load_store.py#L30)。

<a name="api-tla-store-ub-to-gm"></a>

## tla.store_ub_to_gm

签名：`tla.store_ub_to_gm(src, dst)`

返回：None。

编译表示：hivm.hir.store。

| 参数名 | 参数含义 | 参数类型 | 合法参数范围 | 其他约束 | 默认值 |
| --- | --- | --- | --- | --- | --- |
| `src` | 待搬运的源缓冲区 | tla.buffer | 地址空间：UB<br>数据类型：与 dst 相同（不含 `float64`） | 源地址需要32字节对齐。 | 必填 |
| `dst` | 接收数据的目的缓冲区 | tla.buffer | 地址空间：GM<br>数据类型：与 src 相同 | 目的地址需要按照对应数据类型所占字节数对齐, 与 src 的 rank、逻辑 shape 相同。 | 必填 |

原子写回使用独立的 [tla.set_atomic](scalar.md#api-tla-set-atomic)，受控写回完成后用 NONE 显式复位。
本接口在`tla.scope.vector()`内、SIMD/SIMT VF 外区域调用。

以 `src` 的起始地址和布局为准，按 [UB 容量和行距规则](#gm-ub-capacity) 预留空间。

**调用示例**

前提：`x`、`y` 均指向连续的 64 个 float32 元素，使用 `(2, 32)` 布局。

```python
@tla.jit
def example(x, y):
    with tla.scope.vector():
        tile = tla.alloc((2, 32), tl.float32)
        tla.load_gm_to_ub(tla.view(x, (2, 32)), tile)
        tla.store_ub_to_gm(tile, tla.view(y, (2, 32)))
```

仓库测试：[tla_ut/dma/load_store.py](https://github.com/triton-lang/triton-ascend/blob/main/third_party/ascend/unittest/tla_ut/dma/load_store.py#L31)。

<a name="api-tla-copy-l1-to-l0"></a>

## tla.copy_l1_to_l0

签名：`tla.copy_l1_to_l0(src, dst, params=None)`

返回：None。将 L1 中的矩阵分块复制到矩阵乘法输入缓冲区。

| 参数名 | 参数含义 | 参数类型 | 合法参数范围 | 其他约束 | 默认值 |
| --- | --- | --- | --- | --- | --- |
| `src` | 源缓冲区 | tla.buffer | L1；float16 / bfloat16 | 有效地址及 offset 按 512B 对齐；完整连续分块，见下方通用约束。 | 必填 |
| `dst` | 目标缓冲区 | tla.buffer | L0A / L0B；与 src 类型相同 | 有效地址及 offset 按 512B 对齐；单次写入及访问跨度不得超过目标实际分配，L0A、L0B 各 64KiB。 | 必填 |
| `params` | 搬运配置 | tla.CopyL1ToL0Params / None | 下列字段 | None 使用默认配置。 | None |
| `params.is_transpose` | 是否按转置视图读取源矩阵 | 编译期 bool | False / True | True 时交换源矩阵的逻辑行列轴；源视图须匹配选定模式，读取范围须与目的相容。 | False |

**约束**

- 分块：令 `C = 32 / sizeof(dtype)`，基本块为 `(16,C)`，每块 512B；对当前 float16/bfloat16，C=16。
- 步长：四维分块视图的 `strides[1:] = (16*C,C,1)`；`stride[0]` 为 `16*C` 的倍数且不小于 `shape[1]*16*C`。仅最外层允许额外间距。
- 长度：单次有效数据不超过 64KiB，即当前两种类型最多 32768 个元素；存在偏移、行间距或共享分配时，可用长度相应减小。
- 地址：源、目的完整访问跨度均不得越界，不提供非完整分块的自动填充。
- 同步：调用方须保证装载、搬运、矩阵运算以及缓冲区复用之间的依赖。

![L1 经 NZ 布局的 L0A 和 ZN 布局的 L0B 向 Ascend950 Cube 提供左、右矩阵](images/dma/copy_l1_to_l0.svg)

在 Ascend950 上，L0A 按 NZ 存放左矩阵 A，块间按列排列（N），块内按行存放（Z）。L0B 按 ZN 存放右矩阵 B，块间按行排列（Z），块内按列存放（N）。L1 中按 NZ 存放的 B 搬入 L0B 时按 ZN 重排，使 B 同一列的 K 向元素在块内连续，供 Cube 与 A 同一行的 K 向元素做乘加。 [Ascend C API · NZ 与 ZN 布局](https://asc.gitcode.com/api/SIMD-API/c_api/cube_compute/cube_compute_fractal_intro/key_fractal_format_details.html)

**调用伪代码**

示例的两个 L1 源视图都按原矩阵的行列轴描述，因此使用 `is_transpose=False`。目的缓冲区分别采用 NZ 和 ZN 布局。

```python
@tla.jit
def example(src_a, dst_a, src_b, dst_b):
    # src_a、src_b 为 L1 中按 NZ 存放的 float16 32 × 32 矩阵 A、B
    # dst_a 为 L0A 的 NZ 视图，dst_b 为 L0B 的 ZN 视图
    with tla.scope.cube():
        params = tla.CopyL1ToL0Params(is_transpose=False)
        tla.copy_l1_to_l0(src_a, dst_a, params)
        tla.copy_l1_to_l0(src_b, dst_b, params)
```

仓库测试：[tla_ut/dma/copy.py](https://github.com/triton-lang/triton-ascend/blob/main/third_party/ascend/unittest/tla_ut/dma/copy.py#L63)。用例分别以 L0A 和 L0B 为目标，覆盖 `is_transpose` 的两种取值，并检查 `hivm.hir.l12l0` 中的 `k_part_*` 和 `m` 等字段。

<a name="api-tla-make-partition-view"></a>

## tla.make_partition_view

**暂不开放。** 以下为原始提案，不作为可调用接口。

**提案。** 当前源码未找到对应入口；签名和目标约束待评审。

原始提案：`make_partition_view( base: tla.buffer (ptr), shape: list[int], strides: list[int], tile_shape: list[int], dim_map: list[int], padding_value: enum<zero,nan,inf,-inf> )-> tla.tensor_view`

<a name="api-tla-make-strided-view"></a>

## tla.make_strided_view

**暂不开放。** 以下为原始提案，不作为可调用接口。

**提案。** 当前源码未找到对应入口；签名和目标约束待评审。

原始提案：`make_strided_view( base: tla.buffer (ptr), shape: list[int], strides: list[int], tile_shape: list[int], dim_map: list[int], padding_value: enum<zero,nan,inf,-inf>, traversal_strides: list[int] )-> tla.tensor_view`

<a name="api-tla-make-gather-scatter-view"></a>

## tla.make_gather_scatter_view

**暂不开放。** 以下为原始提案，不作为可调用接口。

**提案。** 当前源码未找到对应入口；签名和目标约束待评审。

原始提案：`make_gather_scatter_view( base: tla.buffer (ptr), shape: list[int], strides: list[int], tile_shape: list[int], sparse_dim: list[int], padding_value: enum<zero,nan,inf,-inf> )-> tla.tensor_view`

<a name="api-tla-load-view"></a>

## tla.load_view

**暂不开放。** 以下为原始提案，不作为可调用接口。

**提案。** 当前源码未找到对应入口；签名和目标约束待评审。

原始提案：`load_view( src: tla.tensor_view, dst: tla.buffer, tile: list[list[int]] ) 只用于vector kernel`

<a name="api-tla-store-view"></a>

## tla.store_view

**暂不开放。** 以下为原始提案，不作为可调用接口。

**提案。** 当前源码未找到对应入口；签名和目标约束待评审。

原始提案：`store_view( src: tla.buffer, dst: tla.tensor_view, tile: list[list[int]] ) 只用于vector kernel`

<a name="api-tla-set-pad-value"></a>

## tla.set_pad_value

**暂不开放。** 以下为原始提案，不作为可调用接口。

**提案。** 当前源码未找到对应入口；签名和目标约束待评审。

原始提案：`set_pad_value()`

<a name="api-tla-set-post-copy"></a>

## tla.set_post_copy

**暂不开放。** 以下为原始提案，不作为可调用接口。

**提案。** 当前源码未找到对应入口；签名和目标约束待评审。

原始提案：`set_post_copy()`

<a name="stride-access"></a>

## 带步长读写的共同规则

在 Ascend950 的 `tla.scope.vector()` 中、SIMD 和 SIMT VF 外调用 [stride_load](#api-tla-stride-load) 或 [stride_store](#api-tla-stride-store)。GM 端使用一维、步长为 1 的视图。UB 端使用一至三维、形状静态、偏移为 0 的行主序连续缓冲区。两端元素类型相同，可选 `float16`、`bfloat16`、`float32` 或 `int32`。

对 UB 坐标 `i`，每一维都满足 `i[d] < numels[d]` 时，该位置有效。对应的 GM 下标从视图起点算起，偏移和步长均以元素计。

```text
count[d] = min(numels[d], UB.shape[d])
k = offset + sum(i[d] * strides[d])
```

- `offset` 和 `numels` 中的值非负，`strides` 中的值为正。每个值可用整数常量或运行时 `int32`、`int64` 标量，均须能用有符号 32 位整数表示。
- `strides` 和 `numels` 为编译期长度已知的元组或列表，按 UB 轴顺序每维各一项。任一维有效数为 0 时不访问 GM。
- 有效的 `k` 必须落在 GM 视图及实际分配范围内，且 `offset + sum(count[d] * strides[d]) <= 2147483647`。传入运行时参数时由调用方保证这些条件。

<a name="api-tla-stride-store"></a>

## tla.stride_store

`tla.stride_store(src, dst, offset, strides, numels) -> None`

将每个有效位置的 `src[i]` 写入 `dst[k]`，其余 GM 元素保持原值。编译为 `hivm.hir.stride_store`。坐标及范围见[带步长读写的共同规则](#stride-access)。

| 参数名 | 参数含义 | 参数类型 | 合法参数范围 | 其他约束 | 默认值 |
| --- | --- | --- | --- | --- | --- |
| `src` | 源缓冲区 | tla.buffer | UB，float16 / bfloat16 / float32 / int32 | 一至三维，静态连续，偏移为 0 | 必填 |
| `dst` | 目标视图 | tla.buffer | GM，类型与 src 相同 | 一维，步长为 1 | 必填 |
| `offset` | 相对 dst 起点的偏移 | 整数标量 | 0 至 2147483647 | 单位为元素 | 必填 |
| `strides` | 沿各轴前进一步时的 GM 下标增量 | 整数标量元组或列表 | 各项为 1 至 2147483647 | 长度等于 src 的维数，写入范围互不重叠 | 必填 |
| `numels` | 各轴有效元素数 | 整数标量元组或列表 | 各项为 0 至 2147483647 | 长度等于 src 的维数，超出部分按 src 的形状截取 | 必填 |

当各轴有效数均大于 0 时，按步长从小到大排列各轴。每个 `count[d] > 1` 的轴，其步长必须大于前面各轴的跨度之和 `sum((count[j] - 1) * strides[j])`。使用运行时步长或有效数时由调用方保证。

**调用示例**

`x` 和 `y` 分别指向 8 个和 16 个 float32 元素。只把 `x` 的前 3 个元素写入 `y[1]`、`y[3]` 和 `y[5]`。

```python
@tla.jit
def stride_write(x, y):
    with tla.scope.vector():
        tile = tla.alloc((8,), tl.float32)
        tla.load_gm_to_ub(tla.view(x, (8,)), tile)
        tla.stride_store(tile, tla.view(y, (16,)), 1, (2,), (3,))
```

![UB 的前三个元素写入 GM 下标 1、3、5，其余位置保留原值](images/dma/stride_store.svg)

配套测试覆盖[有效范围与尾部处理](https://github.com/wzy1214/triton-ascend/blob/13d506f35a598b5522a1b9c71ca0f07b28e53db9/third_party/ascend/unittest/tla_ut/dma/stride.py#L71)。

<a name="api-tla-stride-load"></a>

## tla.stride_load

`tla.stride_load(src, dst, offset, other, strides, numels) -> None`

对每个有效位置，将 `src[k]` 读入 `dst[i]`。其余 UB 位置全部写入 `other`。编译为 `hivm.hir.stride_load`。坐标及范围见[带步长读写的共同规则](#stride-access)。

| 参数名 | 参数含义 | 参数类型 | 合法参数范围 | 其他约束 | 默认值 |
| --- | --- | --- | --- | --- | --- |
| `src` | 源视图 | tla.buffer | GM，float16 / bfloat16 / float32 / int32 | 一维，步长为 1 | 必填 |
| `dst` | 目标缓冲区 | tla.buffer | UB，类型与 src 相同 | 一至三维，静态连续，偏移为 0 | 必填 |
| `offset` | 相对 src 起点的偏移 | 整数标量 | 0 至 2147483647 | 单位为元素 | 必填 |
| `other` | 无效位置的填充值 | 数值常量或运行时标量 | 常量按元素类型转换，int32 仅接受范围内的整数 | 运行时标量类型须与 src 元素一致 | 必填 |
| `strides` | 沿各轴前进一步时的 GM 下标增量 | 整数标量元组或列表 | 各项为 1 至 2147483647 | 长度等于 dst 的维数 | 必填 |
| `numels` | 各轴有效元素数 | 整数标量元组或列表 | 各项为 0 至 2147483647 | 长度等于 dst 的维数，超出部分按 dst 的形状截取 | 必填 |

**调用示例**

`x` 和 `y` 分别指向 16 个和 8 个 float32 元素。结果为 `[x[1], x[3], x[5], -7, -7, -7, -7, -7]`。

```python
@tla.jit
def stride_read(x, y):
    with tla.scope.vector():
        tile = tla.alloc((8,), tl.float32)
        tla.stride_load(tla.view(x, (16,)), tile, 1, -7, (2,), (3,))
        tla.store_ub_to_gm(tile, tla.view(y, (8,)))
```

![从 GM 下标 1、3、5 读取三个元素，UB 其余五个位置填入 -7](images/dma/stride_load.svg)

配套测试覆盖[有效范围与尾部处理](https://github.com/wzy1214/triton-ascend/blob/13d506f35a598b5522a1b9c71ca0f07b28e53db9/third_party/ascend/unittest/tla_ut/dma/stride.py#L71)。
