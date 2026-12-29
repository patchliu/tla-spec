# SIMT接口规格

[返回接口目录](../README.md)

本组接口面向 Ascend950 Vector 核上的 Tile 级 SIMT 向量函数（VF）。

<a name="api-tla-scope-simt"></a>

## tla.scope.simt

签名：`tla.scope.simt(*, num_warps=..., super_block_factor=1)`

返回：无独立返回值。通过 `with` 声明 SIMT VF。

每个 VF 可在 `tla.scope.vector()` 内与 SIMD VF 分开声明，且每个 VF 独立配置参数，参数仅按关键字传入。

VF 内采用 Tile 级编程模型：使用 Triton Tensor 运算，通过 `tl.load`、`tl.store` 直接访问 GM kernel 指针，或用 [tla.simt.to_ptr](#api-tla-simt-to-ptr) 访问 UB。Tensor 值应在同一 SIMT VF 内定义和使用；跨执行域通过 GM 或显式 UB 缓冲区传递数据。

UB 缓冲区必须由用户在 VF 外显式分配，编译器不进行隐式 UB 分配。SIMT 的 shared memory 实际占用 UB，因此目标编译阶段要求 `ttg.shared == 0`：若布局转换、跨 Warp 数据交换或归约等操作的 lowering 需要隐式 shared 临时空间，编译会被拒绝；增大显式 UB 预算不能绕过该检查。需要额外共享存储时，应使用用户显式分配的 UB 缓冲区，或通过 GM 传递数据。

| 参数名 | 参数含义 | 参数类型 | 合法参数范围 | 其他约束 | 默认值 |
| --- | --- | --- | --- | --- | --- |
| `num_warps` | 每个逻辑任务使用的 Warp 数 | 编译期 int | [1, 64] 内的 2 的幂 | `super_block_factor > 1` 时必须为 1。 | `super_block_factor` 为 1 时继承 kernel 的 `num_warps`（默认 32）；`super_block_factor > 1` 时为 1。 |
| `super_block_factor` | 一次 VF 调用并行执行的逻辑任务数 | 编译期 int | [1, 64] 内的 2 的幂 | 大于 1 时启用 Superblocking，每个物理 Warp 执行一个独立任务。 | 1 |

Superblocking 保持 kernel 的 launch grid 不变。同一次 VF 调用中的任务看到相同的 `tl.program_id` 和从 VF 外传入的参数；用 [tla.simt.task_id](#api-tla-simt-task-id) 分配各任务的数据范围，避免写入重叠，并对尾部越界元素使用 mask。

**调用示例**

普通 SIMT VF：每个程序实例用 4 个 Warp 处理一个 128 元素的 Tile。使用一维 grid，`x`、`y` 各有至少 `grid[0] * 128` 个元素。

```python
@tla.jit
def example(x, y):
    with tla.scope.simt(num_warps=4):
        i = tl.program_id(0) * 128 + tl.arange(0, 128)
        tl.store(y + i, tl.load(x + i))
```

仓库测试：[tla_ut/simt/frontend_contract.py](https://github.com/triton-lang/triton-ascend/blob/e0fbb0b1b28101cb1bd75377831196deb1c80152/third_party/ascend/unittest/tla_ut/simt/frontend_contract.py#L21)。

<a name="simt-superblocking-example"></a>

**Superblocking：`super_block_factor` 与 `tla.simt.task_id()`**

分组因子为 4，每次 VF 调用启动 4 个单 Warp 任务。使用一维 grid，每个任务处理一个 32 元素的 Tile，`n` 为有效元素数。

```python
@tla.jit
def example(x, y, n):
    FACTOR: tl.constexpr = 4
    with tla.scope.simt(num_warps=1, super_block_factor=FACTOR):
        task = tl.program_id(0) * FACTOR + tla.simt.task_id()
        i = task * 32 + tl.arange(0, 32)
        value = tl.load(x + i, mask=i < n, other=0)
        tl.store(y + i, value + 1, mask=i < n)
```

仓库测试：[tla_ut/simt/superblocking.py](https://github.com/lbqg1234/triton-ascend/blob/cb397655d652d97f35ab426e4ba3d7ef6083d4a8/third_party/ascend/unittest/tla_ut/simt/superblocking.py#L9)。

<a name="api-tla-simt-to-ptr"></a>

## tla.simt.to_ptr

签名：`tla.simt.to_ptr(src)`

返回：指向缓冲区首元素的标量 Triton 指针，保留 `src` 的元素类型，地址空间为 UB（6）。

仅在 SIMT VF 内调用。指针不携带形状或步长；调用方按元素计算偏移并保证访存范围。本接口不分配、搬运或同步数据。访问 GM 时直接使用 kernel 指针。

| 参数名 | 参数含义 | 参数类型 | 合法参数范围 | 其他约束 | 默认值 |
| --- | --- | --- | --- | --- | --- |
| `src` | 源缓冲区 | tla.buffer | 地址空间为 UB，逻辑偏移已知为 0，连续行主序 | 在 VF 外定义。元素类型须满足所用 `tl.load`、`tl.store` 的目标约束。 | 必填 |

**调用示例**

`x`、`y` 分别指向 256 个 `float32` 元素，满足 GM↔UB DMA 约束。

```python
@tla.jit
def example(x, y):
    with tla.scope.vector():
        ub = tla.alloc((256,), tl.float32)
        tla.load_gm_to_ub(tla.view(x, (256,)), ub)
        with tla.scope.simt():
            p = tla.simt.to_ptr(ub) + tl.arange(0, 256)
            tl.store(p, tl.load(p) + 1.0)
        tla.store_ub_to_gm(ub, tla.view(y, (256,)))
```

仓库测试：[tla_ut/simt/to_ptr.py](https://github.com/triton-lang/triton-ascend/blob/e0fbb0b1b28101cb1bd75377831196deb1c80152/third_party/ascend/unittest/tla_ut/simt/to_ptr.py#L18)。

<a name="api-tla-simt-task-id"></a>

## tla.simt.task_id

签名：`tla.simt.task_id()`

返回：当前 SIMT VF 调用中的逻辑任务编号，为 `int32` 标量，范围为 `[0, super_block_factor)`。因子为 1 时返回 0。

**调用示例**

与 `super_block_factor` 共用 [Superblocking 示例](#simt-superblocking-example)。
