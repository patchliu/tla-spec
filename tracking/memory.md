# 内存评审跟踪

[返回接口目录](../README.md)

<a name="memory-001"></a>

## MEMORY-001 · tla.alloc

[查看规格](../spec/memory.md#api-tla-alloc)

- 原表序号 2 要求分配独占并禁止 planmem retry 复用。当前物理内存是否复用由内存规划决定，需确认该场景的要求。

结论：待决。移除分配参数和物理内存能否复用是两个问题。现有实现仍由后端内存规划决定复用，已确认的签名变更记录在 [MEMORY-002](#memory-002)。

<a name="memory-002"></a>

## MEMORY-002 · tla.alloc 签名调整

[查看规格](../spec/memory.md#api-tla-alloc)

- 目标签名为 `tla.alloc(shape, dtype, space=None)`。删除 `scope` 关键字，调用方用 `space` 指定地址空间。
- 移除 `versions`。需要多缓冲时改用 [tla.annotate_multi_buffer](../spec/schedule.md#api-tla-annotate-multi-buffer)。

结论：设计已确认，待实现。当前签名仍接收这两个参数。实现更新后核对旧调用的迁移、新签名和默认 UB 行为。

<a name="memory-003"></a>

## MEMORY-003 · tla.view 的空间范围

[查看规格](../spec/memory.md#api-tla-view)

- `tla.view` 曾通过 `space` 参数选择地址空间，并支持从片上指针构造视图，与 `tla.subview` 的职责重叠。

结论：已确认。`tla.view` 固定为 GM，只接受 GM kernel 指针，不再提供 `space` 参数；已有缓冲区的切片统一由 [tla.subview](../spec/memory.md#api-tla-subview) 承担，空间继承源缓冲区。

实现待对齐：当前 `view.py` 仍保留 `space` 参数和片上指针的地址绑定路径，PR #3224 合入后更新签名与源码链接。

<a name="memory-004"></a>

## MEMORY-004 · tla.view / tla.subview 的 sizes 与 strides

[查看规格](../spec/memory.md#api-tla-view) · [tla.subview](../spec/memory.md#api-tla-subview)

- PR #3224 允许 `sizes` 和 `strides` 为运行时整数标量 tensor，任一维度动态时整视图的边界检查推迟到运行时；当前规格只允许编译期正整数。

结论：待决。需确认本轮规格保留静态限制，还是与实现一致地允许运行时 sizes/strides。空间范围见 [MEMORY-003](#memory-003)。

<a name="memory-005"></a>

## MEMORY-005 · tla.fill 输入与视图范围

[查看规格](../spec/memory.md#api-tla-fill)

结论：本轮接口范围已确定，按规格进入待转测。目的为直接分配或等价 reshape 的连续零偏移 UB；Python 整数限 int32 范围，Python float 仅用于 FP32 目的；按上游已确认的接口范围，不接受 tensor（含标量 tl.tensor）。以下事项属于规格外行为或实现检查缺口，不表示本轮接口设计仍待决策。

- BF16 Python float 和运行时标量 tensor 不在当前范围内。此前类型转换链路曾出现缺少 `vcast_*_1d_with_mode` 符号的问题，后续扩展须重新核对转换及目标链接能力。
- 目的 subview 不在当前范围内。`subview` 的公开 buffer offset 仍可能为未知值；用于 DMA 诊断的静态 offset metadata 不代表 fill 已支持这些视图。
- Python bool 已被拒绝；tensor 输入及部分常量范围的前端检查仍需按 spec 补齐。规格中的禁止条件不等同于当前前端已统一拒绝全部非法调用。
- 浮点常量按数值语义填充，不承诺负零符号或 NaN 载荷的位级保持；这些边界已写入规格。

依据：TA main `f1997518` 合入 PR #3267（`c8a02948`）与 PR #2982（`99373b0d`），实际使用 AscendNPU-IR `c521aba2`。检查覆盖 FP32/BF16/int32、常量、连续分配与 reshape、尾部和数值边界；本次相关正例通过。此前同 dtype 运行时标量的检查仅作为实现证据，上游已将 tensor 输入排除在本轮规格外，不计入当前待转测范围。该范围进入待转测，不代表任意输入已经穷举。

<a name="memory-006"></a>

## MEMORY-006 · tla.vgather 的索引与越界行为

[查看规格](../spec/memory.md#api-tla-vgather)

待评审。建议对 UB 收集保留逐元素索引、负索引加一次源轴长度以及越界跳过写入的语义。需要确定的越界值时，调用方先初始化目标。二维输入中的每个索引只选择对应列的源行。

Triton-Ascend `4899dbef3a` 生成带 SIMT 标记的 `hivm.hir.vgather`。对照 AscendNPU-IR `5f9b00653` 的 `HIVMVectorOps.td` 和 `SIMTGatherUBToUB.cpp`，当前接口仅开放第 0 维收集和 int32 索引。运行时需按混合 SIMD/SIMT 模式启动，为 SIMT 模板提供动态共享内存。

<a name="memory-007"></a>

## MEMORY-007 · UB 累积运算的方向与补偿求和

[tla.vcumsum](../spec/memory.md#api-tla-vcumsum) · [tla.vcumprod](../spec/memory.md#api-tla-vcumprod)

待评审。建议两个接口都包含当前位置，`reverse=True` 从末项向首项累积。补偿求和单独由 `needs_compensation` 控制，传入不支持的形状时直接拒绝，避免静默改成普通求和。

Triton-Ascend `cea3e6fd59` 分别生成 `hivm.hir.vcumsum` 和 `hivm.hir.vcumprod`。对照 AscendNPU-IR `5f9b00653` 的 `HIVMVectorOps.cpp`、`LibraryFunctionOpInterfaceImpl.cpp`、`Cumsum.cpp`、`CumsumSimtSklansky.cpp` 和 `Cumprod.cpp`。二维和三维模板将末维字节数向上取整到 32 的倍数，故连续 float32 缓冲区的末维长度须为 8 的倍数。第 0 维补偿求和通过 `needs_compensation` 属性选择二维或三维 TwoSum 模板。

一维前缀和每 1024 个元素分一段。复用输出区暂存各组的和会覆盖先前的结果。[Triton-Ascend 的实现](https://github.com/wzy1214/triton-ascend/blob/d7fbc63c0dfd0446d437f39a4ed6765b070aeab5/third_party/ascend/language/tla/cpp/tla_builder.cc#L1713)按 [AscendNPU-IR 的分配规则](https://gitcode.com/Ascend/AscendNPU-IR/blob/4dae2d0b0a45fad8206dd27b35a6a1c62b27a9b5/bishengir/lib/Dialect/HIVM/IR/ExtraBufferOpInterface/ExtraBufferAllocations.cpp#L643)提供独立的 UB 临时区。[正反向回归](https://github.com/wzy1214/triton-ascend/blob/d7fbc63c0dfd0446d437f39a4ed6765b070aeab5/third_party/ascend/unittest/tla_ut/vector/buffer_ops.py#L19)覆盖长度 1025。在 Ascend950PR 上搭配 AscendNPU-IR `2492ceb4` 和 `504ba9d2f` 验证了 1024、1025、1026、1056、2048、2049 六种长度，正反向结果均正确。

**两项评审的验证范围**

开发测试包含一维 int32 和二维 float32 收集，检查负索引、越界及目标原值保留。float32 累积运算覆盖一至三维，含反向累乘，以及带浮点消减的二维反向和三维正向补偿求和。具体用例见各接口规格的仓库测试，转测状态见[接口目录](../README.md#memory-index)。
