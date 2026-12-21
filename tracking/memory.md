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

## MEMORY-006 · 显式 collapse/expand 与 reshape 的关系

[tla.collapse_shape](../spec/memory.md#api-tla-collapse-shape) · [tla.expand_shape](../spec/memory.md#api-tla-expand-shape) · [tla.reshape](../spec/memory.md#api-tla-reshape)

结论：按已合入的 [PR #3777](https://github.com/triton-lang/triton-ascend/pull/3777) 补充两个公开接口。`collapse_shape(src, reassociation)` 与 `expand_shape(src, shape, reassociation)` 各生成一次原生 memref 改秩操作，显式轴组必须按序覆盖高秩侧的全部轴；保留存储、dtype、空间和 offset。支持组内连续的 strided 布局和动态尺寸；静态矛盾拒绝，动态组的连续性、尺寸乘积及正值条件由调用者保证，无运行时检查。这些行为已写回规格。

`reshape(src, shape)` 的实现与静态连续限制保持不变。新接口不提供物化转置，不以隐式复制补救不合法布局，也不支持等秩变换或零秩结果。原首页 reshape 条目误链到 view/subview 的动态尺寸问题，现改为本记录。

动态源缓冲区在新接口中的表示与约束已有实现证据；这不关闭 [MEMORY-004](#memory-004) 关于本轮是否扩展 `view/subview` 动态 sizes/strides 的独立评审。

依据与验证范围：

- 前端：Triton-Ascend [`b7eb678233e3cd2c5a1748dae47ca9b4df6b93be`](https://github.com/triton-lang/triton-ascend/commit/b7eb678233e3cd2c5a1748dae47ca9b4df6b93be) 的 [shape.py](https://github.com/triton-lang/triton-ascend/blob/b7eb678233e3cd2c5a1748dae47ca9b4df6b93be/third_party/ascend/language/tla/shape.py#L36) 及 [native builder](https://github.com/triton-lang/triton-ascend/blob/b7eb678233e3cd2c5a1748dae47ca9b4df6b93be/third_party/ascend/language/tla/cpp/tla_builder.cc#L1717)。
- IR 校验：核对该 TA 提交固定的 AscendNPU-IR `4dae2d0b0a45fad8206dd27b35a6a1c62b27a9b5` 及其 LLVM `89964933a2bf8bdb93831de22cbf5b6fc99c54f7`，`mlir/lib/Dialect/MemRef/IR/MemRefOps.cpp` 的 `CollapseShapeOp::verify`、`ExpandShapeOp::verify`、组乘积/动态属性校验与 strided layout 推导。这里只构造别名，目标访存能力仍由后续消费者限定。
- 仓库 [shape.py 测试](https://github.com/triton-lang/triton-ascend/blob/b7eb678233e3cd2c5a1748dae47ca9b4df6b93be/third_party/ascend/unittest/tla_ut/vector/shape.py#L14) 覆盖静态 GM FP32、UB FP16、组间间距、非单位内层 stride、长度为 1 的轴、非零 offset、动态尺寸与非法输入；仅运行到前端 IR 验证和 TA lowering 边界。本次文档更新为静态源码核对，未重新构建、运行上述测试或新增设备验证，不据此更改首页转测状态。
