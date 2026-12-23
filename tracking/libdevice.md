# Libdevice 评审核对

[返回接口目录](../README.md#libdevice-index) · [查看规格](../spec/libdevice.md)

<a name="libdevice-001"></a>

## LIBDEVICE-001 · 实现版本与验证范围

二维更新依据：Triton-Ascend [`5670eefeb`](https://github.com/plzttm/triton-ascend/commit/5670eefeb7cad2c379dec09037f6fb667b74fd68)。以下旧版本链接保留为一维接口的历史依据。首页状态仍为待转测，不代表已通过正式转测。

- [二维前端实现](https://github.com/plzttm/triton-ascend/blob/5670eefeb7cad2c379dec09037f6fb667b74fd68/third_party/ascend/language/tla/libdevice.py)：sin/cos/sincos 按数据 rank 选择 `_1d` 或 `_2d`，数据必须具有相同的正静态 shape、连续行主序和零 offset；表保持一维 `320xi32`。tanh/rint 不扩展 rank。
- [二维离线用例](https://github.com/plzttm/triton-ascend/blob/5670eefeb7cad2c379dec09037f6fb667b74fd68/third_party/ascend/unittest/tla_ut/test_libdevice_cos.py)：覆盖 `(64,)` 和 `(2,32)` 的三种调用、输出顺序和 MIX 元数据。使用该分支的 libdevice.py 与 compiler.py 配套检查，共 71 项 frontend 测试通过；NPUIR 导出测试 68 项通过。尚未验证二维调用的目标编译和真卡数值，不将模板支持的任意 strides 扩大为公开接口承诺。

- [前端实现](https://github.com/plzttm/triton-ascend/blob/d0054d9d344089dd0423d41bc47a516e5073a842/third_party/ascend/language/tla/libdevice.py#L27)：`sin`、`cos`、`sincos` 使用 SIMT custom；`tanh`、`rint` 使用 SIMD custom。全部在 Vector 核 VF 外调用，输出为 Buffer，无返回值。
- [执行模式推断](https://github.com/plzttm/triton-ascend/blob/d0054d9d344089dd0423d41bc47a516e5073a842/third_party/ascend/language/tla/compiler.py#L159)：SIMT custom 也触发 MIX 启动元数据，不必存在显式 SIMT scope。
- [三角函数离线用例](https://github.com/plzttm/triton-ascend/blob/d0054d9d344089dd0423d41bc47a516e5073a842/third_party/ascend/unittest/tla_ut/test_libdevice_cos.py#L55)：核对 custom 属性、输出顺序和无效参数，目标为 Ascend950。
- [tanh / rint 离线用例](https://github.com/plzttm/triton-ascend/blob/d0054d9d344089dd0423d41bc47a516e5073a842/third_party/ascend/unittest/tla_ut/test_libdevice_tanh.py#L53)：核对精度选择、原地绑定、类型、形状与执行域；rint 覆盖 2048 / 4096 / 8192 / 16384 元素。这些是 AST 到 ttadapter 的 IR 检查。
- AscendNPU-IR TLA 导出校验限制为静态、连续、零偏移 UB 分配或可识别的零偏移 reshape；三角函数数据支持一维和二维，表只支持一维，tanh/rint 数据仍只支持一维。不能将前端接受的任意 Buffer 等同于可导出的 Buffer。三角函数要求底层分配互不重叠；tanh/rint 允许相同输入输出 Buffer。tanh 另接受对应的 `inplace_outs=0` 元数据，rint 只接受空参数元数据；不支持外部 bitcode。
- 后端已有通用 CustomOp 到库函数调用的转换。本次前端提交没有新增数学函数实现；能生成并回读 custom，不等于目标库中符号及数值行为已经验证。

待决：核对配套目标库中各符号的可执行范围、三角函数查找表的标准构造方式，以及误差界、NaN/Inf、signed zero 等数值行为；特别是 `rint_fp32` 的后端符号解析与真卡舍入行为尚未确认。在补齐证据前，不将这些项标记为真卡正确性已验证。
