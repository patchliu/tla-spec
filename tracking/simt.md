# SIMT评审跟踪

[返回接口目录](../README.md)

核对范围：Docker 中 triton-ascend `blockify`（`cb397655d`）的前端、适配层和用例，以及 AscendNPU-IR `tla-simt`（`72c808148`）的 SIMT VF 拆分与 A5 lowering。

<a name="simt-001"></a>

## SIMT-001 · tla.scope.simt

[查看规格](../spec/simt.md#api-tla-scope-simt)

结论：已纳入 Tile 级 SIMT VF。前端校验每个 VF 的参数，后端拆分后独立应用配置。Superblocking 只支持单 Warp 任务，任务编号通过 [tla.simt.task_id](../spec/simt.md#api-tla-simt-task-id) 获取。TLA 的 UB 由用户显式分配，Tile 级 VF 在目标编译阶段要求 `ttg.shared == 0`，会拒绝触发隐式 shared 分配的操作。

<a name="simt-007"></a>

## SIMT-007 · tla.simt.to_ptr

[查看规格](../spec/simt.md#api-tla-simt-to-ptr)

结论：已纳入。将 VF 外定义的零偏移、连续行主序 UB 缓冲区转换为保留元素类型的标量指针。仓库用例覆盖 `float32` UB 读写；`int8`、`bfloat16`、`float32` 另有前端到适配层 IR 的类型保留检查，不据此扩展目标访存类型范围。
