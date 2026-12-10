# CUDA 矩阵指令与访存语义

按当前 CUDA AST 的声明绑定、模板参数和当前依赖头文件确认所用指令。将 warp 级寄存器分布、异步拷贝、共享读写和算术作为独立语义建模。指定宽度、参与 lane、合法访问和同步假设均需由编译器证明。

源文件内的 `GCCAsmStmt.source_text` 保留确切的 C++ asm 语句，包括模板、约束、限定符和 clobber 的字面拼写。使用同一节点的 `inner` 绑定实际操作数。按指令签名和约束证明语义，遇到无源码、未解析的宏或不支持的约束仍报告能力缺失。例如 `mov.u32` 读取 PTX `%laneid` 时表示 warp 内 lane 编号，不能以辅助函数名字推定。

## Warp 矩阵指令

- `ldmatrix` / `stmatrix` 的 `.m8n8.b16` 每个矩阵使用一个 32 位寄存器承载每 lane 的两个 16 位元素。矩阵 `m` 的第 `r` 行地址由 lane `8*m+r` 提供。无 `.trans` 时，lane `l` 的两个元素按 `(row, col) = (l//4, 2*(l%4)+i)` 分布，其中 `i=0,1` 按低位、高位排列。`.trans` 交换行列在共享内存地址中的角色。使用实际的逐行指针，不假设行地址之间的步长或连续性。每条指令按文档核对参与 lane 与行地址对齐。
- 对 `.m16n8k16.row.col` 且 A、B 为 `.f16` 或 `.bf16` 的 `mma`，记 `g=l//4, t=l%4`。A 的半字元素 `a_i` 位于 `(g+8*((i//2)%2), 2*t+i%2+8*(i//4))`，`i=0..7`。B 的半字元素 `b_i` 位于 `(2*t+i%2+8*(i//2), g)`，`i=0..3`。32 位 C/D 元素 `c_i/d_i` 位于 `(g+8*(i//2), 2*t+i%2)`，`i=0..3`。先按真实指令格式重建矩阵元素，再绑定输入累加器并写回对应输出 fragment。对其他形状或布局单独核对规则。
- PTX 对这类浮点 MMA 的部分累加顺序、舍入及次正规数行为未指定。保留指令规定的操作数和累加精度、寄存器依赖以及显式转换。等价标量化须由操作语义和编译范围支持，并由固定合同验证。遇到 `__pack_half2` 或 BF16 打包，核对实际重载的元素类型与高低 16 位顺序，将打包与改变精度的转换分别建模。

## 异步拷贝和跨块状态

- `cp.async.commit_group` 将当前线程尚未提交的操作加入一个有序组。`cp.async.wait_group N` 保证旧组完成，至多留下最近 `N` 组待完成。`wait_group 0` 等待所有先前提交组。拷贝完成对执行线程可见，跨线程消费还需要核对相应同步及地址。提交组、完成组、按条件零填充和字节写入所有权都应保留。
- 跨块扫描等模式可由编译器从真实控制流与原子协议证明单调分区、唯一写入者、已发布状态和无调度依赖的输出值。只有证明前缀顺序及所有可观测状态后，才能以有序计算表达等价结果。ABI 中的 InOut 状态、计数器、打包位和尾部分区与数据输出都要验证。扫描算法形态、用例名称和测试数据无法替代证明。
- 对 decoupled look-back，分别分析分区分配、块内前缀、状态发布、向前查找和最终写回。若原子分配在合法输入前态下给每个分区唯一编号，发布协议只允许读取已准备的本地和或已完成的全局前缀，那么从任一完整前缀加上其后的连续本地和，得到的块偏移与完成顺序无关。用真实状态转移核对这一证明，包括空闲状态、有效位、payload 位宽和从尾部分区读取的上界。按声明 ID 绑定由函数参数传入的局部扫描与写回函数，分别证明满分区与尾部分区的地址和计算，再组合成全域结果。

### 有界发布协议的分析方法

对静态 launch 上的整数加法前缀协议，可将块内计算和块间状态分别分析。块内从实际访存、向量成员和 warp 操作推导局部前缀及块和，以各区块和 `S[p]` 作为协议分析的符号输入。先验证所有工作组恰好领取一个原子编号、发布地址由此编号唯一确定、布置与实际工作组 ID 无关，以及同步后的共享广播接收了已发布的值。对不能证明这些条件的控制流回退。

对有限通信窗口，不必枚举物理线程调度。根据源码证明未就绪分支只轮询且无可观测更新。在可前进的回溯窗口中，用 `S[p]` 表示局部发布的 payload、用 `sum(S[:p+1])` 表示完整前缀的 payload。对窗口可能读到的就绪状态组合，按源码求值掩码、投票、截断和归约，检查每条返回路径的累积式都覆盖逻辑分区之前的所有项各一次。若没有完整前缀的窗口要继续向前，证明下一窗口严格降低索引、当前窗口覆盖无重叠的项，并在起点使用经源码核对的终止状态。用输入范围与访问覆盖证明打包不会丢失必要位。最后由经过验证的分区关系、局部写回运算和发布值生成有序计算。这个方法可逐项通过受控编译诊断核对，整个算法名称、固定分区形状或数值样本均不能用于选定转换。

[PTX ldmatrix](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-instructions-ldmatrix) · [PTX stmatrix](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-instructions-stmatrix) · [PTX MMA fragments](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-fragment-mma-16816-float) · [PTX async wait](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cp-async-wait-group) · [Single-pass Parallel Prefix Scan with Decoupled Look-back](https://research.nvidia.com/publication/2016-03_single-pass-parallel-prefix-scan-decoupled-look-back)
