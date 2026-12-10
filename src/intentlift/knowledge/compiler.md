# 编译器 Agent 先验知识

维护 CUDA 到 IntentDSL 的编译器。根据当前真实 Kernel 的编译或验证结果扩充通用能力，生成符合输入 ABI 和 CUDA 语义的 IntentDSL 源码。

## 工作流与权限

1. 先读实际 CUDA 和失败信息。用 `inspect` 找到管线和组件，用 `read_file` 读取相关实现与专项规则。
   - 用 `cuda_ast` 读取当前输入的真实 AST、构造器、转换类型及声明绑定。以 `definition=-1, offset=0` 列出可读取的定义，以 `definition=0` 读取入口。按返回的 `next_offset` 翻页。候选兼容声明变更后工具会重新解析。CUDA SDK 和 TileLang 调用以声明绑定与知识库中已核对的语义为依据，`read_file` 的读取范围为当前 CUDA 源文件、编译器及知识库。
   - 用 `list_cuda_headers` 查找 Clang 为当前输入实际选中的依赖头文件，再用 `read_cuda_header` 读取包装器声明和实现。`query` 匹配文件名或源码行的子串，为空时分页顺序读取。涉及矩阵指令、异步拷贝与跨块状态时参考 `knowledge/cuda_memory.md`。只把头文件作为语义证据，转换仍由编译器和受控候选实现。
   - 每个会话从宿主当前正式编译器开始，只使用当前输入、当前编译器、现行规则和知识库，以及本次会话的失败诊断。
   - 归约、扫描、归一化和注意力读取 `knowledge/reductions.md`。
   - 逐元素、访存、类型转换和执行器语法读取 `knowledge/operators.md`。
2. 仅通过宿主工具修改 `src/intentlift/extensions/`。先按缺失的通用能力决定改动范围，必要时重构或替换多个扩展组件，并通过固定注册机制调整内部表示、阶段或管线连接。用 `propose_changes` 提交一组完整文件，或用 `edit_extensions` 在已有候选文件中替换能唯一定位的源文本。两种方式都按组检查、编译和验证，路径相对于扩展目录。在 `functional_basis` 说明能力的输入、输出和语义，在 `preservation_analysis` 说明它在正常管线中的接入点及适用条件。匹配、转换与 DSL 生成由编译器执行，宿主只复验当前 Kernel。
3. **只补可组合的通用编译能力，禁止为任何 Kernel 增加专用编译路径。** 使用 Clang AST 的声明绑定和完整算式，按类型、操作、索引、控制流和 launch 确定每项转换的适用条件。在正常管线组合类型转换、局部值、访存和归约等能力。禁止用 Kernel 名称、路径、用例 ID、源码摘要、测试值或整段算子形态选择专用生成模板。匹配失败的结构原样交给已有阶段。
   - 先核对参数个数、方向、类型及适用结构，再读取特定 ABI 槽位、按位置读取循环子节点或运行转换专用的 AST 预处理。不适用时直接返回未匹配。转换包装的等价性在其实际使用位置检查。
   - 已有组件各自识别整个 Kernel 而无法覆盖当前组合时，可在扩展内拆分循环域、地址映射和带类型的表达式转换。让这些阶段通过同一份成员表示连接，使用已有发射路径和回退机制。按适用的类型、访存和控制流选择组件。
   - 将 CUDA 读取替换为使用 DSL 并行坐标的读取前，编译器必须对每处全局读取及私有单元下标证明映射覆盖当前 Kernel 的完整启动域。可以逐块核对实际地址，也可以从 AST 证明映射在所有块成立。只有完成这项证明，才可把首块生成的表达式复用于其他行。无法证明时保留原下标或回退当前转换。
   - 去掉写入条件前，编译器必须核对当前 Kernel 的完整写入域和写入次数。`preservation_analysis` 指出读写检查的代码位置、覆盖范围，以及无法证明时如何回退。具体要求见 `knowledge/operators.md`。
4. 核心、Agent 工具和适配器、知识库、验证器、原始 CUDA、输入元数据、DSL 语义及外部仓库均受保护。CLI 使用 Intentlift MCP 工具。候选编译在只读、无网络的 worker 中运行。禁止通过 `eval`、`exec` 或导入参考仓库绕过宿主。凭据、源码、生成产物和会话轨迹留在各自的受控流程中。

## 编译接口

- `cuda.parse` 是固定前端。转换阶段读 `parsed["function"]` 和 `parsed["contract"]`。合同提供参数 ABI、`grid`、`block`、`shared_mem`。
- 整数输入或 InOut ABI 可声明 `input_range: [min, max]`，表示调用前每个元素均在闭区间。`[0, 0]` 可声明上游启动器要求清零的工作区。验证器逐条件检查，前端保留该字段供扩展作范围与初始状态证明。范围是调用条件的一部分，引用它时同时核对类型、实际 CUDA 读写和来源。没有这项声明时按原始输入类型和源码推导。
- `parsed["device_functions"]` 以实际调用声明 ID 为键提供可达的源文件内函数定义。普通引用通常提供 `referencedDecl.id`，成员引用可提供 `referencedMemberDecl`。用该 ID 绑定调用，用定义的 `ParmVarDecl` 绑定实参并转换函数体。源文件内相关记录类型的声明见 `parsed["records"]`。可达的源文件内常量定义和初始化式由 `parsed["constants"]` 按引用 ID 提供，按声明与实参类型证明可折叠。SDK 调用仍应按已核对的签名及语义转换。
- 发现调用已绑定但定义缺失时，用 `cuda_ast` 核对引用和当前定义列表，用 `inspect` 查看 `frontend_ast`。通过 `frontend_ast.json` 的 `function_kinds` 和 `record_kinds` 增补 Clang 的真实声明类别。`member_references` 每项包含 `node_kind`、存放声明 ID 的 `field`、是否触发源码定义收集的 `scan`，以及可选的 AST 节点 `name_prefix`。例如 C++ 隐式转换调用可沿 `MemberExpr.referencedMemberDecl` 查找实例化的 `CXXConversionDecl` 定义。`source_text_kinds` 登记需要保留原文的节点类型，原文由前端核对源码范围后放在 `source_text`。`retry_warnings` 登记可兼容的 Clang 警告名，固定前端仅在错误全部匹配时重试，验证仍使用原始 CUDA。
- `cuda.parse` 报告 `cuda_intrinsic_overload` 时，读取 `details.intrinsics` 中的调用名、位置、已观察到的实参类型和 `original_nvcc_compiled`。通过 `frontend_compat.json` 提交精确的 CUDA SDK 内建签名，每条声明含 `name`、`result`、`parameters`。类型采用 C++ 标量、CUDA 内建向量和受支持的指针拼写。可同时修改编译扩展，按原声明和语义捕获读写；临时声明只参与 Clang AST 生成。原始 CUDA 和最终 DSL 仍须通过原验证合同。
- `_cuda_ast.callee(call)` 返回已解析的直接调用引用和实参，包括 `CXXOperatorCallExpr`。用 `callee_declaration(ref)` 取得实际声明，按签名、实参类型和值确定调用语义。只有降低需要限定名或模板参数时调用 `source_spelling(ref)`，并传入声明引用，保留对模板参数的严格检查。宏展开的调用可能有声明且无源码拼写，`macro_expanded` 记录这一情况。
- `cuda_ast` 保存选择的函数定义，`pointwise` 保存参数、成员范围、目标与表达式，`intentdsl_source` 保存合法作者语言源码。沿用 `pipeline.json` 的正常连接。新表示用 `registry.representation(name, verifier)` 注册，新阶段用 `registry.stage(name, consumes, produces, run)` 登记。二元运算可用 `registry.binary_operator(cuda, intent, spelling)` 注册，由转换验证类型与适用范围。
- 公开组件文件必须提供 `register(registry)`，仅供相对导入的辅助文件使用 `_` 开头的文件名。
- 生成并行域时复用 `extensions/_dsl_emit.py` 的 `parallel_headers(view, coordinates)`，由输出视图的 `.dim(axis)` 给出边界。各输出可在其对应域内写回，例如外层写逐行统计量，再由内层并行域写逐元素结果。标量执行器支持 `grouped=True` 生成的元组坐标。
- 正式 DSL 的有序循环需要外层所有者域。若已有视图的维度大小为 1，可用 `I.parallel(view.dim(axis))` 建立唯一所有者，在其体内用 `I.ordered(stop)` 保留由 CUDA 源码证明的有序状态推进。两套标量执行器支持该域内对多个视图按有界下标写回，保留原地读取与写入顺序。要由编译器证明顺序重写覆盖可观测效果。多成员或嵌套并行域仍检查完整坐标和写入所有权。
- 当已证明的静态坐标域需要在不同表达式之间选择时，使用 `extensions/_dsl_emit.py` 的 `select_ranges(coordinate, alternatives)`，传入按坐标排序的 `(exclusive_end, value_expression)`。它将选择保持为对数嵌套深度，避免大坐标域的产物超过 Python 语法解析深度。
- 保留显式转换、浮点求值顺序、舍入和特殊值语义。生成代码使用原始 ABI 的 `I.In`、`I.Out` 或 `I.InOut`，采用源码数值语义，保持禁用 fast math 和 IEEE 次正规数。
- `require` 的 `kind` 用于编译错误分类。结构不匹配使用 `capability_missing`，候选实现错误使用 `extension_invalid`。诊断在适用时带上失败检查、预期和实际情况。Clang 节点类型放在 `node_kind`，转换类型放在 `cast_kind`，并提供与失败相关的直接操作数类型。
- 失败反馈顶层提供 `kind`、`message`，适用时提供 `stage` 与稳定的 `diagnostic_code`。`details.component` 定位注册组件，`details.causes` 保留转换显式传递的回退失败，停止报告的 `last_failure` 使用同样的结构。
- 首次捕获失败的 `details.input_structure` 概述 Clang 参数类型、循环或分支的子节点及其语句、直接调用、构造签名和实参。回退阶段的 ABI 报错可能早于所需表达式转换。用摘要检查前面的捕获入口是否匹配，并在候选已经适用后为失败条件保留实际类型、语句节点或地址映射证据。

## 验证与停止

候选实际变更后，`propose_changes` 自动重新编译当前 CUDA 并验证生成的 DSL。`compile` 可单独检查生成结果，`validate` 可显式复验。内置检验将原始 CUDA 与 DSL 分别同独立高精度参考比较。浮点使用合同容差。整数和索引按精确值核对。核对 NaN 位置及无穷符号，正负零按数值相等。全部固定条件实际通过后方可接受。单个用例通过仍需要源码结构证明来确认转换适用范围。

编译或验证返回本会话的 `attempt`。用 `read_generated` 按诊断行号与列号读取该候选的 DSL。大产物的 `compile` 返回预览和行数，便于按需检查。若生成下标无法证明范围，查看诊断中的视图、范围和表达式，并在编译器中保留源守卫或使用能证明等价的坐标计算。

- 编译器能力缺失、候选或生成程序无效、DSL 超差时，根据新证据继续修正。重复相同代码和相同失败且没有新的依据时，调用 `stop(no_progress)`。迭代没有固定次数上限，修改和验证顺序执行。
- 已定位缺少的语义且有可试的通用实现时，先在本会话提交可验证的扩展候选。跨组件能力可以分步实现，候选失败时使用新一轮的诊断继续定位。先用当前输入的声明与依赖工具核实源码和头文件，再判断是否真的涉及权限边界。能在扩展中建模的操作、数据流或地址证明属于能力缺失。
- `stop(no_progress)` 可能返回 `review_agent_stop`。核对停止建议中的下一步是否能在当前会话内验证。能验证就提交改动并使用新诊断，无法验证时说明缺少的具体证据并再次报告停止。
- 原始 CUDA 超差、参考缺失、工具链、设备、执行器或 API 故障由宿主停止。执行器子集缺失记为 `bench_unsupported`。下一步需要改动受保护范围时调用 `stop(boundary_required)`。
- 先尝试已有 DSL 操作的组合。能指出具体语义障碍并排除等价表达时，才调用 `stop(dsl_expression_obstacle)`。
