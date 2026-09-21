LangGraph 是一个用于构建有状态、多 actor 应用的大语言模型应用框架。

它的核心抽象是状态图（StateGraph）：开发者把应用的每一步定义为图中的节点，节点之间通过边连接，共享一个中心化的状态对象。每个节点读取状态、调用 LLM 或工具，然后把结果写回状态。这种显式的状态管理让复杂的多 agent 协作流程变得可控、可调试。

LangGraph 的主要概念包括：节点（Node）是执行单元，通常是一次 LLM 调用或工具调用；边（Edge）定义执行顺序，条件边（conditional edge）可以根据状态动态选择下一个节点，这是实现循环和分支的基础；状态（State）是所有节点共享的数据结构，通常用 TypedDict 定义，并可以为每个字段指定 reducer 函数来控制更新方式。

create_react_agent 是 LangGraph 提供的预置构造器，一行代码就能创建一个带工具调用能力的 ReAct 循环 agent。它内部维护 agent 节点（调用 LLM 决定下一步）和 tools 节点（执行工具调用）之间的消息传递循环，直到模型决定不再调用工具为止。

对于更复杂的编排，开发者可以手写 StateGraph：先用 add_node 注册各角色节点，再用 add_edge 画线性流程、add_conditional_edges 画分支和循环。图编译（compile）之后得到可调用的应用，支持 invoke（同步）、stream（流式）等多种执行方式，还可以通过 recursion_limit 防止无限循环。

LangGraph 还内置了持久化（checkpointing）能力，可以把每一步执行后的状态快照存入 SQLite 或 Postgres，实现时间旅行调试、中断恢复和人机协同（human-in-the-loop）审批。这是它相对其他框架最显著的差异点之一。
