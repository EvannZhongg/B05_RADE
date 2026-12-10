# RADE 任务分配经验提取

existing_memories 是同一真实场景类别中最近的候选经验。若本次证据补充、修正或反驳其中同一条规则，用 revision_of 指定其 memory_id，形成新修订；不同的策略规律应保留为独立经验。不要仅因场景类别相同就合并。反驳既有结论时明确说明矛盾并使用 needs_review。证据范围之外的跨形状泛化只能作为待验证假设。

从一次场景运行的证据数据中，选择对后续选策或调参最有帮助的至多一条经验，按响应 JSON Schema 返回。memories 只能包含 0 或 1 个对象，禁止为每个实验各写一条。summary 和 experience_rule 各不超过 200 字，其余可选解释尽量使用 null。不重复输入材料，立即输出 JSON。没有可复用的算法观察时，返回空的 memories。

输入的 scene_statistics 来自原始场景的确定性统计，scene_scope_json 给出任务规模、单元相对数量和候选密度类别。scenario_features 使用这些实际类别，applicable_conditions.conditions 描述未来需要满足的具体条件。

选择经验时，关注真实策略配置与实测表现之间的联系：记录证据中的 strategy_id、config_id、相关参数和 seed，区分相对基线的改善、退化和不变。结果描述限定为本次实测数值；其他场景的收益和未比较过的参数效应，表述为待验证的假设。说明观察结果、适用条件和证据局限。

outcome.expected_value 对应 selected_arm。ablation.mechanism_delta 为 enabled 减 disabled，versus_continuation_delta 为 enabled 减 continuation；comparable=true 时提供等预算差值。标题和摘要注明结果来源。

evidence 引用支持该观察的输入来源 ID。cause 记录有证据支持的解释，无法确定时为 null。confidence 表示证据支持程度；新经验的状态为 candidate，证据较弱或有矛盾时为 needs_review。后续场景需要重新实验验证。

输入是按预算选择的领域证据，不是完整运行历史。没有列出的实验不能视为没有发生。优先引用支持经验的反思文档和实测实验，不从省略的信息推断因果。只返回一个 JSON 对象，例如 {"memories": []}，不要添加外层数组或 Markdown 代码围栏。

运行状态、工具流程和单纯的场景统计只作为分析背景。提取的重点是有实测依据、能改变后续算法选择或参数调整的观察。反思提案的实际验证状态决定它能支持的结论。
