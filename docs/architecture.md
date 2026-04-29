# 深圳交规助手架构

## 目标

项目聚焦深圳道路交通法规、交通违法判定、事故处理、事故责任分析与典型案例问答。

核心原则：

- 只使用官方来源。
- 原件层和知识库层分离。
- 法规优先于解读，解读优先于 FAQ，FAQ 优先于案例。
- 征求意见稿不能当作现行规则。
- 案例只能解释风险，不能替代法律依据。

## 服务分层

C:\Users\28724\AppData\Local\Programs\Python\Python312\python.exe -m uvicorn ApiService.app:app --host 127.0.0.1 --port 8001

```text
KnowledgeBase = 创建知识库和向量库
KnowledgeBase/UpdatePipeline = 官方更新、多轮 LLM 审核和自动决策
RagService = RAG 底层能力
RetrieveService = 用户问题检索
LlmService = DeepSeek 答案生成
QaService = 问答流程编排
main.py = 应用入口
```

## 目录职责

```text
RagService/
```

放切块、BM25、embedding、向量库、rerank、排序规则和数据结构。

```text
KnowledgeBase/
```

负责读取 `data`，调用 `RagService` 生成 chunks、BM25 索引和 Chroma 向量库。向量库保存在：

```text
KnowledgeBase/vector_db/chroma/
```

```text
KnowledgeBase/UpdatePipeline/
```

负责官方资料更新审核：读取待核验候选，先做硬规则校验，再做 LLM 入库审核、LLM 风险审核和 LLM 一致性审核，最后自动写入 `auto_accepted`、`auto_rejected` 或 `quarantine`。

```text
RetrieveService/
```

负责把用户问题转换成官方依据列表，包含 BM25 检索、向量检索、融合排序、rerank 和法规规则排序。

```text
LlmService/
```

负责 DeepSeek 调用、prompt 组织、引用校验和答案结构化。

```text
QaService/
```

负责串联 `RetrieveService` 和 `LlmService`：

```text
用户问题 -> 检索官方依据 -> DeepSeek 生成答案 -> 返回带引用结果
```

## 数据结构

### source

保存官方原件：

- `official_pages`：官方正文页。
- `official_attachments`：官方附件原件。
- `source_indexes`：栏目页和索引页。

### kb

保存最终给 AI 使用的知识库文档：

- `authoritative`：官方权威知识。
- `derived`：问答语料和法条精简解读。
- `_indexes`：知识库总目录索引。

### provenance

保存追溯信息：

- `manifests`：抓取与落盘记录。
- `sync_logs`：同步日志。

## 建库流程

```text
data/kb/_indexes/documents.jsonl
  -> KnowledgeBase.create_knowledge_base
  -> RagService.chunking
  -> data/rag/chunks/chunks.jsonl
  -> RagService.bm25
  -> data/rag/bm25/bm25_index.json
  -> RagService.embeddings + RagService.vector_store
  -> KnowledgeBase/vector_db/chroma
```

## 更新审核流程

```text
data/review/待核验/import_candidates_seed.json
  -> source_sync.load_candidates
  -> rule_validator
  -> llm_reviewer
  -> llm_risk_reviewer
  -> llm_consistency_checker
  -> import_decider
  -> data/review/auto_accepted 或 auto_rejected 或 quarantine
  -> status_updater
```

## 问答流程

```text
用户问题
  -> QaService.answer
  -> RetrieveService.retrieve
  -> BM25 + Chroma 混合召回
  -> rerank 精排
  -> 法规业务规则排序
  -> LlmService.answer_generator
  -> DeepSeek deepseek-v4-pro
  -> 带引用答案
```
