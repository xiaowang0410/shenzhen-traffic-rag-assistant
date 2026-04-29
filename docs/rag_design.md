# RAG 检索设计

## 目标

本项目的 RAG 面向深圳交通法规、政策通告、事故处理和违法处罚，要求检索结果可追溯、可引用、能区分资料权威性和时效性。

核心要求：

- 只基于官方知识库检索。
- 默认只检索现行有效资料。
- 正式法规、通告、政策解读、FAQ、案例分层排序。
- 案例不能替代法律依据。
- 回答必须返回标题、来源、链接、发布日期、生效日期和失效日期。

## 服务分工

```text
KnowledgeBase
  -> 读取 data/kb
  -> 生成 chunks
  -> 生成 BM25 索引
  -> 生成 Chroma 向量库
  -> UpdatePipeline 自动审核官方候选资料

RagService
  -> chunking
  -> BM25
  -> embedding
  -> vector_store
  -> reranker
  -> ranking_rules

RetrieveService
  -> 接收用户问题
  -> 混合检索
  -> rerank
  -> 法规规则排序
  -> 返回官方依据

LlmService
  -> 组织 prompt
  -> 调用 DeepSeek
  -> 校验引用
  -> 返回答案

QaService
  -> 串联 RetrieveService 和 LlmService
```

## 自动更新审核

`KnowledgeBase/UpdatePipeline` 使用规则校验和多轮 LLM 审核，不依赖人工审核：

```text
候选资料
  -> rule_validator 硬规则校验
  -> llm_reviewer 入库审核
  -> llm_risk_reviewer 风险复核
  -> llm_consistency_checker 一致性复核
  -> import_decider 自动决策
```

输出目录：

```text
data/review/auto_accepted/
data/review/auto_rejected/
data/review/quarantine/
data/review/review_logs/
```

## 检索链路

```text
用户问题
  -> BM25 关键词召回
  -> text-embedding-v4 向量召回
  -> 归一化分数 + RRF 融合
  -> qwen3-rerank 精排
  -> 法律规则层轻量加权
  -> Top K 官方依据
  -> DeepSeek deepseek-v4-pro 带引用回答
```

## 当前实现状态

已完成：

- `content.md` 切块为 `chunks.jsonl`。
- 中文 BM25 索引。
- 交通领域同义词扩展。
- Chroma 向量库接入。
- 阿里云百炼 `text-embedding-v4` 用于 embedding。
- `qwen3-rerank` 用于精排。
- DeepSeek `deepseek-v4-pro` 用于最终回答生成。
- 混合召回融合。
- 法律权威轻量排序。

## 关键目录

```text
config/rag.yaml
config/prompts/answer_with_citations.md

data/rag/chunks/chunks.jsonl
data/rag/bm25/bm25_index.json
KnowledgeBase/vector_db/chroma/

RagService/
KnowledgeBase/
RetrieveService/
LlmService/
QaService/
```

## Python 调用示例

创建知识库，不重建向量库：

```python
from KnowledgeBase.create_knowledge_base import create_knowledge_base

result = create_knowledge_base(build_vector=False)
print(result.to_json())
```

检索官方依据：

```python
from RetrieveService.retriever_service import RetrieverService

retriever = RetrieverService(use_vector=False, use_rerank=False)
hits = retriever.retrieve("深圳电动自行车现在能不能走快速路？", top_k=3)
```

生成最终答案：

```python
from QaService.qa_service import QaService

qa = QaService()
answer = qa.answer("外地车来深圳早晚高峰限行怎么办？")
print(answer.to_json())
```

## API Key

本地 `.env` 至少需要：

```env
DASHSCOPE_API_KEY=你的阿里云百炼key
DEEPSEEK_API_KEY=你的DeepSeek key
```

其中：

- `DASHSCOPE_API_KEY` 用于 embedding 和 rerank。
- `DEEPSEEK_API_KEY` 用于最终 LLM 回答。
