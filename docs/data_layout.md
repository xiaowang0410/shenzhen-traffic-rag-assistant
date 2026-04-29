# 数据目录说明

## data/source

原件层，只存官方材料：

- `official_pages/`：页面原件，如 HTML、MHTML
- `official_attachments/`：附件原件，如 PDF、DOC、WPS、XLS
- `source_indexes/`：官方栏目页、目录页、索引页

## data/kb

知识库主层，只存整理后的知识文档：

- `authoritative/`：官方权威知识
- `derived/`：基于权威知识派生的问答语料和通俗解读
- `_indexes/`：全局索引

`_indexes/` 当前包含：

- `documents.jsonl`：正式库文档总索引
- `source_map.json`：文档与官方原件、附件的映射
- `tags.json`：标签到文档的倒排索引
- `timeline.json`：按发布日期排序的时间线
- `quality_report.json`：最近一次质量审计结果

## data/provenance

追溯层：

- `manifests/`：单文档抓取记录
- `sync_logs/`：每次同步记录

## data/review

人工核验层：

- `待核验/`：来源可靠但状态、分类或正文提取未确认
- `排除项/`：非交通内容、噪音页、无效页
- `移出正式库/`：曾进入正式库、但不适合作为默认现行权威知识的材料，例如历史失效文件、征求意见稿、普通曝光新闻、泛化安全提醒

`待核验/import_candidates_seed.json` 是官方栏目同步后生成的候选导入批次。它不是正式库，必须核验后才能导入。

## data/kb/derived

派生层不是法律依据，只用于增强 RAG 召回和回答组织：

- `场景化问答语料/`：高频用户问题的推荐回答结构
- `法条精简解读/`：核心规则的通俗解释
- `_indexes/derived_documents.jsonl`：派生文档索引

每篇派生文档必须包含 `source_refs`，回链到 `data/kb/authoritative` 中的官方资料。
