# 深圳交规助手

基于官方来源知识库的深圳交通法规 RAG 助手，支持检索、重排、带引用回答，以及候选资料审核与入库流程。

## 功能概览

- 官方来源知识检索（BM25 + 向量检索 + 融合排序）
- Rerank 精排与带引用问答
- FastAPI 服务与简易前端页面
- 候选资料同步、LLM 审核、人工审核、入库流程

## 环境要求

- Python 3.11+

## 快速开始

1. 安装依赖

```bash
pip install -r requirements.txt
```

2. 配置环境变量

```bash
copy .env.example .env
```

填写 `.env` 中的 API Key（不要提交到仓库）。

3. 启动服务

```bash
uvicorn ApiService.app:app --host 0.0.0.0 --port 8000 --reload
```

4. 访问

- 首页: `http://127.0.0.1:8000/`
- 健康检查: `http://127.0.0.1:8000/health`
- API 文档: `http://127.0.0.1:8000/docs`

## 目录结构

```text
ApiService/         # API 服务层
QaService/          # 问答编排
RetrieveService/    # 检索服务
RagService/         # RAG 基础组件
LlmService/         # LLM 客户端封装
KnowledgeBase/      # 知识库构建与更新流程
config/             # 配置与提示词
data/               # 数据与索引产物
docs/               # 设计文档
```

## 安全说明

- `.env` 已在 `.gitignore` 中默认忽略。
- 请勿提交真实密钥、令牌或私有证书文件。

## License

MIT
