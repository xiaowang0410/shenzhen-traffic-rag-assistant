# Day 1/Day 2 交付记录

日期：2026-04-26

## Day 1：知识库定型

已完成：

- 保留并审计原有正式库。
- 新增导入 55 篇深圳交警高频官方 FAQ。
- 正式库达到 147 篇官方资料。
- 清理并修复 1 篇旧导入造成的 `content.md` 中文栏目乱码。
- 检查空正文、重复 URL、失效日期、乱码字段。
- 生成覆盖矩阵：`docs/coverage_matrix.md`。

正式库分类数量：

| 分类 | 数量 |
| --- | ---: |
| 通行规则细则 | 37 |
| 车辆与驾驶人管理 | 30 |
| 交通事故核心 | 28 |
| 交通违法判定与处罚 | 23 |
| 基础法规条例 | 12 |
| 时效性更新库 | 6 |
| 典型事故案例 | 5 |
| 交管政务与便民规则 | 5 |
| 应急与特殊天气交通规范 | 1 |

## Day 2：数据管道

已完成：

- 官方栏目同步源扩展到 10 个。
- 新增高频 FAQ 同步源：交通违法、通行证、机动车、驾驶证、交通事故。
- 生成官方栏目快照：`data/source/source_indexes`。
- 生成增量候选池：`data/review/待核验/import_candidates_seed.json`。
- 当前候选池发现 88 条未入正式库官方资料。
- 新增附件抽取脚本：`scripts/normalize/extract_attachments.py`。
- 新增附件正文合并脚本：`scripts/normalize/merge_attachment_text.py`。
- 新增正式库索引重建脚本：`scripts/publish/rebuild_indexes.py`。
- 新增质量审计脚本：`scripts/verify/audit_kb.py`。
- 索引补齐：`documents.jsonl`、`source_map.json`、`tags.json`、`timeline.json`、`quality_report.json`。

附件抽取结果：

| 结果 | 数量 |
| --- | ---: |
| 新增抽取 | 11 |
| 已存在跳过 | 3 |
| 抽取失败 | 10 |

失败原因：

- 旧 `.doc` 文件需要 Word COM 或其他转换器，本机当前缺少 `pywin32`/Word 自动化能力。
- 个别 PDF 无可抽取文本，可能是扫描件或公告附件壳文件。

这不阻塞当前 MVP，因为关键的深圳处罚裁量、电动自行车限行区域、举报奖励附件正文已经进入知识库。

## 质量审计

命令：

```powershell
$env:PYTHONIOENCODING='utf-8'; python scripts\verify\audit_kb.py --today 2026-04-26
```

结果：

| 指标 | 结果 |
| --- | ---: |
| 正式库文档 | 147 |
| 错误 | 0 |
| 警告 | 0 |

## 后续优先级

1. 补 `应急天气/临时交通管制` 官方资料。
2. 补 `摩托车/电摩` 深圳本地专项规则。
3. 补 `电子警察/违法申诉复议` 高频 FAQ。
4. 从 88 条候选池中人工挑选 10-20 条高价值资料进入正式库。

## 补缺更新

已追加导入 `seed_batch_13_gap_official_docs`，正式库从 147 篇更新为 152 篇。

新增资料覆盖：

- 深圳禁摩现行通告
- 电动自行车合规购买与新国标上牌提醒
- 2026-04-22 启用 60 套交通技术监控设备公告
- 雨天安全行车攻略
- 机动车违反停放、临时停车分档处罚标准

同步增强：

- 附件抽取支持 `.xls` 和 `.xlsx`
- 电子监控设备公告的 Excel 设备清单已合并入 `content.md`
