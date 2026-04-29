const listBox = document.querySelector("#candidate-list");
const detailBox = document.querySelector("#candidate-detail");
const reviewInfo = document.querySelector("#review-info");
const detailStatus = document.querySelector("#detail-status");
const confidencePanel = document.querySelector("#confidence-panel");
const noteInput = document.querySelector("#review-note");
const refreshButton = document.querySelector("#refresh-button");
const syncSourcesButton = document.querySelector("#sync-sources-button");
const runLlmButton = document.querySelector("#run-llm-button");
const importReadyButton = document.querySelector("#import-ready-button");
const reviewLimitInput = document.querySelector("#review-limit");
const pipelineMessage = document.querySelector("#pipeline-message");
const actionButtons = document.querySelectorAll("[data-action]");
const actionRow = document.querySelector(".action-row");
const viewButtons = document.querySelectorAll("[data-view]");

let selectedId = null;
let candidates = [];
let currentView = "manual";
let pipelineStatus = {};
const includeProcessedViews = new Set(["llm", "llm_passed", "llm_failed", "rule_rejected", "ready", "all"]);

const statusLabels = {
  pending: "待人工审核",
  pending_llm: "待 LLM 审核",
  llm_approved: "LLM 默认通过",
  llm_rejected: "LLM 未通过",
  rule_rejected: "规则拦截",
  approve: "人工通过",
  reject: "人工拒绝",
  quarantine: "人工隔离",
};

const reasonLabels = {
  llm_review_not_run: "未运行 LLM 审核",
  rule_validation_failed: "规则校验未通过",
  "rule_warning:weak_traffic_relevance": "交通相关性偏弱",
  case_material_requires_extra_caution: "案例材料需要谨慎复核",
  llm_reviewer_rejected: "LLM 不建议入库",
  high_risk: "高风险资料",
  high_confidence_low_risk: "高置信度低风险",
  review_conflict: "多轮审核意见冲突",
};

function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

function jsonBlock(title, value) {
  return `
    <article class="review-block">
      <h3>${escapeHtml(title)}</h3>
      <pre>${escapeHtml(JSON.stringify(value || {}, null, 2))}</pre>
    </article>
  `;
}

function formatDecisionReasons(reasons) {
  return (reasons || [])
    .map((reason) => {
      const raw = String(reason || "");
      if (reasonLabels[raw]) {
        return reasonLabels[raw];
      }
      if (raw.startsWith("low_confidence:")) {
        return `置信度偏低（${raw.split(":")[1] || ""}）`;
      }
      if (raw.startsWith("medium_confidence:")) {
        return `中等置信度（${raw.split(":")[1] || ""}）`;
      }
      if (raw.startsWith("risk:")) {
        return `风险等级：${raw.split(":")[1] || ""}`;
      }
      return raw || "无";
    })
    .join("；");
}

function setStats(summary) {
  setText("#stat-total", summary.total || 0);
  setText("#stat-source", summary.source_candidates || 0);
  setText("#stat-pending", summary.pending || 0);
  setText("#stat-ready", summary.ready || 0);
  setText("#stat-llm-failed", summary.llm_failed || 0);
  setText("#stat-rule-rejected", summary.rule_rejected || 0);
}

function setText(selector, value) {
  const element = document.querySelector(selector);
  if (element) {
    element.textContent = value;
  }
}

function renderList() {
  listBox.innerHTML = "";
  if (!candidates.length) {
    listBox.innerHTML = '<div class="meta">当前列表暂无记录。</div>';
    return;
  }
  for (const item of candidates) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = `candidate-card${item.candidate_id === selectedId ? " active" : ""}`;
    const confidenceLabel = item.confidence_label || "未审核";
    const statusLabel = item.status_label || statusLabels[item.status] || "待处理";
    button.innerHTML = `
      <strong>${escapeHtml(item.title || "未命名资料")}</strong>
      <span>${escapeHtml(item.source_org || "未标注来源")} · ${escapeHtml(item.publish_date || "未标注日期")}</span>
      <span class="candidate-meta-line">
        <span>${escapeHtml(item.category || "未分类")} / ${escapeHtml(statusLabel)}</span>
        <span class="confidence-badge">${escapeHtml(confidenceLabel)}</span>
      </span>
    `;
    button.addEventListener("click", () => selectCandidate(item.candidate_id));
    listBox.appendChild(button);
  }
}

function renderDetail(item) {
  updateActionButtons(item);
  detailStatus.textContent = item.status_label || statusLabels[item.status] || item.status || "待人工审核";
  const tags = (item.tags || []).map((tag) => `<span>${escapeHtml(tag)}</span>`).join("");
  const llmSuggestion = item.llm_suggestion_label || "未进行 LLM 审核";
  confidencePanel.innerHTML = `
    <div>
      <span class="meta">置信度</span>
      <strong>${escapeHtml(item.confidence_label || "未审核")}</strong>
    </div>
    <div>
      <span class="meta">LLM 建议</span>
      <strong>${escapeHtml(llmSuggestion)}</strong>
    </div>
  `;
  detailBox.className = "detail-content";
  detailBox.innerHTML = `
    <h3>${escapeHtml(item.title || "未命名资料")}</h3>
    <dl class="field-grid">
      <dt>来源部门</dt><dd>${escapeHtml(item.source_org || "未标注")}</dd>
      <dt>来源链接</dt><dd><a href="${escapeHtml(item.source_url)}" target="_blank" rel="noreferrer">${escapeHtml(item.source_url)}</a></dd>
      <dt>发布日期</dt><dd>${escapeHtml(item.publish_date || "未标注")}</dd>
      <dt>生效日期</dt><dd>${escapeHtml(item.effective_date || "未标注")}</dd>
      <dt>失效日期</dt><dd>${escapeHtml(item.expire_date || "未标注")}</dd>
      <dt>分类</dt><dd>${escapeHtml(item.category || "未分类")} / ${escapeHtml(item.subcategory || "未分类")}</dd>
      <dt>置信度</dt><dd>${escapeHtml(item.confidence_label || "未审核")}</dd>
      <dt>风险等级</dt><dd>${escapeHtml(item.risk_level_label || "未评估")}</dd>
      <dt>当前状态</dt><dd>${escapeHtml(item.status_label || statusLabels[item.status] || "待处理")}</dd>
      <dt>决策原因</dt><dd>${escapeHtml(formatDecisionReasons(item.decision_reasons) || "无")}</dd>
    </dl>
    <div class="tag-row">${tags || "<span>无标签</span>"}</div>
  `;
  reviewInfo.innerHTML = [
    jsonBlock("规则校验", item.rule_validation),
    jsonBlock("LLM 入库审核", item.llm_review),
    jsonBlock("LLM 风险审核", item.risk_review),
    jsonBlock("LLM 一致性审核", item.consistency),
  ].join("");
}

function updateActionButtons(item) {
  const hasItem = Boolean(item?.candidate_id);
  const alreadyReady =
    currentView === "ready" ||
    currentView === "llm_passed" ||
    item?.status === "llm_approved" ||
    item?.status === "approve";
  const alreadyRejected =
    currentView === "llm_failed" ||
    currentView === "rule_rejected" ||
    item?.status === "llm_rejected" ||
    item?.status === "rule_rejected" ||
    item?.status === "reject";

  actionRow?.classList.toggle("compact", hasItem && (alreadyReady || alreadyRejected));
  for (const button of actionButtons) {
    const isApproveButton = button.dataset.action === "approve";
    const isRejectButton = button.dataset.action === "reject";
    button.hidden = hasItem && ((alreadyReady && isApproveButton) || (alreadyRejected && isRejectButton));
    button.disabled = !hasItem;
  }
}

async function selectCandidate(candidateId) {
  selectedId = candidateId;
  renderList();
  const response = await fetch(`/review/candidates/${encodeURIComponent(candidateId)}`);
  if (!response.ok) {
    return;
  }
  const item = await response.json();
  renderDetail(item);
}

async function loadCandidates() {
  const includeProcessed = includeProcessedViews.has(currentView);
  const response = await fetch(
    `/review/candidates?view=${encodeURIComponent(currentView)}&include_processed=${includeProcessed}`,
  );
  const payload = await response.json();
  setStats(payload.summary || {});
  candidates = payload.candidates || [];
  if (!candidates.some((item) => item.candidate_id === selectedId)) {
    selectedId = null;
  }
  if (!selectedId && candidates[0]) {
    selectedId = candidates[0].candidate_id;
  }
  renderList();
  if (selectedId) {
    await selectCandidate(selectedId);
  } else {
    updateActionButtons(null);
    detailStatus.textContent = "未选择";
    detailBox.className = "detail-empty";
    detailBox.textContent = "从左侧选择一条候选资料。";
    reviewInfo.innerHTML = "";
    confidencePanel.innerHTML = `
      <div>
        <span class="meta">置信度</span>
        <strong>未选择</strong>
      </div>
      <div>
        <span class="meta">LLM 建议</span>
        <strong>未选择</strong>
      </div>
    `;
  }
}

async function submitAction(action) {
  if (!selectedId) {
    return;
  }
  const response = await fetch(`/review/candidates/${encodeURIComponent(selectedId)}/${action}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ note: noteInput.value, reviewer: "local_user" }),
  });
  if (!response.ok) {
    const payload = await response.json();
    alert(payload.detail || "操作失败");
    return;
  }
  noteInput.value = "";
  selectedId = null;
  await loadCandidates();
}

function setPipelineMessage(text, tone = "normal") {
  pipelineMessage.textContent = text;
  pipelineMessage.dataset.tone = tone;
}

function reviewLimit() {
  const value = Number.parseInt(reviewLimitInput.value, 10);
  if (Number.isNaN(value)) {
    return 20;
  }
  return Math.min(200, Math.max(1, value));
}

async function postJson(url, body) {
  const response = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body || {}),
  });
  const payload = await response.json();
  if (!response.ok) {
    const detail = payload.detail;
    if (typeof detail === "string") {
      throw new Error(detail);
    }
    throw new Error(detail?.message || "操作失败");
  }
  return payload;
}

async function loadPipelineStatus() {
  try {
    const response = await fetch("/review/pipeline-status");
    const payload = await response.json();
    pipelineStatus = payload.actions || {};
    syncSourcesButton.title = pipelineStatus.sync_sources?.message || "";
    runLlmButton.title = pipelineStatus.llm_review?.message || "";
    return pipelineStatus;
  } catch {
    pipelineStatus = {};
    return pipelineStatus;
  }
}

async function ensurePipelineActionAllowed(action) {
  const status = (await loadPipelineStatus())[action];
  if (status && !status.can_run) {
    setPipelineMessage(status.message, "error");
    return false;
  }
  return true;
}

async function runAction(button, pendingText, pendingButtonText, action) {
  const originalText = button.textContent;
  button.disabled = true;
  button.textContent = pendingButtonText;
  setPipelineMessage(pendingText);
  try {
    const message = await action();
    setPipelineMessage(message, "success");
    await loadPipelineStatus();
    await loadCandidates();
  } catch (error) {
    setPipelineMessage(error.message || "操作失败", "error");
  } finally {
    button.disabled = false;
    button.textContent = originalText;
  }
}

refreshButton.addEventListener("click", loadCandidates);
syncSourcesButton.addEventListener("click", async () => {
  if (!(await ensurePipelineActionAllowed("sync_sources"))) {
    return;
  }
  runAction(syncSourcesButton, "正在搜索官网资料...", "搜索中...", async () => {
    const payload = await postJson("/review/sync-sources", {
      refresh_indexes: true,
      max_items: 20,
      max_items_per_source: 20,
      recent_days: 3,
      exclude_existing_kb: true,
    });
    const sync = payload.sync || {};
    const filters = sync.filters || {};
    const refresh = sync.refresh || {};
    currentView = "source";
    selectViewButton("source");
    if (!sync.candidate_count) {
      if (refresh.source_count && refresh.error_count >= refresh.source_count) {
        return `官网刷新失败，已用本地缓存检查：近 ${filters.recent_days || 3} 天没有未入库候选资料，本次不占用搜索次数。`;
      }
      return `近 ${filters.recent_days || 3} 天没有找到未入库候选资料，本次不占用搜索次数。已跳过知识库重复 ${filters.skipped_existing_kb || 0} 条。`;
    }
    return `已生成 ${sync.candidate_count || 0} 条近 ${filters.recent_days || 3} 天候选资料，已跳过知识库重复 ${filters.skipped_existing_kb || 0} 条。`;
  });
});

runLlmButton.addEventListener("click", async () => {
  if (!(await ensurePipelineActionAllowed("llm_review"))) {
    return;
  }
  runAction(runLlmButton, "正在运行 LLM 多轮审核...", "审核中...", async () => {
    const payload = await postJson("/review/run-llm-review", {
      max_candidates: reviewLimit(),
    });
    const review = payload.review || {};
    const summary = payload.summary || {};
    currentView = "llm_passed";
    selectViewButton("llm_passed");
    return `审核完成：候选 ${review.candidates || 0} 条，通过待入库 ${summary.ready || 0} 条，待人工复核 ${summary.pending || 0} 条，LLM未通过 ${summary.llm_failed || 0} 条，规则拦截 ${summary.rule_rejected || 0} 条。`;
  });
});

importReadyButton.addEventListener("click", () => {
  runAction(importReadyButton, "正在写入知识库并增量同步向量库...", "加入中...", async () => {
    const payload = await postJson("/review/import-ready", {
      vector_mode: "incremental",
    });
    const result = payload.import_result || {};
    const kbResult = result.kb_result || {};
    const vectorText =
      result.vector_mode === "incremental"
        ? `新增向量 ${kbResult.vector_documents ?? 0} 条`
        : result.vector_mode === "skip"
          ? "未同步向量库"
          : `重建向量 ${kbResult.vector_documents ?? 0} 条`;
    currentView = "ready";
    selectViewButton("ready");
    return `入库完成：待入库 ${result.ready_count || 0} 条，新增 ${result.imported_count || 0} 条，跳过 ${result.skipped_count || 0} 条，${vectorText}。`;
  });
});

function selectViewButton(view) {
  for (const item of viewButtons) {
    item.classList.toggle("active", item.dataset.view === view);
  }
}

for (const button of viewButtons) {
  button.addEventListener("click", async () => {
    currentView = button.dataset.view;
    selectedId = null;
    selectViewButton(currentView);
    await loadCandidates();
  });
}
for (const button of actionButtons) {
  button.addEventListener("click", () => submitAction(button.dataset.action));
}

loadPipelineStatus();
loadCandidates();
