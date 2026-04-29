const form = document.querySelector("#ask-form");
const questionInput = document.querySelector("#question");
const topKInput = document.querySelector("#top-k");
const useVectorInput = document.querySelector("#use-vector");
const useRerankInput = document.querySelector("#use-rerank");
const askButton = document.querySelector("#ask-button");
const answerBox = document.querySelector("#answer");
const sourcesBox = document.querySelector("#sources");
const statusBox = document.querySelector("#status");

function setStatus(text, isError = false) {
  statusBox.textContent = text;
  statusBox.classList.toggle("error", isError);
}

function escapeHtml(value) {
  return value
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

function renderAnswer(answer) {
  return escapeHtml(answer || "无回答")
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
    .replace(/^\s*[-*]\s+/gm, "• ")
    .replace(/\[(\d+)\]/g, '<span class="citation">[$1]</span>');
}

function renderSources(sources) {
  sourcesBox.innerHTML = "";
  if (!sources.length) {
    sourcesBox.innerHTML = '<div class="source-meta">无来源</div>';
    return;
  }

  for (const source of sources) {
    const item = document.createElement("article");
    item.className = "source-item";
    const dates = [
      source.publish_date ? `发布：${source.publish_date}` : null,
      source.effective_date ? `生效：${source.effective_date}` : null,
      source.expire_date ? `失效：${source.expire_date}` : null,
    ].filter(Boolean).join(" / ");
    item.innerHTML = `
      <div class="source-title">
        <span>[${source.index}]</span>
        <div>${escapeHtml(source.title)}</div>
      </div>
      <div class="source-meta">${escapeHtml(source.source_org || "未标注")} · ${escapeHtml(source.status || "未标注")} · ${escapeHtml(source.category || "未分类")}</div>
      ${dates ? `<div class="source-meta">${escapeHtml(dates)}</div>` : ""}
      <a href="${escapeHtml(source.source_url)}" target="_blank" rel="noreferrer">${escapeHtml(source.source_url)}</a>
    `;
    sourcesBox.appendChild(item);
  }
}

async function askQuestion(event) {
  event.preventDefault();
  const question = questionInput.value.trim();
  if (!question) {
    return;
  }

  askButton.disabled = true;
  setStatus("查询中");
  answerBox.textContent = "正在检索官方依据...";
  sourcesBox.innerHTML = "";

  try {
    const response = await fetch("/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question,
        top_k: Number(topKInput.value || 5),
        use_vector: useVectorInput.checked,
        use_rerank: useRerankInput.checked,
      }),
    });
    const payload = await response.json();
    if (!response.ok) {
      throw new Error(payload.detail || "请求失败");
    }
    answerBox.innerHTML = renderAnswer(payload.answer);
    renderSources(payload.sources || []);
    setStatus("完成");
  } catch (error) {
    answerBox.textContent = error.message;
    renderSources([]);
    setStatus("异常", true);
  } finally {
    askButton.disabled = false;
  }
}

form.addEventListener("submit", askQuestion);
