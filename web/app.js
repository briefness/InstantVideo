const state = {
  config: null,
  runs: [],
  currentRun: null,
  currentRunId: window.location.hash.slice(1),
  selectedShotId: null,
  selectedTakeUrl: null,
  draftEdits: {},
  draftRunId: null,
  toastTimer: null,
  eventSource: null,
  streamedRunId: null,
};

const GENRE_PRESETS = [
  {
    id: "product_ad",
    label: "产品广告",
    aspect_ratio: "16:9",
    style: "premium",
    crew: "off",
    delivery_mode: "reviewed",
    pregen_anchors: true,
    parallel_waves: true,
    request: "15秒精品手冲咖啡品牌广告，从烘焙咖啡豆特写、水流注入滤杯到玻璃杯中琥珀色咖啡特写，光影质感高级克制",
  },
  {
    id: "short_drama",
    label: "短剧剧情",
    aspect_ratio: "9:16",
    style: "dramatic",
    crew: "auto",
    delivery_mode: "reviewed",
    pregen_anchors: true,
    parallel_waves: false,
    request: "15秒都市悬疑竖屏短剧：雨夜咖啡馆窗边，女主翻开匿名信抬头对视门口撑黑伞的神秘人，情绪克制有张力",
  },
  {
    id: "wuxia_action",
    label: "武侠动作",
    aspect_ratio: "16:9",
    style: "cinematic",
    crew: "wuxia",
    delivery_mode: "reviewed",
    pregen_anchors: true,
    parallel_waves: false,
    request: "15秒竹林武侠对决：青衫剑客与黑衣刀客在细雨竹林中迎面交锋，拔剑格挡火花四溅，收招落叶飘散",
  },
  {
    id: "travel_vlog",
    label: "旅行 Vlog",
    aspect_ratio: "9:16",
    style: "warm",
    crew: "off",
    delivery_mode: "normal",
    pregen_anchors: false,
    parallel_waves: true,
    request: "15秒京都清晨旅行 Vlog：石板小巷晨光、街角抹茶甜品、鸭川河畔微风与微笑回眸，温暖胶片色调",
  },
  {
    id: "science_explainer",
    label: "科普解说",
    aspect_ratio: "16:9",
    style: "futuristic",
    crew: "off",
    delivery_mode: "normal",
    pregen_anchors: false,
    parallel_waves: true,
    request: "15秒硬核科技科普：微距镜头穿梭芯片纳米晶体管阵列，光脉冲高速传输并在全息星图上点亮神经网络",
  },
];

const elements = Object.fromEntries(
  [
    "api-indicator", "api-label", "cleanup-button", "run-list", "run-count", "run-search", "page-title",
    "empty-state", "run-workspace", "run-status", "run-id", "run-title", "run-request",
    "cancel-button", "authorize-button", "resume-button", "contact-sheet-button",
    "export-fcpxml-button", "export-jianying-button", "download-button",
    "back-to-final-button", "stream-badge", "video-player", "anchor-preview-img", "video-placeholder", "preview-kind",
    "meta-ratio", "meta-resolution", "meta-duration", "meta-style", "meta-crew", "updated-time", "stage-label",
    "stage-percent", "progress-bar", "shot-progress", "take-progress", "platforms-value", "strategy-value",
    "review-value", "run-error", "run-warnings", "export-list", "anchor-panel", "anchor-sheet-img",
    "anchor-sheet-open", "save-storyboard-button", "shot-count", "shot-list", "create-dialog", "create-form",
    "preset-options", "ratio-options", "resolution-options", "style-select", "music-select",
    "pregen-anchors-input", "parallel-waves-input", "plan-only-input",
    "platform-options", "form-error", "submit-run", "toast",
    "action-dialog", "action-dialog-form", "action-dialog-title", "action-dialog-message",
    "action-dialog-input-wrap", "action-dialog-input-label", "action-dialog-input",
    "action-dialog-error", "action-dialog-close", "action-dialog-cancel", "action-dialog-confirm",
  ].map((id) => [id, document.getElementById(id)]),
);

const statusLabels = {
  created: "已创建",
  running: "制作中",
  succeeded: "已完成",
  failed: "已失败",
  interrupted: "待继续",
  pending: "等待中",
  success: "已通过",
};

const stageLabels = {
  initialized: "准备工作区",
  storyboard_ready: "分镜已确认",
  planning_ready: "分镜草稿待确认",
  generating: "生成镜头",
  generating_shots: "生成镜头",
  postprocessing: "后期处理",
  delivery_ready: "交付已就绪",
  completed: "制作完成",
};

const platformLabels = {
  youtube: "YouTube",
  tiktok: "TikTok",
  bilibili: "Bilibili",
  instagram_reels: "Instagram Reels",
  instagram_feed: "Instagram Feed",
};

function createElement(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function icon(name) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("aria-hidden", "true");
  const use = document.createElementNS("http://www.w3.org/2000/svg", "use");
  use.setAttribute("href", `#icon-${name}`);
  svg.append(use);
  return svg;
}

async function requestJSON(url, options = {}) {
  const response = await fetch(url, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(body.error || `请求失败 (${response.status})`);
  return body;
}

function formatTime(value) {
  if (!value) return "";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "";
  return new Intl.DateTimeFormat("zh-CN", {
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    hour12: false,
  }).format(date);
}

function openActionDialog({
  title,
  message,
  confirmLabel = "确认",
  danger = false,
  inputLabel = null,
  defaultValue = "",
  validate = null,
}) {
  const dialog = elements["action-dialog"];
  const form = elements["action-dialog-form"];
  const inputWrap = elements["action-dialog-input-wrap"];
  const input = elements["action-dialog-input"];
  const errorEl = elements["action-dialog-error"];
  const confirmBtn = elements["action-dialog-confirm"];

  elements["action-dialog-title"].textContent = title;
  elements["action-dialog-message"].textContent = message;
  confirmBtn.textContent = confirmLabel;
  confirmBtn.className = danger ? "danger-button" : "primary-button";
  errorEl.hidden = true;
  errorEl.textContent = "";

  const wantsInput = Boolean(inputLabel);
  inputWrap.hidden = !wantsInput;
  if (wantsInput) {
    elements["action-dialog-input-label"].textContent = inputLabel;
    input.value = String(defaultValue ?? "");
    input.required = true;
  } else {
    input.required = false;
    input.value = "";
  }

  return new Promise((resolve) => {
    let settled = false;
    const finish = (confirmed, value = null) => {
      if (settled) return;
      settled = true;
      form.removeEventListener("submit", onSubmit);
      elements["action-dialog-cancel"].removeEventListener("click", onCancel);
      elements["action-dialog-close"].removeEventListener("click", onCancel);
      dialog.removeEventListener("cancel", onCancel);
      dialog.removeEventListener("click", onBackdrop);
      if (dialog.open) dialog.close();
      resolve({ confirmed, value });
    };
    const onCancel = (ev) => {
      if (ev) ev.preventDefault();
      finish(false, null);
    };
    const onBackdrop = (ev) => {
      if (ev.target === dialog) finish(false, null);
    };
    const onSubmit = (ev) => {
      ev.preventDefault();
      const raw = wantsInput ? input.value.trim() : null;
      if (wantsInput && validate) {
        const err = validate(raw);
        if (err) {
          errorEl.textContent = err;
          errorEl.hidden = false;
          input.focus();
          return;
        }
      }
      finish(true, raw);
    };
    form.addEventListener("submit", onSubmit);
    elements["action-dialog-cancel"].addEventListener("click", onCancel);
    elements["action-dialog-close"].addEventListener("click", onCancel);
    dialog.addEventListener("cancel", onCancel);
    dialog.addEventListener("click", onBackdrop);
    dialog.showModal();
    window.setTimeout(() => (wantsInput ? input.focus() : confirmBtn.focus()), 0);
  });
}

function showToast(message) {
  elements.toast.textContent = message;
  elements.toast.classList.add("is-visible");
  window.clearTimeout(state.toastTimer);
  state.toastTimer = window.setTimeout(() => elements.toast.classList.remove("is-visible"), 2800);
}

function renderRunList() {
  const query = elements["run-search"].value.trim().toLowerCase();
  const runs = state.runs.filter((run) => `${run.request} ${run.run_id}`.toLowerCase().includes(query));
  elements["run-list"].replaceChildren();
  elements["run-count"].textContent = String(state.runs.length);

  for (const run of runs) {
    const button = createElement("button", `run-item${run.run_id === state.currentRunId ? " is-active" : ""}`);
    button.type = "button";
    button.dataset.runId = run.run_id;
    const dot = createElement("span", `status-dot ${run.active ? "running" : run.status}`);
    const copy = createElement("span", "run-item-copy");
    copy.append(
      createElement("strong", "", run.request || "未命名任务"),
      createElement("span", "tabular", formatTime(run.updated_at)),
    );
    button.append(dot, copy, icon("arrow"));
    button.addEventListener("click", () => selectRun(run.run_id));
    elements["run-list"].append(button);
  }
}

function stageProgress(run) {
  if (run.status === "succeeded") return 100;
  if (run.stage === "planning_ready") return 22;
  const total = run.progress.total;
  const complete = run.progress.completed;
  if (total > 0) return Math.min(90, 20 + Math.round((complete / total) * 65));
  return run.stage === "storyboard_ready" ? 18 : run.active ? 8 : 0;
}

function setVideo(url, label, poster = "", { anchorOnlyUrl = null } = {}) {
  const currentSource = elements["video-player"].getAttribute("src");
  if (url) {
    if (currentSource !== url) {
      elements["video-player"].src = url;
      elements["video-player"].poster = poster || "";
      elements["video-player"].load();
    }
    elements["video-player"].hidden = false;
    elements["anchor-preview-img"].hidden = true;
    elements["video-placeholder"].hidden = true;
    elements["preview-kind"].textContent = label;
  } else if (anchorOnlyUrl) {
    elements["video-player"].removeAttribute("src");
    elements["video-player"].removeAttribute("poster");
    elements["video-player"].hidden = true;
    elements["anchor-preview-img"].src = anchorOnlyUrl;
    elements["anchor-preview-img"].hidden = false;
    elements["video-placeholder"].hidden = true;
    elements["preview-kind"].textContent = label;
  } else {
    elements["video-player"].removeAttribute("src");
    elements["video-player"].removeAttribute("poster");
    elements["video-player"].hidden = true;
    elements["anchor-preview-img"].hidden = true;
    elements["video-placeholder"].hidden = false;
    elements["preview-kind"].textContent = "等待素材";
  }
  const showingSubView = Boolean(state.selectedShotId && state.currentRun?.assets?.final_url);
  elements["back-to-final-button"].hidden = !showingSubView;
}

function selectShot(shot) {
  if (!shot.video_url && !shot.anchor_url) return;
  state.selectedShotId = shot.shot_id;
  state.selectedTakeUrl = shot.video_url || null;
  if (shot.video_url) {
    setVideo(
      shot.video_url,
      `镜头 ${String(shot.shot_id).padStart(2, "0")}`,
      shot.poster_url || shot.anchor_url || "",
    );
  } else {
    setVideo(
      null,
      `镜头 ${String(shot.shot_id).padStart(2, "0")} · 预生成锚图`,
      "",
      { anchorOnlyUrl: shot.anchor_url },
    );
  }
  renderShots(state.currentRun.shots);
}

function backToFinal() {
  if (!state.currentRun) return;
  state.selectedShotId = null;
  state.selectedTakeUrl = null;
  renderRun(state.currentRun);
}

function closeRunStream() {
  if (state.eventSource) {
    state.eventSource.close();
    state.eventSource = null;
    state.streamedRunId = null;
  }
  if (elements["stream-badge"]) elements["stream-badge"].hidden = true;
}

function connectRunStream(runId) {
  if (typeof window.EventSource !== "function" || !runId) return;
  if (state.streamedRunId === runId && state.eventSource) return;
  closeRunStream();
  const source = new EventSource(`/api/runs/${encodeURIComponent(runId)}/events`);
  state.eventSource = source;
  state.streamedRunId = runId;
  if (elements["stream-badge"]) elements["stream-badge"].hidden = false;
  source.addEventListener("run", (event) => {
    try {
      const updated = JSON.parse(event.data);
      if (updated.run_id !== state.currentRunId) return;
      renderRun(updated);
      const match = state.runs.find((item) => item.run_id === updated.run_id);
      if (match) Object.assign(match, updated);
      renderRunList();
      if (!updated.active && ["succeeded", "failed", "interrupted"].includes(updated.status)) {
        closeRunStream();
      }
    } catch {
      // Ignore malformed frame and rely on polling fallback
    }
  });
  source.onerror = () => {
    closeRunStream();
  };
}

async function redoFromShot(shotId) {
  if (!state.currentRunId) return;
  try {
    const created = await requestJSON(
      `/api/runs/${encodeURIComponent(state.currentRunId)}/shots/${encodeURIComponent(shotId)}/redo`,
      { method: "POST", body: JSON.stringify({}) },
    );
    showToast(`已从第 ${shotId} 镜创建新重拍轮次`);
    await loadRuns({ keepSelection: false });
    await selectRun(created.run_id);
  } catch (error) {
    showToast(error.message);
  }
}

function renderShots(shots) {
  const activeEl = document.activeElement;
  if (activeEl && elements["shot-list"].contains(activeEl) && activeEl.classList.contains("shot-draft-input")) {
    return;
  }
  elements["shot-list"].replaceChildren();
  elements["shot-count"].textContent = `${shots.length} 个镜头`;
  const run = state.currentRun;
  const canRedo = Boolean(run && !run.active && !run.can_edit_storyboard && run.options.delivery_mode !== "preview");
  const canEdit = Boolean(run && run.can_edit_storyboard);
  if (state.draftRunId !== run?.run_id) {
    state.draftRunId = run?.run_id || null;
    state.draftEdits = {};
  }

  for (const shot of shots) {
    const wrapper = createElement("div", "shot-item-wrap");
    const button = createElement(
      "button",
      `shot-item${shot.shot_id === state.selectedShotId ? " is-selected" : ""}`,
    );
    button.type = "button";
    button.disabled = !shot.video_url && !shot.anchor_url;

    const thumb = createElement("span", "shot-thumb tabular", String(shot.shot_id).padStart(2, "0"));
    const previewImg = shot.poster_url || shot.anchor_url;
    if (previewImg) {
      const image = document.createElement("img");
      image.src = previewImg;
      image.alt = `镜头 ${shot.shot_id}`;
      image.loading = "lazy";
      thumb.replaceChildren(image);
    }
    if (shot.status === "success") {
      const mark = createElement("span", "shot-state-mark");
      mark.append(icon("check"));
      thumb.append(mark);
    }

    const copy = createElement("span", "shot-item-copy");
    const meta = createElement("span", "shot-item-meta");
    const takeCount = shot.take_history?.length || 0;
    meta.append(
      createElement("span", "", `Shot ${String(shot.shot_id).padStart(2, "0")}${takeCount > 1 ? ` · ${takeCount} takes` : ""}`),
      createElement("span", "tabular", shot.duration ? `${shot.duration}s` : statusLabels[shot.status] || shot.status),
    );
    const statusSummary = shot.status === "success" && shot.semantic_accepted !== true
      ? `${shot.review_warnings?.length ? "已生成·有审查警告" : "已生成·内容待验收"} · 技术 ${shot.technical_quality_score || 0} 分`
      : `${statusLabels[shot.status] || shot.status} · ${shot.quality_score || 0} 分`;
    const latestRejection = (shot.rejection_evidence || []).slice(-1)[0];
    const rejectionReason = latestRejection?.reason || latestRejection?.summary || "";
    const detailText = shot.errors?.length
      ? `${statusSummary} · ${shot.errors[shot.errors.length - 1]}`
      : rejectionReason && shot.status !== "success"
        ? `${statusSummary} · ${rejectionReason}`
        : statusSummary;
    copy.append(
      meta,
      createElement("strong", "", shot.scene_description || shot.primary_action || "等待分镜内容"),
      createElement("span", shot.status === "failed" ? "shot-rejection-note" : "", detailText),
    );
    button.append(thumb, copy);
    if (shot.video_url || shot.anchor_url) button.addEventListener("click", () => selectShot(shot));
    wrapper.append(button);

    if (canEdit && Number.isInteger(Number(shot.shot_id))) {
      const sid = String(shot.shot_id);
      const draft = state.draftEdits[sid] || {};
      const editor = createElement("div", "shot-draft-editor");
      if (shot.has_action_contract) {
        editor.append(
          createElement(
            "span",
            "shot-contract-badge",
            "结构化动作合约镜头 · 仅编辑以下可生效字段",
          ),
        );
      }
      const fields = shot.has_action_contract
        ? [
            ["visual_description", "视觉与光影补充（生效于视频生成）", shot.visual_description || "", 2],
            ["subtitle_text", "旁白 / 字幕（选填）", shot.subtitle_text || "", 1],
          ]
        : [
            ["scene_description", "画面描述", shot.scene_description || "", 2],
            ["prompt_en", "英文生成 Prompt", shot.prompt_en || "", 2],
            ["subtitle_text", "旁白 / 字幕（选填）", shot.subtitle_text || "", 1],
          ];
      for (const [key, labelText, initialValue, rows] of fields) {
        const fieldWrap = createElement("label", "shot-draft-field");
        fieldWrap.append(createElement("span", "", labelText));
        const input = document.createElement("textarea");
        input.className = "shot-draft-input";
        input.rows = rows;
        input.value = draft[key] ?? initialValue;
        input.addEventListener("input", () => {
          state.draftEdits[sid] = { ...(state.draftEdits[sid] || {}), [key]: input.value };
        });
        fieldWrap.append(input);
        editor.append(fieldWrap);
      }
      wrapper.append(editor);
    }

    const actionsRow = createElement("div", "shot-actions-row");
    if (shot.previs_url) {
      const isCurrentPrevis = state.selectedShotId === shot.shot_id && state.selectedTakeUrl === shot.previs_url;
      const previsBtn = createElement(
        "button",
        `shot-take-pill${isCurrentPrevis ? " is-active" : ""}`,
        "预演",
      );
      previsBtn.type = "button";
      previsBtn.title = `预览第 ${shot.shot_id} 镜续拍动态预演`;
      previsBtn.addEventListener("click", () => {
        state.selectedShotId = shot.shot_id;
        state.selectedTakeUrl = shot.previs_url;
        setVideo(
          shot.previs_url,
          `镜头 ${String(shot.shot_id).padStart(2, "0")} · 续拍预演`,
          shot.poster_url || shot.anchor_url || "",
        );
        renderShots(state.currentRun.shots);
      });
      actionsRow.append(previsBtn);
    }
    const playableTakes = (shot.take_history || []).filter((t) => t.video_url);
    if (playableTakes.length > 1) {
      playableTakes.forEach((take, idx) => {
        const isCurrentTake = state.selectedShotId === shot.shot_id && state.selectedTakeUrl === take.video_url;
        const takeBtn = createElement(
          "button",
          `shot-take-pill${isCurrentTake ? " is-active" : ""}`,
          `T${idx + 1}${take.disposition === "accepted" ? " ✓" : ""}`,
        );
        takeBtn.type = "button";
        takeBtn.title = `预览 Take ${idx + 1} (${take.disposition || "recorded"}, ${take.quality_score || 0}分)`;
        takeBtn.addEventListener("click", () => {
          state.selectedShotId = shot.shot_id;
          state.selectedTakeUrl = take.video_url;
          setVideo(
            take.video_url,
            `镜头 ${String(shot.shot_id).padStart(2, "0")} · Take ${idx + 1}`,
            shot.poster_url || shot.anchor_url || "",
          );
          renderShots(state.currentRun.shots);
        });
        actionsRow.append(takeBtn);
      });
    }
    if (canRedo && Number.isInteger(Number(shot.shot_id))) {
      const redoBtn = createElement("button", "shot-redo-btn", "从本镜重拍");
      redoBtn.type = "button";
      redoBtn.title = `保留此前已验收镜头，从第 ${shot.shot_id} 镜新建重拍轮次`;
      redoBtn.addEventListener("click", () => redoFromShot(shot.shot_id));
      actionsRow.append(redoBtn);
    }
    if (actionsRow.childElementCount > 0) {
      wrapper.append(actionsRow);
    }

    elements["shot-list"].append(wrapper);
  }
}

function renderExports(exports) {
  elements["export-list"].replaceChildren();
  for (const [platform, url] of Object.entries(exports)) {
    const link = createElement("a", "export-link");
    link.href = url;
    link.download = "";
    link.append(createElement("span", "", platformLabels[platform] || platform), icon("download"));
    elements["export-list"].append(link);
  }
}

function renderRun(run) {
  const preview = run.options.delivery_mode === "preview";
  const normal = run.options.delivery_mode === "normal";
  const warnings = run.review_warnings || [];
  state.currentRun = run;
  elements["empty-state"].hidden = true;
  elements["run-workspace"].hidden = false;
  elements["page-title"].textContent = run.title || "制作详情";
  elements["run-status"].textContent = run.active ? "制作中" : run.status === "succeeded" && warnings.length ? "成片完成·有审查警告" : preview && run.status === "succeeded" ? "预览完成·内容待验收" : statusLabels[run.status] || run.status;
  elements["run-status"].className = `status-badge ${run.active ? "running" : run.status}`;
  elements["run-id"].textContent = run.run_id;
  elements["run-title"].textContent = run.title || run.request || "未命名任务";
  elements["run-request"].textContent = run.request;

  elements["cancel-button"].hidden = !run.can_cancel;
  elements["authorize-button"].hidden = !run.can_authorize;
  elements["save-storyboard-button"].hidden = !run.can_edit_storyboard;
  elements["resume-button"].hidden = !run.can_resume;
  elements["contact-sheet-button"].hidden = !run.assets.contact_sheet_url;
  elements["contact-sheet-button"].href = run.assets.contact_sheet_url || "#";
  elements["export-fcpxml-button"].hidden = !run.assets.fcpxml_url;
  elements["export-fcpxml-button"].href = run.assets.fcpxml_url || "#";
  elements["export-jianying-button"].hidden = !run.assets.jianying_url;
  elements["export-jianying-button"].href = run.assets.jianying_url || "#";
  elements["download-button"].hidden = !run.assets.final_url;
  elements["download-button"].href = run.assets.final_url || "#";
  elements["download-button"].setAttribute("download", `${run.title || run.run_id}${preview ? "-预览片" : ""}.mp4`);

  if (run.active) connectRunStream(run.run_id);
  else if (state.streamedRunId === run.run_id) closeRunStream();

  const defaultShot = run.shots.find((shot) => shot.video_url);
  const firstAnchorShot = run.shots.find((shot) => shot.anchor_url);
  if (!state.selectedShotId || !run.shots.some((shot) => shot.shot_id === state.selectedShotId)) {
    state.selectedShotId = null;
    state.selectedTakeUrl = null;
    if (run.assets.final_url || defaultShot?.video_url) {
      setVideo(
        run.assets.final_url || defaultShot?.video_url,
        run.assets.final_url ? (preview ? "预览成片·内容待验收" : "最终成片") : "最新镜头",
        run.assets.poster_url || firstAnchorShot?.anchor_url || "",
      );
    } else if (firstAnchorShot?.anchor_url) {
      setVideo(null, "预生成关键帧锚图", "", { anchorOnlyUrl: firstAnchorShot.anchor_url });
    } else {
      setVideo(null, "等待素材");
    }
  }

  elements["meta-ratio"].textContent = run.options.aspect_ratio;
  elements["meta-resolution"].textContent = run.options.resolution;
  elements["meta-duration"].textContent = run.total_duration ? `${run.total_duration}s` : "-";
  elements["meta-style"].textContent = run.options.style;
  const crewLabels = {auto: "自动选派", action: "动作指导", wuxia: "动作指导与武术指导", off: "未启用"};
  const selection = crewLabels[run.options.crew] || "无岗位记录";
  elements["meta-crew"].textContent = run.options.crew === "auto" && run.assigned_crew
    ? `${selection} · ${crewLabels[run.assigned_crew] || run.assigned_crew}`
    : selection;
  elements["updated-time"].textContent = formatTime(run.updated_at);
  elements["stage-label"].textContent = stageLabels[run.stage] || run.stage;

  const percent = stageProgress(run);
  elements["stage-percent"].textContent = `${percent}%`;
  elements["progress-bar"].style.width = `${percent}%`;
  elements["shot-progress"].textContent = `${run.progress.completed} / ${run.progress.total}`;
  const est = run.budget.estimated ? ` · 预计 ${run.budget.estimated}` : "";
  elements["take-progress"].textContent = `${run.budget.used} / ${run.budget.limit ?? "-"}${est}`;
  elements["platforms-value"].textContent = run.options.platforms.map((item) => platformLabels[item] || item).join(", ") || "-";
  const policyText = run.options.take_policy === "single_pass" ? "单次直出" : "优先完成";
  const anchorText = run.options.pregen_anchors ? "前置锚图" : "直出视频";
  const waveText = run.options.parallel_waves === false ? "严格串行" : "波次并行";
  elements["strategy-value"].textContent = `${policyText} · ${anchorText} · ${waveText}`;
  elements["review-value"].textContent = preview ? "内容待验收（预览模式）" : normal ? "正常模式 · 一般问题带警告继续" : "严格模式 · 发现问题即停止";
  elements["run-warnings"].hidden = !warnings.length;
  elements["run-warnings"].querySelector("ul").replaceChildren(...warnings.map((w) => createElement("li", "", w)));

  const hasSheet = Boolean(run.assets.contact_sheet_url);
  elements["anchor-panel"].hidden = !hasSheet;
  if (hasSheet) {
    elements["anchor-sheet-img"].src = run.assets.contact_sheet_url;
    elements["anchor-sheet-open"].href = run.assets.contact_sheet_url;
  }

  elements["run-error"].hidden = !run.error;
  elements["run-error"].querySelector("p").textContent = run.error || "";
  renderExports(run.assets.exports);
  renderShots(run.shots);
}

async function loadRuns({ keepSelection = true } = {}) {
  const payload = await requestJSON("/api/runs");
  state.runs = payload.runs;
  if (!keepSelection || !state.currentRunId) state.currentRunId = state.runs[0]?.run_id || "";
  renderRunList();
  if (state.currentRunId) await loadRun(state.currentRunId);
  else {
    elements["empty-state"].hidden = false;
    elements["run-workspace"].hidden = true;
  }
}

async function loadRun(runId) {
  const run = await requestJSON(`/api/runs/${encodeURIComponent(runId)}`);
  renderRun(run);
  const match = state.runs.find((item) => item.run_id === runId);
  if (match) Object.assign(match, run);
  renderRunList();
}

async function selectRun(runId) {
  state.currentRunId = runId;
  state.selectedShotId = null;
  window.location.hash = runId;
  renderRunList();
  try {
    await loadRun(runId);
  } catch (error) {
    showToast(error.message);
  }
}

function addSegmentedOptions(container, name, values, selected) {
  container.replaceChildren();
  for (const value of values) {
    const label = createElement("label", "segmented-option");
    const input = document.createElement("input");
    input.type = "radio";
    input.name = name;
    input.value = value;
    input.checked = value === selected;
    label.append(input, createElement("span", "", value));
    container.append(label);
  }
}

function applyGenrePreset(preset) {
  const formEl = elements["create-form"];
  if (!formEl) return;
  formEl.elements.request.value = preset.request;
  const ratioRadio = formEl.querySelector(`input[name="aspect_ratio"][value="${preset.aspect_ratio}"]`);
  if (ratioRadio) ratioRadio.checked = true;
  if (formEl.elements.style) formEl.elements.style.value = preset.style;
  if (formEl.elements.crew) formEl.elements.crew.value = preset.crew;
  if (formEl.elements.delivery_mode) formEl.elements.delivery_mode.value = preset.delivery_mode;
  if (elements["pregen-anchors-input"]) elements["pregen-anchors-input"].checked = Boolean(preset.pregen_anchors);
  if (elements["parallel-waves-input"]) elements["parallel-waves-input"].checked = Boolean(preset.parallel_waves);
  for (const btn of elements["preset-options"].querySelectorAll(".preset-chip")) {
    btn.classList.toggle("is-selected", btn.dataset.presetId === preset.id);
  }
  showToast(`已套用「${preset.label}」模板`);
}

function renderFormOptions(config) {
  if (elements["preset-options"]) {
    elements["preset-options"].replaceChildren();
    for (const preset of GENRE_PRESETS) {
      const chip = createElement("button", "preset-chip", preset.label);
      chip.type = "button";
      chip.dataset.presetId = preset.id;
      chip.addEventListener("click", () => applyGenrePreset(preset));
      elements["preset-options"].append(chip);
    }
  }
  addSegmentedOptions(elements["ratio-options"], "aspect_ratio", config.aspect_ratios, "16:9");
  addSegmentedOptions(elements["resolution-options"], "resolution", config.resolutions, "480p");

  elements["style-select"].replaceChildren();
  for (const style of config.styles) {
    const option = document.createElement("option");
    option.value = style;
    option.textContent = style;
    elements["style-select"].append(option);
  }

  const defaultMusicOption = elements["music-select"].querySelector('option[value=""]');
  elements["music-select"].replaceChildren();
  if (defaultMusicOption) {
    elements["music-select"].append(defaultMusicOption);
  }
  for (const music of config.music) {
    const option = document.createElement("option");
    option.value = music.value;
    option.textContent = music.label;
    elements["music-select"].append(option);
  }

  elements["platform-options"].replaceChildren();
  for (const platform of config.platforms) {
    const label = createElement("label", "check-option");
    const input = document.createElement("input");
    input.type = "checkbox";
    input.name = "platforms";
    input.value = platform;
    input.checked = ["youtube", "tiktok"].includes(platform);
    label.append(input, createElement("span", "", platformLabels[platform] || platform));
    elements["platform-options"].append(label);
  }
  if (elements["pregen-anchors-input"]) {
    elements["pregen-anchors-input"].checked = Boolean(config.anchor_pregen_enabled);
  }
  if (elements["parallel-waves-input"]) {
    elements["parallel-waves-input"].checked = config.parallel_wave_execution !== false;
  }
}

function openCreateDialog() {
  elements["form-error"].hidden = true;
  elements["create-dialog"].showModal();
  window.setTimeout(() => elements["create-form"].elements.request.focus(), 0);
}

function closeCreateDialog() {
  elements["create-dialog"].close();
}

async function submitCreate(event) {
  event.preventDefault();
  const form = new FormData(elements["create-form"]);
  const payload = {
    request: form.get("request"),
    aspect_ratio: form.get("aspect_ratio"),
    resolution: form.get("resolution"),
    style: form.get("style"),
    crew: form.get("crew"),
    music: form.get("music"),
    paid_take_budget: form.get("paid_take_budget"),
    delivery_mode: form.get("delivery_mode"),
    motion_control: form.get("motion_control"),
    take_policy: form.get("take_policy"),
    pregen_anchors: form.get("pregen_anchors") === "1",
    parallel_waves: form.get("parallel_waves") === "1",
    plan_only: form.get("plan_only") === "1",
    platforms: form.getAll("platforms"),
  };

  elements["submit-run"].disabled = true;
  elements["submit-run"].style.opacity = "0.6";
  elements["form-error"].hidden = true;
  try {
    const run = await requestJSON("/api/runs", { method: "POST", body: JSON.stringify(payload) });
    closeCreateDialog();
    elements["create-form"].reset();
    renderFormOptions(state.config);
    await loadRuns({ keepSelection: true });
    await selectRun(run.run_id);
    showToast(payload.plan_only ? "已启动分镜草稿规划（不扣视频费）" : "任务已开始");
  } catch (error) {
    elements["form-error"].textContent = error.message;
    elements["form-error"].hidden = false;
  } finally {
    elements["submit-run"].disabled = false;
    elements["submit-run"].style.opacity = "";
  }
}

async function resumeCurrentRun() {
  if (!state.currentRunId) return;
  elements["resume-button"].disabled = true;
  try {
    await requestJSON(`/api/runs/${encodeURIComponent(state.currentRunId)}/resume`, { method: "POST" });
    await loadRun(state.currentRunId);
    showToast("任务已继续");
  } catch (error) {
    showToast(error.message);
  } finally {
    elements["resume-button"].disabled = false;
  }
}

async function refresh() {
  try {
    await loadRuns({ keepSelection: true });
  } catch (error) {
    showToast(error.message);
  }
}

async function init() {
  try {
    state.config = await requestJSON("/api/config");
    elements["api-indicator"].classList.toggle("ready", Boolean(state.config.api_ready));
    elements["api-label"].textContent = state.config.api_ready ? "生成服务已就绪" : "尚未配置 API Key";
    renderFormOptions(state.config);
    await loadRuns({ keepSelection: Boolean(state.currentRunId) });
  } catch (error) {
    showToast(error.message);
  }

  let pollTick = 0;
  window.setInterval(() => {
    if (document.hidden) return;
    pollTick += 1;
    const sseOpen = Boolean(
      state.eventSource
      && state.eventSource.readyState === window.EventSource.OPEN
      && state.streamedRunId === state.currentRunId,
    );
    const hasActiveRun = Boolean(state.currentRun?.active || state.runs.some((r) => r.active));
    // SSE 已实时推送当前任务时不再每 3 秒重复拉取详情接口
    if (state.currentRunId && !sseOpen && (hasActiveRun || pollTick % 3 === 0)) {
      loadRun(state.currentRunId).catch(() => {});
    }
    if ((hasActiveRun && !sseOpen) || pollTick % 3 === 0) {
      requestJSON("/api/runs")
        .then((payload) => {
          state.runs = payload.runs;
          renderRunList();
        })
        .catch(() => {});
    }
  }, 3000);
}

async function runCleanup() {
  elements["cleanup-button"].disabled = true;
  try {
    const preview = await requestJSON("/api/maintenance/cleanup", {
      method: "POST",
      body: JSON.stringify({ keep_latest: 20, older_than_days: 0, failed_only: true, dry_run: true }),
    });
    const count = preview.removed?.length || 0;
    if (!count) {
      showToast(
        preview.skipped_protected
          ? `没有可清理的空失败任务（已自动保护 ${preview.skipped_protected} 个含付费素材或待确认草稿的工作区）`
          : "没有可清理的旧失败工作区",
      );
      return;
    }
    const mb = (preview.reclaimed_bytes / (1024 * 1024)).toFixed(1);
    const { confirmed } = await openActionDialog({
      title: "清理旧失败工作区",
      message: `将清理 ${count} 个旧的未完成/失败工作区，预计释放 ${mb} MB。\n运行中的任务会被自动跳过，已完成任务不会受影响。`,
      confirmLabel: "确认清理",
      danger: true,
    });
    if (!confirmed) return;
    const applied = await requestJSON("/api/maintenance/cleanup", {
      method: "POST",
      body: JSON.stringify({ keep_latest: 20, older_than_days: 0, failed_only: true, dry_run: false }),
    });
    showToast(`已清理 ${applied.removed.length} 个工作区，释放 ${(applied.reclaimed_bytes / (1024 * 1024)).toFixed(1)} MB`);
    await loadRuns({ keepSelection: true });
  } catch (error) {
    showToast(error.message);
  } finally {
    elements["cleanup-button"].disabled = false;
  }
}

async function cancelCurrentRun() {
  if (!state.currentRunId) return;
  const { confirmed } = await openActionDialog({
    title: "停止当前任务",
    message: "确认立即停止当前正在运行的任务？\n已完成的镜头成果与账本记录会被保留，稍后可继续恢复。",
    confirmLabel: "确认停止",
    danger: true,
  });
  if (!confirmed) return;
  elements["cancel-button"].disabled = true;
  try {
    const updated = await requestJSON(
      `/api/runs/${encodeURIComponent(state.currentRunId)}/cancel`,
      { method: "POST" },
    );
    renderRun(updated);
    showToast("已请求停止任务");
  } catch (error) {
    showToast(error.message);
  } finally {
    elements["cancel-button"].disabled = false;
  }
}

async function saveStoryboardDraft() {
  if (!state.currentRunId || !state.currentRun) return false;
  const patches = Object.entries(state.draftEdits).map(([shotId, fields]) => ({
    shot_id: Number(shotId),
    ...fields,
  }));
  if (!patches.length) {
    showToast("当前分镜草稿没有未保存的修改");
    return true;
  }
  elements["save-storyboard-button"].disabled = true;
  try {
    const updated = await requestJSON(
      `/api/runs/${encodeURIComponent(state.currentRunId)}/storyboard`,
      { method: "PATCH", body: JSON.stringify({ shots: patches }) },
    );
    state.draftEdits = {};
    renderRun(updated);
    showToast("分镜草稿修改已保存");
    return true;
  } catch (error) {
    showToast(`保存分镜失败：${error.message}`);
    return false;
  } finally {
    elements["save-storyboard-button"].disabled = false;
  }
}

async function authorizeCurrentRun() {
  if (!state.currentRunId || !state.currentRun) return;
  if (Object.keys(state.draftEdits).length > 0) {
    const saved = await saveStoryboardDraft();
    if (!saved) return;
  }
  const shotCount = state.currentRun.shots?.length || 1;
  const defaultBudget = Math.max(1, shotCount);
  const { confirmed, value } = await openActionDialog({
    title: "授权并启动视频生成",
    message: `共 ${shotCount} 个镜头，确认授权后将按当前冻结分镜调用付费视频服务。`,
    confirmLabel: "确认授权并生成",
    inputLabel: "本次允许的最大付费 Take 上限",
    defaultValue: String(defaultBudget),
    validate: (raw) => {
      const parsed = Number.parseInt(raw, 10);
      if (!Number.isInteger(parsed) || parsed <= 0 || String(parsed) !== raw) {
        return "付费 Take 上限必须为正整数";
      }
      return null;
    },
  });
  if (!confirmed || value === null) return;
  const parsed = Number.parseInt(value, 10);
  elements["authorize-button"].disabled = true;
  try {
    const updated = await requestJSON(
      `/api/runs/${encodeURIComponent(state.currentRunId)}/authorize`,
      { method: "POST", body: JSON.stringify({ paid_take_budget: parsed }) },
    );
    renderRun(updated);
    showToast(`已授权 ${parsed} 次 Take 预算，开始视频生成`);
  } catch (error) {
    showToast(error.message);
  } finally {
    elements["authorize-button"].disabled = false;
  }
}

document.getElementById("new-run-button").addEventListener("click", openCreateDialog);
document.getElementById("compact-new-button").addEventListener("click", openCreateDialog);
document.getElementById("empty-new-button").addEventListener("click", openCreateDialog);
document.getElementById("close-dialog").addEventListener("click", closeCreateDialog);
document.getElementById("cancel-dialog").addEventListener("click", closeCreateDialog);
document.getElementById("refresh-button").addEventListener("click", refresh);
elements["back-to-final-button"].addEventListener("click", backToFinal);
elements["cleanup-button"].addEventListener("click", runCleanup);
elements["cancel-button"].addEventListener("click", cancelCurrentRun);
elements["authorize-button"].addEventListener("click", authorizeCurrentRun);
elements["save-storyboard-button"].addEventListener("click", saveStoryboardDraft);
elements["resume-button"].addEventListener("click", resumeCurrentRun);
elements["run-search"].addEventListener("input", renderRunList);
elements["create-form"].addEventListener("submit", submitCreate);
elements["create-dialog"].addEventListener("click", (event) => {
  if (event.target === elements["create-dialog"]) closeCreateDialog();
});
window.addEventListener("hashchange", () => {
  const runId = window.location.hash.slice(1);
  if (runId && runId !== state.currentRunId) selectRun(runId);
});

init();
