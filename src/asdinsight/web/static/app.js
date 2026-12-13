(() => {
  const STORAGE_PROFILE_KEY = "asdinsight_workspace_profile_v1";
  const STORAGE_AUDIT_KEY = "asdinsight_session_audit_v1";
  const GAUGE_CIRCUMFERENCE = 2 * Math.PI * 48; // 301.59

  const entryGateView = document.getElementById("entryGateView");
  const workspaceShell = document.getElementById("workspaceShell");
  const healthPill = document.getElementById("modelStatusPill");
  const navTabs = document.querySelectorAll(".nav-tab");
  const views = document.querySelectorAll(".view-section");
  const studioTabs = document.querySelectorAll(".tab-btn");
  const studioPanels = document.querySelectorAll(".tab-panel");

  const videoForm = document.getElementById("videoForm");
  const skeletonForm = document.getElementById("skeletonForm");
  const videoInput = document.getElementById("videoFileInput");
  const videoLabel = document.getElementById("videoFileLabel");
  const videoPreviewMeta = document.getElementById("videoPreviewMeta");
  const dropzone = document.getElementById("dropzone");
  const errorBox = document.getElementById("errorBox");
  const resultsSection = document.getElementById("resultsSection");

  function esc(val) {
    return String(val ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;")
      .replaceAll("'", "&#39;");
  }

  function loadProfile() {
    try {
      const raw = window.localStorage.getItem(STORAGE_PROFILE_KEY);
      return raw ? JSON.parse(raw) : null;
    } catch {
      return null;
    }
  }

  function saveProfile(profile) {
    try {
      window.localStorage.setItem(STORAGE_PROFILE_KEY, JSON.stringify(profile));
    } catch {
      // Ignore storage quota restrictions silently
    }
  }

  function loadAuditLog() {
    try {
      const raw = window.localStorage.getItem(STORAGE_AUDIT_KEY);
      const parsed = raw ? JSON.parse(raw) : [];
      return Array.isArray(parsed) ? parsed : [];
    } catch {
      return [];
    }
  }

  function appendAuditEntry(entry) {
    const items = loadAuditLog();
    items.unshift(entry);
    try {
      window.localStorage.setItem(STORAGE_AUDIT_KEY, JSON.stringify(items.slice(0, 20)));
    } catch {
      // Ignore storage quota errors
    }
    renderAuditLog();
  }

  function computeInitials(name) {
    const parts = (name || "Guest").trim().split(/\s+/).filter(Boolean);
    if (parts.length === 0) return "GD";
    if (parts.length === 1) return parts[0].slice(0, 2).toUpperCase();
    return (parts[0][0] + parts[parts.length - 1][0]).toUpperCase();
  }

  function applyProfileToUI(profile) {
    if (!profile) {
      entryGateView.hidden = false;
      workspaceShell.hidden = true;
      return;
    }
    entryGateView.hidden = true;
    workspaceShell.hidden = false;

    document.getElementById("userDisplayName").textContent = profile.name || "Guest Demo";
    document.getElementById("userDisplayRole").textContent = profile.role || "Pediatric Researcher";
    document.getElementById("userInitials").textContent = computeInitials(profile.name);

    document.getElementById("profNameInput").value = profile.name || "";
    document.getElementById("profRoleInput").value = profile.role || "Pediatric Researcher";
    document.getElementById("profOrgInput").value = profile.organization || "";
    document.getElementById("profExportFmt").value = profile.exportFormat || "pdf";
    document.getElementById("profCompactMeters").checked = Boolean(profile.expandExploratory);

    highlightPreferredExport(profile.exportFormat || "pdf");
  }

  function highlightPreferredExport(fmt) {
    const map = {
      pdf: "downloadPdfBtn",
      html: "downloadHtmlBtn",
      json: "downloadJsonBtn",
    };
    Object.entries(map).forEach(([key, id]) => {
      const el = document.getElementById(id);
      if (!el) return;
      el.className = key === fmt ? "btn-primary" : "btn-secondary";
    });
  }

  function switchView(viewId) {
    navTabs.forEach((t) => {
      t.classList.toggle("active", t.dataset.view === viewId);
    });
    views.forEach((v) => {
      const match = v.id === viewId;
      v.classList.toggle("active", match);
      v.hidden = !match;
    });
  }

  navTabs.forEach((tab) => {
    tab.addEventListener("click", () => switchView(tab.dataset.view));
  });

  document.getElementById("signInForm").addEventListener("submit", (e) => {
    e.preventDefault();
    const profile = {
      name: document.getElementById("loginNameInput").value.trim() || "Research User",
      role: document.getElementById("loginRoleInput").value,
      organization: document.getElementById("loginOrgInput").value.trim(),
      exportFormat: "pdf",
      expandExploratory: true,
      mode: "named",
    };
    saveProfile(profile);
    applyProfileToUI(profile);
    switchView("workbenchView");
    refreshHealth();
  });

  document.getElementById("guestDemoBtn").addEventListener("click", () => {
    const profile = {
      name: "Guest Demo",
      role: "Pediatric Researcher",
      organization: "Local Evaluation Session",
      exportFormat: "pdf",
      expandExploratory: true,
      mode: "guest",
    };
    saveProfile(profile);
    applyProfileToUI(profile);
    switchView("workbenchView");
    refreshHealth();
  });

  document.getElementById("signOutBtn").addEventListener("click", () => {
    try {
      window.localStorage.removeItem(STORAGE_PROFILE_KEY);
    } catch {
      // ignore
    }
    applyProfileToUI(null);
  });

  document.getElementById("profileForm").addEventListener("submit", (e) => {
    e.preventDefault();
    const existing = loadProfile() || {};
    const updated = {
      ...existing,
      name: document.getElementById("profNameInput").value.trim() || "Research User",
      role: document.getElementById("profRoleInput").value,
      organization: document.getElementById("profOrgInput").value.trim(),
      exportFormat: document.getElementById("profExportFmt").value,
      expandExploratory: document.getElementById("profCompactMeters").checked,
    };
    saveProfile(updated);
    applyProfileToUI(updated);
    const saved = document.getElementById("profileSavedMsg");
    saved.hidden = false;
    window.setTimeout(() => { saved.hidden = true; }, 2200);
  });

  document.getElementById("clearLocalDataBtn").addEventListener("click", () => {
    try {
      window.localStorage.removeItem(STORAGE_AUDIT_KEY);
    } catch {
      // ignore
    }
    renderAuditLog();
  });

  function renderAuditLog() {
    const container = document.getElementById("sessionAuditContainer");
    const items = loadAuditLog();
    if (!items.length) {
      container.innerHTML = "<p class='muted'>No analyses run yet in this browser session.</p>";
      return;
    }
    container.innerHTML = items.map((it) => `
      <div class="audit-item">
        <div class="audit-top">
          <span>${esc(it.analysis_id)} (${esc(it.input_type)})</span>
          <span class="verified-text">${it.raw_media_deleted ? "Raw Media Deleted: Verified" : "In-Memory"}</span>
        </div>
        <div class="muted">Tier: ${esc(it.tier)} | UTC: ${esc(it.created_at_utc)}</div>
      </div>
    `).join("");
  }

  async function refreshHealth() {
    try {
      const resp = await fetch("/api/v1/health");
      if (!resp.ok) throw new Error("Health check failed");
      const data = await resp.json();
      if (data.model_loaded) {
        healthPill.textContent = `Model Active (${data.model_version || "loaded"})`;
        healthPill.className = "pill pill-ok";
      } else {
        healthPill.textContent = "Indicators-Only Mode (No Model)";
        healthPill.className = "pill pill-muted";
      }
    } catch {
      healthPill.textContent = "API Status Unknown";
      healthPill.className = "pill pill-muted";
    }
  }

  studioTabs.forEach((btn) => {
    btn.addEventListener("click", () => {
      studioTabs.forEach((b) => {
        b.classList.remove("active");
        b.setAttribute("aria-selected", "false");
      });
      studioPanels.forEach((p) => {
        p.classList.remove("active");
        p.hidden = true;
      });
      btn.classList.add("active");
      btn.setAttribute("aria-selected", "true");
      const target = document.querySelector(`[data-panel="${btn.dataset.tab}"]`);
      if (target) {
        target.classList.add("active");
        target.hidden = false;
      }
    });
  });

  function updateVideoPreview(file) {
    if (!file) {
      videoLabel.textContent = "Select or drop a local video clip (.mp4, .mov, .avi, .webm)";
      videoPreviewMeta.hidden = true;
      videoPreviewMeta.textContent = "";
      return;
    }
    const ext = file.name.includes(".") ? file.name.split(".").pop().toUpperCase() : "VIDEO";
    const sizeMb = (file.size / (1024 * 1024)).toFixed(2);
    videoLabel.textContent = `Ready: ${file.name}`;
    videoPreviewMeta.textContent = `File Preview · Container: ${ext} | Size: ${sizeMb} MB (raw video wiped after feature extraction)`;
    videoPreviewMeta.hidden = false;
  }

  if (videoInput) {
    videoInput.addEventListener("change", () => {
      updateVideoPreview(videoInput.files && videoInput.files[0]);
    });
  }

  if (dropzone) {
    ["dragover", "dragenter"].forEach((ev) => {
      dropzone.addEventListener(ev, (e) => {
        e.preventDefault();
        dropzone.classList.add("dragover");
      });
    });
    ["dragleave", "drop"].forEach((ev) => {
      dropzone.addEventListener(ev, (e) => {
        e.preventDefault();
        dropzone.classList.remove("dragover");
      });
    });
    dropzone.addEventListener("drop", (e) => {
      if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files.length > 0) {
        videoInput.files = e.dataTransfer.files;
        videoInput.dispatchEvent(new Event("change"));
      }
    });
  }

  document.getElementById("loadSyntheticDemoBtn").addEventListener("click", () => {
    const frames = [];
    for (let i = 0; i < 24; i += 1) {
      const t = i / 15.0;
      const dy = 0.09 * Math.sin(2.0 * Math.PI * 2.0 * t);
      const facePts = Array.from({ length: 468 }, () => ({ x: 0.0, y: -0.5, z: 0.0, visibility: 0.95 }));
      facePts[33] = { x: -0.10, y: -0.52, z: 0.0, visibility: 0.95 };
      facePts[133] = { x: -0.02, y: -0.52, z: 0.0, visibility: 0.95 };
      facePts[362] = { x: 0.02, y: -0.52, z: 0.0, visibility: 0.95 };
      facePts[263] = { x: 0.10, y: -0.52, z: 0.0, visibility: 0.95 };
      const irisR = Array.from({ length: 5 }, () => ({ x: -0.06, y: -0.52, z: 0.0, visibility: 0.95 }));
      const irisL = Array.from({ length: 5 }, () => ({ x: 0.06, y: -0.52, z: 0.0, visibility: 0.95 }));

      frames.push({
        frame_index: i,
        timestamp_sec: Number(t.toFixed(4)),
        subject_detected: true,
        face_detected: true,
        pose_detected: true,
        face_landmarks: facePts,
        iris_left_landmarks: irisL,
        iris_right_landmarks: irisR,
        head_pose_euler: { yaw: t >= 1.0 ? 22.0 : 5.0, pitch: 1.5, roll: 0.0 },
        upper_body: {
          source_format: "canonical",
          joints: {
            head: { x: 0.0, y: -0.5, z: 0.0, visibility: 0.95 },
            left_shoulder: { x: 0.3, y: -0.3, z: 0.0, visibility: 0.95 },
            right_shoulder: { x: -0.3, y: -0.3, z: 0.0, visibility: 0.95 },
            left_elbow: { x: 0.35, y: 0.0, z: 0.0, visibility: 0.95 },
            right_elbow: { x: -0.35, y: 0.0, z: 0.0, visibility: 0.95 },
            left_wrist: { x: 0.4, y: Number((0.1 + dy).toFixed(4)), z: 0.0, visibility: 0.95 },
            right_wrist: { x: -0.4, y: Number((0.1 + dy).toFixed(4)), z: 0.0, visibility: 0.95 },
            left_hip: { x: 0.2, y: 0.4, z: 0.0, visibility: 0.95 },
            right_hip: { x: -0.2, y: 0.4, z: 0.0, visibility: 0.95 },
          },
        },
        normalized: true,
      });
    }
    const demoPayload = {
      sample_id: "synthetic-demo-seq",
      source_format: "canonical",
      frames,
      audio_cues: [{ onset_sec: 0.5, cue_label: "name_call", source: "synthetic_test" }],
      normalize_input: false,
    };
    document.getElementById("skeletonJsonInput").value = JSON.stringify(demoPayload, null, 2);
  });

  document.getElementById("skeletonFileInput").addEventListener("change", async (e) => {
    const file = e.target.files && e.target.files[0];
    if (!file) return;
    document.getElementById("skeletonJsonInput").value = await file.text();
  });

  function showError(msg) {
    errorBox.textContent = msg;
    errorBox.hidden = false;
  }

  function clearError() {
    errorBox.hidden = true;
    errorBox.textContent = "";
  }

  function fmtNum(v, digits = 3) {
    if (v === null || v === undefined || Number.isNaN(v)) return "Unavailable";
    return Number(v).toFixed(digits);
  }

  function prettyKey(k) {
    return k.replaceAll("__", ": ").replaceAll("_", " ");
  }

  function setRadialGauge(circleId, textId, ratio, labelOverride) {
    const circle = document.getElementById(circleId);
    const label = document.getElementById(textId);
    if (ratio === null || ratio === undefined || Number.isNaN(ratio)) {
      circle.style.strokeDashoffset = GAUGE_CIRCUMFERENCE.toFixed(2);
      label.textContent = labelOverride || "N/A";
      return;
    }
    const clamped = Math.max(0, Math.min(1, Number(ratio)));
    const offset = GAUGE_CIRCUMFERENCE * (1 - clamped);
    circle.style.strokeDashoffset = offset.toFixed(2);
    label.textContent = `${Math.round(clamped * 100)}%`;
  }

  function renderUpperBodySvg(data) {
    const svg = document.getElementById("jointDiagramSvg");
    const caption = document.getElementById("skeletonMapCaption");
    const coords = {
      head: [120, 34],
      left_shoulder: [164, 72],
      right_shoulder: [76, 72],
      left_elbow: [184, 118],
      right_elbow: [56, 118],
      left_wrist: [198, 162],
      right_wrist: [42, 162],
      left_hip: [148, 178],
      right_hip: [92, 178],
    };
    const edges = [
      ["head", "left_shoulder"], ["head", "right_shoulder"],
      ["left_shoulder", "right_shoulder"],
      ["left_shoulder", "left_elbow"], ["left_elbow", "left_wrist"],
      ["right_shoulder", "right_elbow"], ["right_elbow", "right_wrist"],
      ["left_shoulder", "left_hip"], ["right_shoulder", "right_hip"],
      ["left_hip", "right_hip"],
    ];

    const salMap = (data.sequence_attribution && data.sequence_attribution.top_joints) || null;
    const poseAvailable = data.modality_availability && data.modality_availability.pose_landmarks_available;
    const faceAvailable = data.modality_availability && data.modality_availability.face_landmarks_available;

    if (salMap) {
      caption.textContent = "Joint node size & deep plum intensity indicate sequence saliency weight.";
    } else if (poseAvailable) {
      caption.textContent = `Pose landmarks active${faceAvailable ? " (with face orientation)" : " (face absent)"}. Tabular indicator mode.`;
    } else {
      caption.textContent = "Pose landmarks unavailable for this input.";
    }

    const lines = edges.map(([u, v]) => {
      const [x1, y1] = coords[u];
      const [x2, y2] = coords[v];
      return `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${poseAvailable ? "#854F6C" : "#DFB6B2"}" stroke-width="3" stroke-linecap="round" />`;
    }).join("");

    const maxSal = salMap ? Math.max(0.05, ...Object.values(salMap)) : 1.0;
    const nodes = Object.entries(coords).map(([name, [cx, cy]]) => {
      let r = 7;
      let fill = poseAvailable ? "#522B5B" : "#DFB6B2";
      let tip = name.replaceAll("_", " ");
      if (salMap && name in salMap) {
        const weight = Number(salMap[name]);
        const norm = weight / maxSal;
        r = 6 + norm * 8;
        fill = weight > 0 ? (norm > 0.5 ? "#2B124C" : "#522B5B") : "#854F6C";
        tip = `${tip}: ${weight.toFixed(3)}`;
      }
      return `<g><title>${esc(tip)}</title><circle cx="${cx}" cy="${cy}" r="${r.toFixed(1)}" fill="${fill}" stroke="#FBE4D8" stroke-width="2" /></g>`;
    }).join("");

    svg.innerHTML = lines + nodes;
  }

  function renderResult(data) {
    resultsSection.hidden = false;
    document.getElementById("analysisMetaLine").textContent =
      `Analysis ID: ${data.analysis_id} | Input: ${data.input_type} | UTC: ${data.created_at_utc}`;

    document.getElementById("downloadPdfBtn").href = `/api/v1/reports/${encodeURIComponent(data.analysis_id)}/pdf`;
    document.getElementById("downloadHtmlBtn").href = `/api/v1/reports/${encodeURIComponent(data.analysis_id)}/html`;
    document.getElementById("downloadJsonBtn").href = `/api/v1/reports/${encodeURIComponent(data.analysis_id)}/json`;

    const badge = document.getElementById("tierBadge");
    let tierDisplay = "INDICATORS ONLY (NO MODEL)";
    if (data.prediction) {
      const tier = data.prediction.indicator_tier;
      tierDisplay = tier.replaceAll("_", " ").toUpperCase();
      badge.textContent = tierDisplay;
      badge.className = `tier-badge tier-${tier}`;
      document.getElementById("resultScore").textContent = fmtNum(data.prediction.screening_score, 3);
      setRadialGauge(
        "confGaugeCircle",
        "confGaugeValue",
        data.prediction.indicator_tier === "insufficient_quality" ? 0 : data.prediction.confidence,
      );
    } else {
      badge.textContent = data.model_loaded ? "NOT COMPUTED" : tierDisplay;
      badge.className = "tier-badge";
      document.getElementById("resultScore").textContent = "Not Computed";
      setRadialGauge("confGaugeCircle", "confGaugeValue", null, "N/A");
    }

    document.getElementById("resultModelStatus").textContent = data.model_loaded
      ? `Loaded (${data.model_version || "v1"})`
      : "No Model Loaded";
    document.getElementById("modelStatusMsg").textContent = data.model_status_message;

    let coverageRatio = null;
    if (data.qa_report) {
      const qa = data.qa_report;
      coverageRatio = qa.subject_coverage_ratio;
      document.getElementById("qaStatusText").textContent = `${qa.status.toUpperCase()} (passed=${qa.passed})`;
      document.getElementById("covFacePose").textContent =
        `${fmtNum(qa.face_coverage_ratio, 2)} / ${fmtNum(qa.pose_coverage_ratio, 2)}`;
    } else if (data.behavioral_features) {
      coverageRatio = data.behavioral_features.valid_frame_ratio;
      document.getElementById("qaStatusText").textContent = "Skeleton JSON (In-Memory)";
      document.getElementById("covFacePose").textContent =
        `${data.modality_availability.face_landmarks_available ? "Face Yes" : "Face No"} / ${data.modality_availability.pose_landmarks_available ? "Pose Yes" : "Pose No"}`;
    }
    setRadialGauge("qaGaugeCircle", "qaGaugeValue", coverageRatio);

    const missing = data.modality_availability.missing_modalities || [];
    document.getElementById("missingModsText").textContent = missing.length ? missing.join(", ") : "None";
    document.getElementById("privacyText").textContent =
      data.privacy && data.privacy.raw_media_deleted && !data.privacy.persistent_media_stored
        ? "Verified (Zero Retention)"
        : "Check Audit";

    const explDiv = document.getElementById("explanationContent");
    explDiv.innerHTML = "";
    if (data.explanation) {
      const ex = data.explanation;
      const p = document.createElement("p");
      p.textContent = ex.narrative_summary;
      explDiv.appendChild(p);
      const factors = [...(ex.top_positive_factors || []), ...(ex.top_negative_factors || [])];
      const maxAbs = Math.max(0.01, ...factors.map((f) => Math.abs(f.shap_value)));
      factors.forEach((f) => {
        const row = document.createElement("div");
        row.className = "bar-row";
        const pct = Math.min(100, Math.round((Math.abs(f.shap_value) / maxAbs) * 100));
        row.innerHTML = `
          <span>${esc(prettyKey(f.feature_name))}</span>
          <div class="bar-track"><div class="${f.shap_value >= 0 ? "bar-fill-pos" : "bar-fill-neg"}" style="width:${pct}%"></div></div>
          <span>${f.shap_value >= 0 ? "+" : ""}${f.shap_value.toFixed(4)}</span>`;
        explDiv.appendChild(row);
      });
    } else if (data.sequence_attribution) {
      const sa = data.sequence_attribution;
      const p = document.createElement("p");
      p.textContent = `Sequence model '${sa.model_name}' | Sanity check: ${sa.sanity_check_passed ? "PASSED" : "FAILED"}`;
      explDiv.appendChild(p);
      const entries = Object.entries(sa.top_joints || {});
      const maxSal = Math.max(0.01, ...entries.map(([, v]) => v));
      entries.forEach(([joint, val]) => {
        const row = document.createElement("div");
        row.className = "bar-row";
        const pct = Math.min(100, Math.round((val / maxSal) * 100));
        row.innerHTML = `
          <span>${esc(prettyKey(joint))}</span>
          <div class="bar-track"><div class="bar-fill-sal" style="width:${pct}%"></div></div>
          <span>${val.toFixed(4)}</span>`;
        explDiv.appendChild(row);
      });
    } else {
      explDiv.innerHTML = "<p class='muted'>No model explanation generated (no model loaded or input gated as insufficient_quality).</p>";
    }

    renderUpperBodySvg(data);

    const domGrid = document.getElementById("domainsGrid");
    domGrid.innerHTML = "";
    if (data.behavioral_features) {
      const bf = data.behavioral_features;
      document.getElementById("featureSummaryLine").textContent =
        `Frames Analyzed: ${bf.num_frames_analyzed} | Valid Frame Ratio: ${fmtNum(bf.valid_frame_ratio, 2)} | Missing Feature Ratio: ${fmtNum(bf.missing_feature_ratio, 2)}`;

      const domainSpecs = [
        ["Gaze & Head Orientation", bf.gaze_head, !data.modality_availability.face_landmarks_available, false],
        ["Repetitive Movement", bf.motor_repetitive, !data.modality_availability.pose_landmarks_available, false],
        ["Posture & Gestures", bf.posture_gesture, !data.modality_availability.pose_landmarks_available, false],
        ["Response to Name (Conditional)", bf.response_to_name, !data.modality_availability.audio_cues_available, false],
        ["Facial Affect", bf.facial_affect, !data.modality_availability.face_landmarks_available, true],
      ];

      domainSpecs.forEach(([title, map, isAbsent, isExploratory]) => {
        const box = document.createElement("div");
        box.className = `domain-box${isExploratory ? " domain-exploratory" : (isAbsent ? " domain-absent" : "")}`;
        let tagHtml = "";
        if (isExploratory) {
          tagHtml = "<span class='tag-exploratory'>Exploratory Only</span>";
        } else if (isAbsent) {
          tagHtml = "<span class='tag-absent'>Absent Modality</span>";
        }

        const keys = Object.keys(map || {}).sort();
        const maxVal = Math.max(1.0, ...keys.map((k) => Math.abs(Number(map[k]) || 0)));
        const rowsHtml = keys.map((k) => {
          const raw = map[k];
          const valText = fmtNum(raw, 3);
          const pct = raw === null || raw === undefined ? 0 : Math.min(100, Math.round((Math.abs(Number(raw)) / maxVal) * 100));
          return `
            <div class="meter-row">
              <div class="meter-head">
                <span>${esc(prettyKey(k))}</span>
                <strong>${esc(valText)}</strong>
              </div>
              <div class="meter-bar"><div class="meter-fill" style="width:${pct}%"></div></div>
            </div>`;
        }).join("");

        box.innerHTML = `<h4><span>${esc(title)}</span>${tagHtml}</h4>${rowsHtml}`;
        domGrid.appendChild(box);
      });
    } else {
      document.getElementById("featureSummaryLine").textContent = "Behavioral indicators unavailable.";
    }

    const warnList = document.getElementById("warningsList");
    warnList.innerHTML = "";
    const merged = [...(data.warnings || []), ...((data.prediction && data.prediction.ood_warnings) || [])];
    const uniqueWarnings = [...new Set(merged)];
    if (uniqueWarnings.length === 0) {
      warnList.innerHTML = "<li class='muted'>No pipeline warnings raised.</li>";
    } else {
      uniqueWarnings.forEach((w) => {
        const li = document.createElement("li");
        li.textContent = w;
        warnList.appendChild(li);
      });
    }

    appendAuditEntry({
      analysis_id: data.analysis_id,
      input_type: data.input_type,
      tier: tierDisplay,
      created_at_utc: data.created_at_utc,
      raw_media_deleted: Boolean(data.privacy && data.privacy.raw_media_deleted),
    });

    if (typeof resultsSection.scrollIntoView === "function") {
      resultsSection.scrollIntoView({ behavior: "smooth" });
    }
  }

  videoForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    clearError();
    const file = videoInput.files && videoInput.files[0];
    if (!file) {
      showError("Please choose a local video file first.");
      return;
    }
    const btn = document.getElementById("analyzeVideoBtn");
    const loading = document.getElementById("videoLoading");
    btn.disabled = true;
    loading.hidden = false;
    try {
      const formData = new FormData();
      formData.append("file", file);
      const cuesRaw = document.getElementById("audioCuesInput").value.trim();
      if (cuesRaw) formData.append("audio_cues_json", cuesRaw);

      const resp = await fetch("/api/v1/analyze/video", { method: "POST", body: formData });
      const body = await resp.json();
      if (!resp.ok) {
        showError(body.detail || "Video analysis request failed.");
        return;
      }
      renderResult(body);
    } catch (err) {
      showError(`Network or processing error: ${err.message}`);
    } finally {
      btn.disabled = false;
      loading.hidden = true;
    }
  });

  skeletonForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    clearError();
    const raw = document.getElementById("skeletonJsonInput").value.trim();
    if (!raw) {
      showError("Please provide or load a skeleton JSON payload.");
      return;
    }
    let parsed;
    try {
      parsed = JSON.parse(raw);
    } catch {
      showError("Invalid JSON syntax in skeleton payload.");
      return;
    }
    const btn = document.getElementById("analyzeSkeletonBtn");
    const loading = document.getElementById("skeletonLoading");
    btn.disabled = true;
    loading.hidden = false;
    try {
      const resp = await fetch("/api/v1/analyze/skeleton", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(parsed),
      });
      const body = await resp.json();
      if (!resp.ok) {
        showError(typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail));
        return;
      }
      renderResult(body);
    } catch (err) {
      showError(`Network or processing error: ${err.message}`);
    } finally {
      btn.disabled = false;
      loading.hidden = true;
    }
  });

  // Boot UI state
  applyProfileToUI(loadProfile());
  renderAuditLog();
  refreshHealth();
})();
