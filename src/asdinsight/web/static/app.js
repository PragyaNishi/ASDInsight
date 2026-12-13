(() => {
  const healthPill = document.getElementById("modelStatusPill");
  const tabs = document.querySelectorAll(".tab-btn");
  const panels = document.querySelectorAll(".tab-panel");
  const videoForm = document.getElementById("videoForm");
  const skeletonForm = document.getElementById("skeletonForm");
  const videoInput = document.getElementById("videoFileInput");
  const videoLabel = document.getElementById("videoFileLabel");
  const dropzone = document.getElementById("dropzone");
  const errorBox = document.getElementById("errorBox");
  const resultsSection = document.getElementById("resultsSection");

  async function refreshHealth() {
    try {
      const resp = await fetch("/api/v1/health");
      if (!resp.ok) throw new Error("Health check unavailable");
      const data = await resp.json();
      if (data.model_loaded) {
        healthPill.textContent = `Model Active (${data.model_version || "loaded"})`;
        healthPill.className = "pill pill-ok";
      } else {
        healthPill.textContent = "Indicators-Only Mode (No Model Loaded)";
        healthPill.className = "pill pill-muted";
      }
    } catch {
      healthPill.textContent = "API Status Unknown";
      healthPill.className = "pill pill-muted";
    }
  }

  tabs.forEach((btn) => {
    btn.addEventListener("click", () => {
      tabs.forEach((b) => {
        b.classList.remove("active");
        b.setAttribute("aria-selected", "false");
      });
      panels.forEach((p) => {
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

  if (videoInput) {
    videoInput.addEventListener("change", () => {
      const file = videoInput.files && videoInput.files[0];
      videoLabel.textContent = file
        ? `Selected: ${file.name} (${(file.size / (1024 * 1024)).toFixed(2)} MB)`
        : "Select or drop a local video clip (.mp4, .mov, .avi, .webm)";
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
      const dy = 0.08 * Math.sin(2.0 * Math.PI * 2.0 * t);
      frames.push({
        frame_index: i,
        timestamp_sec: Number(t.toFixed(4)),
        subject_detected: true,
        face_detected: true,
        pose_detected: true,
        head_pose_euler: { yaw: 6.0, pitch: 2.0, roll: 0.0 },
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
      audio_cues: [],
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

  function renderResult(data) {
    resultsSection.hidden = false;
    document.getElementById("analysisMetaLine").textContent =
      `Analysis ID: ${data.analysis_id} | Input: ${data.input_type} | UTC: ${data.created_at_utc}`;

    document.getElementById("downloadPdfBtn").href = `/api/v1/reports/${encodeURIComponent(data.analysis_id)}/pdf`;
    document.getElementById("downloadHtmlBtn").href = `/api/v1/reports/${encodeURIComponent(data.analysis_id)}/html`;
    document.getElementById("downloadJsonBtn").href = `/api/v1/reports/${encodeURIComponent(data.analysis_id)}/json`;

    const badge = document.getElementById("tierBadge");
    if (data.prediction) {
      const tier = data.prediction.indicator_tier;
      badge.textContent = tier.replaceAll("_", " ").toUpperCase();
      badge.className = `tier-badge tier-${tier}`;
      document.getElementById("resultScore").textContent = fmtNum(data.prediction.screening_score, 3);
      document.getElementById("resultConfidence").textContent = fmtNum(data.prediction.confidence, 3);
    } else {
      badge.textContent = data.model_loaded ? "NOT COMPUTED" : "INDICATORS ONLY (NO MODEL)";
      badge.className = "tier-badge";
      document.getElementById("resultScore").textContent = "Not Computed";
      document.getElementById("resultConfidence").textContent = "N/A";
    }

    document.getElementById("resultModelStatus").textContent = data.model_loaded
      ? `Loaded (${data.model_version || "v1"})`
      : "No Model Loaded";
    document.getElementById("modelStatusMsg").textContent = data.model_status_message;

    if (data.qa_report) {
      const qa = data.qa_report;
      document.getElementById("qaStatusText").textContent = `${qa.status.toUpperCase()} (passed=${qa.passed})`;
      document.getElementById("covSubject").textContent = fmtNum(qa.subject_coverage_ratio, 2);
      document.getElementById("covFacePose").textContent =
        `${fmtNum(qa.face_coverage_ratio, 2)} / ${fmtNum(qa.pose_coverage_ratio, 2)}`;
    } else {
      document.getElementById("qaStatusText").textContent = "Skeleton JSON (Video QA N/A)";
      document.getElementById("covSubject").textContent = "N/A";
      document.getElementById("covFacePose").textContent =
        `${data.modality_availability.face_landmarks_available ? "Face Yes" : "Face No"} / ${data.modality_availability.pose_landmarks_available ? "Pose Yes" : "Pose No"}`;
    }

    const missing = data.modality_availability.missing_modalities || [];
    document.getElementById("missingModsText").textContent = missing.length ? missing.join(", ") : "None";
    document.getElementById("privacyText").textContent =
      data.privacy && data.privacy.raw_media_deleted && !data.privacy.persistent_media_stored
        ? "Yes (Zero Retention Verified)"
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
          <span>${prettyKey(f.feature_name)}</span>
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
          <span>${prettyKey(joint)}</span>
          <div class="bar-track"><div class="bar-fill-sal" style="width:${pct}%"></div></div>
          <span>${val.toFixed(4)}</span>`;
        explDiv.appendChild(row);
      });
    } else {
      explDiv.innerHTML = "<p class='muted'>No model explanation generated (model unavailable or insufficient quality).</p>";
    }

    const domGrid = document.getElementById("domainsGrid");
    domGrid.innerHTML = "";
    if (data.behavioral_features) {
      const bf = data.behavioral_features;
      document.getElementById("featureSummaryLine").textContent =
        `Frames Analyzed: ${bf.num_frames_analyzed} | Valid Frame Ratio: ${fmtNum(bf.valid_frame_ratio, 2)} | Model Missing Feature Ratio: ${fmtNum(bf.missing_feature_ratio, 2)}`;

      const domainSpecs = [
        ["Gaze & Head Orientation", bf.gaze_head, false],
        ["Repetitive Movement", bf.motor_repetitive, false],
        ["Posture & Gestures", bf.posture_gesture, false],
        ["Response to Name (Conditional)", bf.response_to_name, false],
        ["Facial Affect", bf.facial_affect, true],
      ];
      domainSpecs.forEach(([title, map, isExploratory]) => {
        const box = document.createElement("div");
        box.className = "domain-box";
        const badgeHtml = isExploratory ? "<span class='tag-exploratory'>Exploratory — Excluded</span>" : "";
        const rows = Object.keys(map || {}).sort().map((k) =>
          `<tr><td>${prettyKey(k)}</td><td class="val">${fmtNum(map[k], 3)}</td></tr>`
        ).join("");
        box.innerHTML = `<h4><span>${title}</span>${badgeHtml}</h4><table class="domain-table"><tbody>${rows}</tbody></table>`;
        domGrid.appendChild(box);
      });
    } else {
      document.getElementById("featureSummaryLine").textContent = "No behavioral features extracted.";
    }

    const warnList = document.getElementById("warningsList");
    warnList.innerHTML = "";
    const merged = [...(data.warnings || []), ...((data.prediction && data.prediction.ood_warnings) || [])];
    const uniqueWarnings = [...new Set(merged)];
    if (uniqueWarnings.length === 0) {
      warnList.innerHTML = "<li class='muted'>No warnings reported.</li>";
    } else {
      uniqueWarnings.forEach((w) => {
        const li = document.createElement("li");
        li.textContent = w;
        warnList.appendChild(li);
      });
    }
    resultsSection.scrollIntoView({ behavior: "smooth" });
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

  refreshHealth();
})();
