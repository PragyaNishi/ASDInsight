(() => {
  const PAGE_TITLES = {
    dashboardView: ["Overview", "Dashboard"],
    videoAnalysisView: ["Ephemeral Processing", "Video Upload & Analysis"],
    resultsView: ["Pipeline Output", "Behavioral Results"],
    howItWorksView: ["Methodology", "How It Works"],
    researchView: ["Academic Foundations", "Research & Datasets"],
    reportsView: ["Account Archive", "Previous Reports"],
    aboutView: ["Clinical & Ethical Scope", "About ASDInsight"],
    settingsView: ["Preferences & Security", "Settings"],
  };

  let authMode = "signin";
  let currentUser = null;
  let selectedVideoFile = null;
  let previewObjectUrl = null;
  let currentResult = null;
  let researchActivityStatus = null;

  const authPage = document.getElementById("authPage");
  const appShell = document.getElementById("appShell");
  const sidebar = document.getElementById("sidebar");

  const tabSignIn = document.getElementById("tabSignIn");
  const tabCreateAccount = document.getElementById("tabCreateAccount");
  const fullNameGroup = document.getElementById("fullNameGroup");
  const authFullName = document.getElementById("authFullName");
  const authEmail = document.getElementById("authEmail");
  const authPassword = document.getElementById("authPassword");
  const authFeedback = document.getElementById("authFeedback");

  const videoFileInput = document.getElementById("videoFileInput");
  const videoDropzone = document.getElementById("videoDropzone");
  const selectedVideoPanel = document.getElementById("selectedVideoPanel");
  const videoPreviewPlayer = document.getElementById("videoPreviewPlayer");
  const quickQaBtn = document.getElementById("quickQaBtn");
  const startAnalysisBtn = document.getElementById("startAnalysisBtn");
  const videoUploadFeedback = document.getElementById("videoUploadFeedback");
  const preQaResultBox = document.getElementById("preQaResultBox");
  const processingStepperBox = document.getElementById("processingStepperBox");

  function esc(val) {
    return String(val ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;")
      .replaceAll("'", "&#39;");
  }

  function fmtNum(val, digits = 3) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) return "Unavailable";
    return Number(val).toFixed(digits);
  }

  function prettyName(key) {
    return String(key).replaceAll("__", ": ").replaceAll("_", " ");
  }

  function initialsFromName(name) {
    const parts = (name || "U").trim().split(/\s+/).filter(Boolean);
    if (parts.length === 1) return parts[0].slice(0, 2).toUpperCase();
    return (parts[0][0] + parts[parts.length - 1][0]).toUpperCase();
  }

  function showBanner(el, msg, isError = true) {
    el.textContent = msg;
    el.className = `feedback-banner ${isError ? "feedback-error" : "feedback-success"}`;
    el.hidden = false;
  }

  function hideBanner(el) {
    el.hidden = true;
    el.textContent = "";
  }

  function getCookie(name) {
    const prefix = `${name}=`;
    const parts = (document.cookie || "").split(";");
    for (const part of parts) {
      const trimmed = part.trim();
      if (trimmed.startsWith(prefix)) {
        return decodeURIComponent(trimmed.slice(prefix.length));
      }
    }
    return "";
  }

  function isStateChangingMethod(method) {
    const upper = String(method || "GET").toUpperCase();
    return upper === "POST" || upper === "PUT" || upper === "PATCH" || upper === "DELETE";
  }

  async function apiJson(url, options = {}) {
    const method = (options.method || "GET").toUpperCase();
    const headers = { ...(options.headers || {}) };
    if (isStateChangingMethod(method)) {
      const csrf = getCookie("asdinsight_csrf");
      if (csrf && !("X-CSRF-Token" in headers) && !("x-csrf-token" in headers)) {
        headers["X-CSRF-Token"] = csrf;
      }
    }
    const resp = await fetch(url, { credentials: "same-origin", ...options, headers });
    const text = await resp.text();
    let payload = {};
    try {
      payload = text ? JSON.parse(text) : {};
    } catch {
      payload = { detail: text || "Unexpected server response." };
    }
    if (!resp.ok) {
      const detail = typeof payload.detail === "string"
        ? payload.detail
        : JSON.stringify(payload.detail || payload);
      const err = new Error(detail || `HTTP ${resp.status}`);
      err.status = resp.status;
      throw err;
    }
    return payload;
  }

  // ---------------- AUTHENTICATION & PASSWORD EYE TOGGLE ----------------

  function setAuthMode(mode) {
    authMode = mode;
    const isCreate = mode === "create";
    tabSignIn.classList.toggle("active", !isCreate);
    tabSignIn.setAttribute("aria-selected", String(!isCreate));
    tabCreateAccount.classList.toggle("active", isCreate);
    tabCreateAccount.setAttribute("aria-selected", String(isCreate));

    fullNameGroup.hidden = !isCreate;
    authFullName.required = isCreate;
    authPassword.autocomplete = isCreate ? "new-password" : "current-password";
    document.getElementById("authTitle").textContent = isCreate
      ? "Create Your Account"
      : "Sign In to ASDInsight";
    document.getElementById("authSubtitle").textContent = isCreate
      ? "Register a local workspace account with scrypt password hashing."
      : "Access the screening dashboard, video quality pipeline, and your saved reports.";
    document.getElementById("authSubmitBtn").textContent = isCreate ? "Create Account" : "Sign In";
    hideBanner(authFeedback);
  }

  tabSignIn.addEventListener("click", () => setAuthMode("signin"));
  tabCreateAccount.addEventListener("click", () => setAuthMode("create"));

  const togglePasswordBtn = document.getElementById("togglePasswordBtn");
  const eyeIconOpen = document.getElementById("eyeIconOpen");
  const eyeIconClosed = document.getElementById("eyeIconClosed");
  togglePasswordBtn.addEventListener("click", () => {
    const currentlyHidden = authPassword.type === "password";
    authPassword.type = currentlyHidden ? "text" : "password";
    togglePasswordBtn.setAttribute("aria-pressed", String(currentlyHidden));
    togglePasswordBtn.setAttribute("aria-label", currentlyHidden ? "Hide password" : "Show password");
    eyeIconOpen.hidden = currentlyHidden;
    eyeIconClosed.hidden = !currentlyHidden;
  });

  document.getElementById("authForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    hideBanner(authFeedback);
    const email = authEmail.value.trim();
    const password = authPassword.value;
    const fullName = authFullName.value.trim();

    if (authMode === "create" && fullName.length < 2) {
      showBanner(authFeedback, "Please enter your full name (at least 2 characters).");
      return;
    }
    if (!email || !email.includes("@")) {
      showBanner(authFeedback, "Please enter a valid email address.");
      return;
    }
    if (!password || (authMode === "create" && password.length < 8)) {
      showBanner(
        authFeedback,
        authMode === "create"
          ? "Password must be at least 8 characters long."
          : "Please enter your password."
      );
      return;
    }

    const submitBtn = document.getElementById("authSubmitBtn");
    submitBtn.disabled = true;
    try {
      const endpoint = authMode === "create" ? "/api/v1/auth/register" : "/api/v1/auth/login";
      const body = authMode === "create"
        ? { full_name: fullName, email, password }
        : { email, password };
      const user = await apiJson(endpoint, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      showBanner(
        authFeedback,
        authMode === "create" ? "Account created cleanly. Opening dashboard..." : "Signed in. Opening dashboard...",
        false
      );
      authPassword.value = "";
      await enterAuthenticatedApp(user);
    } catch (err) {
      showBanner(authFeedback, err.message);
    } finally {
      submitBtn.disabled = false;
    }
  });

  document.getElementById("demoAuthBtn").addEventListener("click", async () => {
    hideBanner(authFeedback);
    const btn = document.getElementById("demoAuthBtn");
    btn.disabled = true;
    try {
      const user = await apiJson("/api/v1/auth/demo", { method: "POST" });
      await enterAuthenticatedApp(user);
    } catch (err) {
      showBanner(authFeedback, err.message);
    } finally {
      btn.disabled = false;
    }
  });

  function clearResultsViewDom() {
    currentResult = null;
    document.getElementById("resultsDashboardContent").hidden = true;
    document.getElementById("noResultPlaceholder").hidden = false;
    [
      "resOverviewTable",
      "resStagesList",
      "resXaiContent",
      "resGazeContent",
      "resHeadBodyContent",
      "resRepetitiveContent",
      "resGestureContent",
      "resRtnAffectContent",
      "resWarningsList",
      "resSkeletonSvg",
    ].forEach((id) => {
      const el = document.getElementById(id);
      if (el) el.innerHTML = "";
    });
    document.getElementById("resOverviewLine").textContent = "—";
    document.getElementById("resSkeletonCaption").textContent = "Upper-body pose coverage";
    document.getElementById("resMlScoreRow").hidden = true;
    document.getElementById("resDownloadPdfBtn").href = "#";
    document.getElementById("resDownloadHtmlBtn").href = "#";
    document.getElementById("resDownloadJsonBtn").href = "#";
  }

  function clearSensitiveClientState() {
    currentUser = null;
    clearSelectedVideo();
    clearResultsViewDom();

    // Clear auth & settings fields and reset password visibility
    authFullName.value = "";
    authEmail.value = "";
    authPassword.value = "";
    authPassword.type = "password";
    togglePasswordBtn.setAttribute("aria-pressed", "false");
    togglePasswordBtn.setAttribute("aria-label", "Show password");
    eyeIconOpen.hidden = false;
    eyeIconClosed.hidden = true;

    document.getElementById("setFullName").value = "";
    document.getElementById("setEmail").value = "";
    document.getElementById("audioCuesField").value = "";
    document.getElementById("skeletonJsonField").value = "";

    // Reset header user pill
    document.getElementById("userInitialsBadge").textContent = "--";
    document.getElementById("userNameText").textContent = "User";
    document.getElementById("userAuthModeText").textContent = "Signed Out";

    // Clear dashboard KPIs and cached lists
    document.getElementById("welcomeUserHeading").textContent = "Welcome to ASDInsight";
    document.getElementById("dashTotalAnalyses").textContent = "0";
    document.getElementById("dashRecentCount").textContent = "0";
    document.getElementById("dashDatasetCount").textContent = "—";
    document.getElementById("dashModelDetail").textContent = "Sign in to view pipeline status.";
    document.getElementById("dashRecentList").innerHTML = "";
    document.getElementById("reportsTableWrap").innerHTML = "";
    document.getElementById("datasetsCardsGrid").innerHTML = "";
    document.getElementById("preQaMetricsGrid").innerHTML = "";
    document.getElementById("preQaWarningsList").innerHTML = "";
    document.getElementById("processingStageList").innerHTML = "";
    document.getElementById("processingStepperBox").hidden = true;
    document.getElementById("processingSpinnerRow").hidden = true;

    // Clear isolated MMASD research activity-recognition state
    researchActivityStatus = null;
    document.getElementById("raAsdStatusPill").textContent = "ASD Diagnostic Model: Unavailable";
    document.getElementById("raModelStatusPill").textContent = "Activity Model: Signed Out";
    document.getElementById("raModelStatusPill").className = "status-pill pill-outline";
    document.getElementById("raStatusMessage").textContent = "Sign in to check research artifact status.";
    document.getElementById("raMetadataGrid").innerHTML = "";
    document.getElementById("raMetadataGrid").hidden = true;
    document.getElementById("raLimitationsList").innerHTML = "";
    document.getElementById("raReportSelect").innerHTML = '<option value="">— Paste 27-feature JSON below instead —</option>';
    document.getElementById("raFeaturesInput").value = "";
    document.getElementById("raLoadTemplateBtn").disabled = true;
    document.getElementById("raPredictBtn").disabled = true;
    document.getElementById("researchActivityResultBox").hidden = true;
    document.getElementById("raPredictionMetaGrid").innerHTML = "";
    document.getElementById("raInputQualityBox").textContent = "";
    document.getElementById("raProbabilitiesWrap").innerHTML = "";
    document.getElementById("raPredictionWarnings").innerHTML = "";
    hideBanner(document.getElementById("researchActivityFeedback"));

    hideBanner(document.getElementById("dashboardFeedback"));
    hideBanner(document.getElementById("reportsFeedback"));
    hideBanner(document.getElementById("settingsFeedback"));
    hideBanner(videoUploadFeedback);
  }

  function handleAuthExpired(err) {
    if (err && err.status === 401) {
      clearSensitiveClientState();
      appShell.hidden = true;
      authPage.hidden = false;
      setAuthMode("signin");
      showBanner(authFeedback, "Your session has expired. Please sign in again.");
      return true;
    }
    return false;
  }

  document.getElementById("logoutBtn").addEventListener("click", async () => {
    try {
      await apiJson("/api/v1/auth/logout", { method: "POST" });
    } catch {
      // Clear local UI state regardless of network outcome
    }
    clearSensitiveClientState();
    setAuthMode("signin");
    appShell.hidden = true;
    authPage.hidden = false;
    hideBanner(authFeedback);
  });

  // ---------------- NAVIGATION ----------------

  function navigateTo(pageId) {
    document.querySelectorAll(".sidebar-nav .nav-item").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.page === pageId);
    });
    document.querySelectorAll(".page-view").forEach((view) => {
      const match = view.id === pageId;
      view.classList.toggle("active", match);
      view.hidden = !match;
    });
    const [kicker, title] = PAGE_TITLES[pageId] || ["ASDInsight", "Workspace"];
    document.getElementById("headerKicker").textContent = kicker;
    document.getElementById("headerTitle").textContent = title;
    sidebar.classList.remove("open");

    if (pageId === "dashboardView") loadDashboard();
    if (pageId === "researchView") loadDatasets();
    if (pageId === "reportsView") loadPreviousReports();
    if (pageId === "settingsView") syncSettingsView();
  }

  document.querySelectorAll(".sidebar-nav .nav-item").forEach((btn) => {
    btn.addEventListener("click", () => navigateTo(btn.dataset.page));
  });

  document.querySelectorAll("[data-goto]").forEach((btn) => {
    btn.addEventListener("click", () => navigateTo(btn.dataset.goto));
  });

  document.getElementById("dashStartBtn").addEventListener("click", () => {
    navigateTo("videoAnalysisView");
  });

  document.getElementById("mobileMenuBtn").addEventListener("click", () => {
    sidebar.classList.toggle("open");
  });

  async function enterAuthenticatedApp(user) {
    currentUser = user;
    authPage.hidden = true;
    appShell.hidden = false;

    document.getElementById("userInitialsBadge").textContent = initialsFromName(user.full_name);
    document.getElementById("userNameText").textContent = user.full_name;
    document.getElementById("userAuthModeText").textContent = user.is_demo
      ? "Local Demo Session"
      : "Hashed Account";

    syncSettingsView();
    navigateTo("dashboardView");
  }

  function syncSettingsView() {
    if (!currentUser) return;
    document.getElementById("setFullName").value = currentUser.full_name || "";
    document.getElementById("setEmail").value = currentUser.email || "";
    document.getElementById("setPreferredExport").value = currentUser.preferred_export || "pdf";
    document.getElementById("settingsSecurityDetail").textContent = currentUser.is_demo
      ? "Active Mode: Local Demonstration Session (temporary demo identity; register an email/password account for persistent hashed login)."
      : `Active Mode: Registered Local Account (${currentUser.auth_mode}) authenticated via salted scrypt hash + HTTP-only cookie.`;
  }

  // ---------------- DASHBOARD ----------------

  async function loadDashboard() {
    try {
      const data = await apiJson("/api/v1/dashboard");
      document.getElementById("welcomeUserHeading").textContent = `Welcome, ${data.user.full_name}`;
      document.getElementById("dashTotalAnalyses").textContent = String(data.total_analyses);
      document.getElementById("dashRecentCount").textContent = String(data.recent_reports.length);
      document.getElementById("dashIndicatorsSummary").textContent =
        `${data.behavioral_domains_core} Core + ${data.behavioral_domains_exploratory} Exploratory`;
      document.getElementById("dashModelDetail").textContent = data.model_status_detail;
      document.getElementById("dashDatasetCount").textContent =
        `${data.available_local_datasets} / ${data.total_registered_datasets} folders populated`;

      const modelPill = document.getElementById("headerModelPill");
      if (data.model_loaded) {
        modelPill.textContent = `Model Ready (${data.model_version || "loaded"})`;
        modelPill.className = "status-pill pill-seafoam";
      } else {
        modelPill.textContent = "Indicators Active · No Classifier Bundle";
        modelPill.className = "status-pill pill-warn";
      }

      const recentEl = document.getElementById("dashRecentList");
      if (!data.recent_reports.length) {
        recentEl.innerHTML =
          "<p class='muted small'>No analyses recorded yet for this account. Run a Video Analysis to view saved reports.</p>";
      } else {
        recentEl.innerHTML = data.recent_reports.map((r) => `
          <div class="recent-row">
            <div>
              <strong>${esc(r.source_filename || r.analysis_id)}</strong>
              <div class="muted small">${esc(r.created_at_utc.slice(0, 19).replace("T", " "))} UTC · QA: ${esc(r.qa_status)}</div>
            </div>
            <button type="button" class="btn-secondary btn-sm open-report-btn" data-id="${esc(r.analysis_id)}">Open</button>
          </div>
        `).join("");
        recentEl.querySelectorAll(".open-report-btn").forEach((b) => {
          b.addEventListener("click", () => openReportById(b.dataset.id));
        });
      }

      // Populate optional saved-report selector for the isolated research activity workflow
      const raSel = document.getElementById("raReportSelect");
      const prevVal = raSel.value;
      raSel.innerHTML = '<option value="">— Paste 27-feature JSON below instead —</option>' +
        (data.recent_reports || []).map((r) => (
          `<option value="${esc(r.analysis_id)}">${esc(r.source_filename || r.analysis_id)} (${esc(r.analysis_id)})</option>`
        )).join("");
      if (prevVal && (data.recent_reports || []).some((r) => r.analysis_id === prevVal)) {
        raSel.value = prevVal;
      }

      // Independently fetch isolated MMASD research activity-recognition status
      await loadResearchActivityStatus();
    } catch (err) {
      if (!handleAuthExpired(err)) {
        showBanner(document.getElementById("dashboardFeedback"), `Could not load dashboard: ${err.message}`);
      }
    }
  }

  // ---------------- ISOLATED MMASD RESEARCH ACTIVITY RECOGNITION ----------------

  async function loadResearchActivityStatus() {
    const asdPill = document.getElementById("raAsdStatusPill");
    const modelPill = document.getElementById("raModelStatusPill");
    const msgEl = document.getElementById("raStatusMessage");
    const metaGrid = document.getElementById("raMetadataGrid");
    const limList = document.getElementById("raLimitationsList");
    const discEl = document.getElementById("raDisclaimerText");
    const tmplBtn = document.getElementById("raLoadTemplateBtn");
    const predBtn = document.getElementById("raPredictBtn");

    try {
      const st = await apiJson("/api/v1/research/activity/status");
      researchActivityStatus = st;
      asdPill.textContent = st.asd_diagnostic_model_status === "unavailable"
        ? "ASD Diagnostic Model: Unavailable"
        : "ASD Diagnostic Model: Loaded";
      asdPill.className = `status-pill ${st.asd_diagnostic_model_status === "unavailable" ? "pill-warn" : "pill-seafoam"}`;

      if (st.available) {
        modelPill.textContent = "Activity Model: Experimental Ready";
        modelPill.className = "status-pill pill-seafoam";
      } else {
        modelPill.textContent = `Activity Model: Unavailable (${st.status})`;
        modelPill.className = "status-pill pill-danger";
      }

      msgEl.textContent = st.status_message;
      discEl.textContent = st.disclaimer;
      limList.innerHTML = (st.limitations || []).map((l) => `<li>${esc(l)}</li>`).join("");

      if (st.available && st.provenance) {
        const prov = st.provenance;
        const ev = prov.evaluation_summary || {};
        const chips = [
          ["Model / Task", `${prov.model_name} · ${prov.task_name}`],
          ["Dataset / Modality", `${prov.dataset_source} · ${prov.modality}`],
          ["Artifact ID", prov.artifact_id],
          ["Classes / Features", `${(st.classes || []).length} classes · ${st.expected_feature_count} features`],
          ["OOF Macro-F1", ev.oof_macro_f1 !== null && ev.oof_macro_f1 !== undefined ? Number(ev.oof_macro_f1).toFixed(4) : "N/A"],
          ["Train Macro-F1", ev.training_macro_f1_mean !== null && ev.training_macro_f1_mean !== undefined ? Number(ev.training_macro_f1_mean).toFixed(4) : "N/A"],
          ["CV Macro-F1", ev.cv_macro_f1_mean !== null && ev.cv_macro_f1_mean !== undefined ? `${Number(ev.cv_macro_f1_mean).toFixed(4)} ± ${Number(ev.cv_macro_f1_std || 0).toFixed(4)}` : "N/A"],
          ["Schema Version", prov.feature_schema_version],
        ];
        metaGrid.innerHTML = chips
          .map(([lbl, val]) => `<div class="qa-chip"><span>${esc(lbl)}</span><strong>${esc(val)}</strong></div>`)
          .join("");
        metaGrid.hidden = false;
        tmplBtn.disabled = false;
        predBtn.disabled = false;
      } else {
        metaGrid.innerHTML = "";
        metaGrid.hidden = true;
        tmplBtn.disabled = true;
        predBtn.disabled = true;
      }
    } catch (err) {
      if (handleAuthExpired(err)) return;
      researchActivityStatus = null;
      modelPill.textContent = "Activity Model: Status Unavailable";
      modelPill.className = "status-pill pill-danger";
      msgEl.textContent = `Could not inspect research model status: ${err.message}`;
      metaGrid.hidden = true;
      tmplBtn.disabled = true;
      predBtn.disabled = true;
    }
  }

  document.getElementById("raLoadTemplateBtn").addEventListener("click", () => {
    if (!researchActivityStatus || !researchActivityStatus.expected_feature_names) return;
    const obj = {};
    for (const key of researchActivityStatus.expected_feature_names) {
      obj[key] = null;
    }
    document.getElementById("raReportSelect").value = "";
    document.getElementById("raFeaturesInput").value = JSON.stringify(obj, null, 2);
  });

  document.getElementById("researchActivityForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const fb = document.getElementById("researchActivityFeedback");
    const resBox = document.getElementById("researchActivityResultBox");
    const btn = document.getElementById("raPredictBtn");
    hideBanner(fb);
    resBox.hidden = true;

    const selectedReportId = document.getElementById("raReportSelect").value.trim();
    const rawJson = document.getElementById("raFeaturesInput").value.trim();
    let payload;
    if (selectedReportId) {
      payload = { analysis_id: selectedReportId };
    } else if (rawJson) {
      try {
        const parsed = JSON.parse(rawJson);
        if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
          throw new Error("Expected a JSON object mapping feature names to numeric values or null.");
        }
        payload = { features: parsed };
      } catch (err) {
        showBanner(fb, `Invalid feature JSON: ${err.message}`);
        return;
      }
    } else {
      showBanner(fb, "Select a saved analysis report or paste a structured 27-feature JSON payload first.");
      return;
    }

    btn.disabled = true;
    try {
      const pred = await apiJson("/api/v1/research/activity/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      renderResearchActivityPrediction(pred);
    } catch (err) {
      if (!handleAuthExpired(err)) {
        showBanner(fb, `Activity prediction unavailable: ${err.message}`);
      }
    } finally {
      btn.disabled = !(researchActivityStatus && researchActivityStatus.available);
    }
  });

  function renderResearchActivityPrediction(pred) {
    const resBox = document.getElementById("researchActivityResultBox");
    document.getElementById("raPredictedHeading").textContent =
      `Predicted Activity: ${pred.predicted_class_label} (${pred.predicted_class})`;

    const iq = pred.input_quality;
    const prov = pred.provenance;
    const metaChips = [
      ["Predicted Class", pred.predicted_class_label],
      ["Model Class Prob.", Number(pred.top_probability).toFixed(4)],
      ["Input Quality", `${iq.finite_feature_count}/${iq.expected_feature_count} finite (${iq.quality_status})`],
      ["Imputed Features", String(iq.imputed_feature_count)],
      ["Provenance", `${prov.dataset_source} · ${prov.model_version}`],
      ["Artifact ID", prov.artifact_id],
    ];
    document.getElementById("raPredictionMetaGrid").innerHTML = metaChips
      .map(([lbl, val]) => `<div class="qa-chip"><span>${esc(lbl)}</span><strong>${esc(val)}</strong></div>`)
      .join("");
    document.getElementById("raInputQualityBox").textContent = iq.quality_note;

    const probs = pred.class_probabilities || [];
    document.getElementById("raProbabilitiesWrap").innerHTML = probs.map((p) => {
      const pct = Math.min(100, Math.round(Number(p.probability) * 100));
      return `
        <div class="bar-row">
          <span>${esc(p.display_label)}</span>
          <div class="bar-track"><div class="${p.class_name === pred.predicted_class ? "bar-pos" : "bar-neg"}" style="width:${pct}%"></div></div>
          <strong>${Number(p.probability).toFixed(4)}</strong>
        </div>`;
    }).join("");

    document.getElementById("raPredictionWarnings").innerHTML = (pred.warnings || [])
      .map((w) => `<li>${esc(w)}</li>`)
      .join("");
    resBox.hidden = false;
  }

  // ---------------- VIDEO UPLOAD, QA & STAGE PROGRESS ----------------

  function clearSelectedVideo() {
    selectedVideoFile = null;
    videoFileInput.value = "";
    if (previewObjectUrl) {
      URL.revokeObjectURL(previewObjectUrl);
      previewObjectUrl = null;
    }
    videoPreviewPlayer.removeAttribute("src");
    videoPreviewPlayer.load();
    selectedVideoPanel.hidden = true;
    preQaResultBox.hidden = true;
    quickQaBtn.disabled = true;
    startAnalysisBtn.disabled = true;
    hideBanner(videoUploadFeedback);
  }

  function handleVideoSelection(file) {
    hideBanner(videoUploadFeedback);
    preQaResultBox.hidden = true;
    processingStepperBox.hidden = true;
    if (!file) {
      clearSelectedVideo();
      return;
    }
    const nameLower = file.name.toLowerCase();
    const validExts = [".mp4", ".mov", ".avi", ".webm"];
    if (!validExts.some((ext) => nameLower.endsWith(ext))) {
      clearSelectedVideo();
      showBanner(videoUploadFeedback, `Unsupported format '${file.name}'. Please choose an MP4, MOV, AVI, or WEBM clip.`);
      return;
    }
    if (file.size === 0) {
      clearSelectedVideo();
      showBanner(videoUploadFeedback, "The selected file is 0 bytes and cannot be processed.");
      return;
    }
    if (file.size > 150 * 1024 * 1024) {
      clearSelectedVideo();
      showBanner(videoUploadFeedback, "Video exceeds the 150 MB upload limit.");
      return;
    }

    selectedVideoFile = file;
    document.getElementById("selectedFileName").textContent = file.name;
    document.getElementById("selectedFileSize").textContent =
      ` · ${(file.size / (1024 * 1024)).toFixed(2)} MB`;
    if (previewObjectUrl) URL.revokeObjectURL(previewObjectUrl);
    previewObjectUrl = URL.createObjectURL(file);
    videoPreviewPlayer.src = previewObjectUrl;
    selectedVideoPanel.hidden = false;
    quickQaBtn.disabled = false;
    startAnalysisBtn.disabled = false;
  }

  videoFileInput.addEventListener("change", () => {
    handleVideoSelection(videoFileInput.files && videoFileInput.files[0]);
  });

  document.getElementById("removeVideoBtn").addEventListener("click", clearSelectedVideo);

  ["dragover", "dragenter"].forEach((ev) => {
    videoDropzone.addEventListener(ev, (e) => {
      e.preventDefault();
      videoDropzone.classList.add("dragover");
    });
  });
  ["dragleave", "drop"].forEach((ev) => {
    videoDropzone.addEventListener(ev, (e) => {
      e.preventDefault();
      videoDropzone.classList.remove("dragover");
    });
  });
  videoDropzone.addEventListener("drop", (e) => {
    if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      handleVideoSelection(e.dataTransfer.files[0]);
    }
  });

  quickQaBtn.addEventListener("click", async () => {
    if (!selectedVideoFile) return;
    hideBanner(videoUploadFeedback);
    quickQaBtn.disabled = true;
    quickQaBtn.textContent = "Checking Quality...";
    try {
      const fd = new FormData();
      fd.append("file", selectedVideoFile);
      const qaRes = await apiJson("/api/v1/analyze/video/quality-check", {
        method: "POST",
        body: fd,
      });
      renderPreQaResult(qaRes);
    } catch (err) {
      if (!handleAuthExpired(err)) {
        showBanner(videoUploadFeedback, `Quality check failed: ${err.message}`);
      }
    } finally {
      quickQaBtn.disabled = false;
      quickQaBtn.textContent = "Run Video Quality Check";
    }
  });

  function renderPreQaResult(qaRes) {
    preQaResultBox.hidden = false;
    const qa = qaRes.qa_report;
    const badge = document.getElementById("preQaStatusBadge");
    badge.textContent = qa.passed ? `QA ${qa.status.toUpperCase()}` : "QA FAILED — UPLOAD ANOTHER CLIP";
    badge.className = `status-pill ${qa.passed ? "pill-seafoam" : "pill-danger"}`;

    const vm = qaRes.video_metadata;
    const chips = [
      ["Resolution", vm ? `${vm.width}x${vm.height}` : "Unreadable"],
      ["Duration", vm ? `${vm.duration_sec.toFixed(1)}s` : "Unreadable"],
      ["FPS", vm ? vm.fps.toFixed(1) : "N/A"],
      ["Brightness Mean", fmtNum(qa.brightness_mean, 1)],
      ["Blur Variance", fmtNum(qa.blur_score, 1)],
      ["Temp Video Wiped", qaRes.privacy.raw_media_deleted ? "Yes" : "Pending"],
    ];
    document.getElementById("preQaMetricsGrid").innerHTML = chips
      .map(([lbl, val]) => `<div class="qa-chip"><span>${esc(lbl)}</span><strong>${esc(val)}</strong></div>`)
      .join("");

    const warnEl = document.getElementById("preQaWarningsList");
    const msgs = qaRes.warnings || [];
    warnEl.innerHTML = msgs.length
      ? msgs.map((m) => `<li>${esc(m)}</li>`).join("")
      : "<li>Technical video quality checks passed. Proceed to full behavioral landmark analysis for face/pose visibility checks.</li>";
  }

  function renderActualStages(stages) {
    const listEl = document.getElementById("processingStageList");
    if (!stages || !stages.length) {
      listEl.innerHTML = "";
      return;
    }
    listEl.innerHTML = stages.map((s, idx) => {
      const cls = s.status === "completed" ? "stage-done" : (s.status === "failed" ? "stage-failed" : "");
      return `<li class="${cls}"><span>${idx + 1}.</span> ${esc(s.label)} — <strong>${esc(s.status.toUpperCase())}</strong> (${Number(s.duration_ms || 0).toFixed(1)} ms)</li>`;
    }).join("");
  }

  function uploadVideoWithProgress(formData) {
    return new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open("POST", "/api/v1/analyze/video");
      xhr.withCredentials = true;
      const csrf = getCookie("asdinsight_csrf");
      if (csrf) xhr.setRequestHeader("X-CSRF-Token", csrf);

      const badge = document.getElementById("uploadPctBadge");
      const statusNote = document.getElementById("processingStatusNote");
      const spinnerRow = document.getElementById("processingSpinnerRow");

      xhr.upload.onprogress = (ev) => {
        if (ev.lengthComputable) {
          const pct = Math.min(100, Math.round((ev.loaded / ev.total) * 100));
          badge.textContent = pct < 100 ? `${pct}% uploaded` : "Processing on server";
          if (pct < 100) {
            statusNote.textContent = `Uploading video bytes (${pct}%)...`;
            spinnerRow.hidden = true;
          } else {
            statusNote.textContent = "Upload finished. Awaiting real backend pipeline completion...";
            spinnerRow.hidden = false;
          }
        }
      };

      xhr.onload = () => {
        spinnerRow.hidden = true;
        let parsed = {};
        try {
          parsed = xhr.responseText ? JSON.parse(xhr.responseText) : {};
        } catch {
          parsed = { detail: "Invalid JSON response from backend." };
        }
        if (xhr.status >= 200 && xhr.status < 300) {
          resolve(parsed);
        } else {
          const err = new Error(parsed.detail || `Server returned HTTP ${xhr.status}`);
          err.status = xhr.status;
          reject(err);
        }
      };

      xhr.onerror = () => {
        spinnerRow.hidden = true;
        reject(new Error("Network error while communicating with analysis backend."));
      };

      xhr.send(formData);
    });
  }

  document.getElementById("videoUploadForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!selectedVideoFile) {
      showBanner(videoUploadFeedback, "Please select a video clip first.");
      return;
    }
    hideBanner(videoUploadFeedback);
    processingStepperBox.hidden = false;
    document.getElementById("processingStageList").innerHTML = "";
    document.getElementById("processingStatusNote").textContent = "Starting upload...";
    document.getElementById("processingSpinnerRow").hidden = true;
    document.getElementById("uploadPctBadge").textContent = "0%";
    quickQaBtn.disabled = true;
    startAnalysisBtn.disabled = true;

    try {
      const fd = new FormData();
      fd.append("file", selectedVideoFile);
      const cuesRaw = document.getElementById("audioCuesField").value.trim();
      if (cuesRaw) fd.append("audio_cues_json", cuesRaw);

      const result = await uploadVideoWithProgress(fd);
      document.getElementById("processingStatusNote").textContent = "Backend pipeline completed. Actual stage outcomes:";
      renderActualStages(result.processing_stages || []);
      document.getElementById("uploadPctBadge").textContent = "Completed";
      renderAnalysisResult(result);
      navigateTo("resultsView");
    } catch (err) {
      if (handleAuthExpired(err)) return;
      document.getElementById("processingSpinnerRow").hidden = true;
      document.getElementById("processingStatusNote").textContent = "Processing did not complete.";
      document.getElementById("uploadPctBadge").textContent = "Failed";
      showBanner(videoUploadFeedback, `Analysis failed cleanly: ${err.message}`);
    } finally {
      quickQaBtn.disabled = !selectedVideoFile;
      startAnalysisBtn.disabled = !selectedVideoFile;
    }
  });

  // ---------------- ADVANCED SKELETON JSON ----------------

  document.getElementById("loadSampleSkeletonBtn").addEventListener("click", () => {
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
    document.getElementById("skeletonJsonField").value = JSON.stringify(
      { sample_id: "synthetic-verification-seq", source_format: "canonical", frames, audio_cues: [{ onset_sec: 0.5, source: "synthetic_test" }], normalize_input: false },
      null,
      2
    );
  });

  document.getElementById("skeletonFilePicker").addEventListener("change", async (e) => {
    const f = e.target.files && e.target.files[0];
    if (f) document.getElementById("skeletonJsonField").value = await f.text();
  });

  document.getElementById("skeletonUploadForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    hideBanner(videoUploadFeedback);
    const raw = document.getElementById("skeletonJsonField").value.trim();
    if (!raw) {
      showBanner(videoUploadFeedback, "Paste or import a skeleton JSON payload first.");
      return;
    }
    let parsed;
    try {
      parsed = JSON.parse(raw);
    } catch {
      showBanner(videoUploadFeedback, "Invalid JSON syntax in skeleton sequence.");
      return;
    }
    const btn = document.getElementById("runSkeletonBtn");
    btn.disabled = true;
    try {
      const result = await apiJson("/api/v1/analyze/skeleton", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(parsed),
      });
      renderAnalysisResult(result);
      navigateTo("resultsView");
    } catch (err) {
      if (!handleAuthExpired(err)) {
        showBanner(videoUploadFeedback, `Skeleton analysis failed: ${err.message}`);
      }
    } finally {
      btn.disabled = false;
    }
  });

  // ---------------- RESULTS RENDERING ----------------

  function renderMeters(mapping, descriptions = {}) {
    const keys = Object.keys(mapping || {}).sort();
    if (!keys.length) return "<p class='muted small'>No measurements extracted.</p>";
    const maxAbs = Math.max(1.0, ...keys.map((k) => Math.abs(Number(mapping[k]) || 0)));
    return keys.map((k) => {
      const val = mapping[k];
      const pct = val === null || val === undefined
        ? 0
        : Math.min(100, Math.round((Math.abs(Number(val)) / maxAbs) * 100));
      const hint = descriptions[k] ? `<div class="muted small">${esc(descriptions[k])}</div>` : "";
      return `
        <div class="meter-row">
          <div class="meter-head">
            <span>${esc(prettyName(k))}</span>
            <strong>${esc(fmtNum(val, 3))}</strong>
          </div>
          <div class="meter-bar"><div class="meter-fill" style="width:${pct}%"></div></div>
          ${hint}
        </div>`;
    }).join("");
  }

  function renderResultSkeletonSvg(result) {
    const svg = document.getElementById("resSkeletonSvg");
    const caption = document.getElementById("resSkeletonCaption");
    const coords = {
      head: [110, 30], left_shoulder: [152, 66], right_shoulder: [68, 66],
      left_elbow: [170, 108], right_elbow: [50, 108],
      left_wrist: [184, 150], right_wrist: [36, 150],
      left_hip: [136, 166], right_hip: [84, 166],
    };
    const edges = [
      ["head", "left_shoulder"], ["head", "right_shoulder"], ["left_shoulder", "right_shoulder"],
      ["left_shoulder", "left_elbow"], ["left_elbow", "left_wrist"],
      ["right_shoulder", "right_elbow"], ["right_elbow", "right_wrist"],
      ["left_shoulder", "left_hip"], ["right_shoulder", "right_hip"], ["left_hip", "right_hip"],
    ];
    const poseOk = result.modality_availability.pose_landmarks_available;
    const sal = result.sequence_attribution && result.sequence_attribution.top_joints;
    caption.textContent = sal
      ? "Node size reflects sequence joint saliency."
      : (poseOk ? "Upper-body skeleton coverage active." : "Pose landmarks unavailable.");

    const lines = edges.map(([u, v]) => {
      const [x1, y1] = coords[u];
      const [x2, y2] = coords[v];
      return `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${poseOk ? "#8FAF9D" : "#D4E0DA"}" stroke-width="3" stroke-linecap="round"/>`;
    }).join("");
    const maxS = sal ? Math.max(0.05, ...Object.values(sal)) : 1.0;
    const dots = Object.entries(coords).map(([name, [cx, cy]]) => {
      let r = 6.5;
      let fill = poseOk ? "#164E56" : "#C6D4CE";
      if (sal && name in sal) {
        const w = Number(sal[name]);
        r = 5.5 + (w / maxS) * 7.5;
        fill = w > 0 ? "#164E56" : "#8FAF9D";
      }
      return `<circle cx="${cx}" cy="${cy}" r="${r.toFixed(1)}" fill="${fill}" stroke="#FFFFFF" stroke-width="2"><title>${esc(name)}</title></circle>`;
    }).join("");
    svg.innerHTML = lines + dots;
  }

  function renderAnalysisResult(data) {
    currentResult = data;
    document.getElementById("noResultPlaceholder").hidden = true;
    document.getElementById("resultsDashboardContent").hidden = false;

    const aid = encodeURIComponent(data.analysis_id);
    document.getElementById("resDownloadPdfBtn").href = `/api/v1/reports/${aid}/pdf`;
    document.getElementById("resDownloadHtmlBtn").href = `/api/v1/reports/${aid}/html`;
    document.getElementById("resDownloadJsonBtn").href = `/api/v1/reports/${aid}/json`;

    document.getElementById("resOverviewLine").textContent =
      `Analysis ID: ${data.analysis_id} | Source: ${data.source_filename || data.input_type} | Date: ${data.created_at_utc}`;

    // A. Overview Table
    const vm = data.video_metadata;
    const qa = data.qa_report;
    const ovRows = [
      ["Analysis ID", data.analysis_id],
      ["Input Type", data.input_type],
      ["Source Filename", data.source_filename || "N/A"],
      ["Processing Status", qa ? `${qa.status.toUpperCase()} (passed=${qa.passed})` : "In-Memory Skeleton Sequence"],
      ["Video Specs", vm ? `${vm.width}x${vm.height} @ ${vm.fps.toFixed(1)} FPS, ${vm.duration_sec.toFixed(1)}s` : "N/A (Skeleton JSON)"],
      ["Brightness / Blur", qa ? `${fmtNum(qa.brightness_mean, 1)} / ${fmtNum(qa.blur_score, 1)}` : "N/A"],
      ["Coverage (Subj / Face / Pose)", qa ? `${qa.subject_coverage_ratio.toFixed(2)} / ${qa.face_coverage_ratio.toFixed(2)} / ${qa.pose_coverage_ratio.toFixed(2)}` : `${data.modality_availability.face_landmarks_available ? "Face Yes" : "Face No"} / ${data.modality_availability.pose_landmarks_available ? "Pose Yes" : "Pose No"}`],
      ["Raw Media Deleted", data.privacy.raw_media_deleted ? "Verified (Zero Retention)" : "Check Audit"],
    ];
    document.getElementById("resOverviewTable").innerHTML = ovRows
      .map(([k, v]) => `<div class="kv-row"><span>${esc(k)}</span><strong>${esc(v)}</strong></div>`)
      .join("");

    // Stages telemetry
    const stagesEl = document.getElementById("resStagesList");
    stagesEl.innerHTML = (data.processing_stages || []).length
      ? data.processing_stages.map((s) => `
          <div class="telemetry-row">
            <div><strong>${esc(s.label)}</strong><div class="muted">${esc(s.detail || "")}</div></div>
            <span>${esc(s.status.toUpperCase())} (${s.duration_ms.toFixed(1)} ms)</span>
          </div>
        `).join("")
      : "<p class='muted small'>Stage timings not recorded.</p>";

    // Explainable AI & ML Analysis
    const mlBadge = document.getElementById("resMlStatusBadge");
    const mlMsg = document.getElementById("resMlHonestStatus");
    const mlScoreRow = document.getElementById("resMlScoreRow");
    const xaiDiv = document.getElementById("resXaiContent");

    mlMsg.textContent = data.model_status_message;
    if (data.prediction) {
      mlScoreRow.hidden = false;
      const tier = data.prediction.indicator_tier;
      mlBadge.textContent = tier.replaceAll("_", " ").toUpperCase();
      mlBadge.className = `status-pill ${tier === "insufficient_quality" ? "pill-danger" : "pill-seafoam"}`;
      document.getElementById("resTierText").textContent = tier.replaceAll("_", " ").toUpperCase();
      document.getElementById("resScoreText").textContent = data.prediction.screening_score !== null
        ? fmtNum(data.prediction.screening_score, 3)
        : "Not Computed";
      document.getElementById("resConfText").textContent = fmtNum(data.prediction.confidence, 3);
      document.getElementById("resCalibratedText").textContent = data.prediction.is_calibrated ? "Yes" : "No";
    } else {
      mlScoreRow.hidden = true;
      mlBadge.textContent = data.model_loaded ? "SCORING SKIPPED" : "INDICATORS ONLY (NO MODEL BUNDLE)";
      mlBadge.className = "status-pill pill-warn";
    }

    const bf = data.behavioral_features;
    const extractedCount = bf
      ? Object.values({ ...bf.gaze_head, ...bf.motor_repetitive, ...bf.posture_gesture, ...bf.response_to_name }).filter((v) => v !== null).length
      : 0;

    if (data.explanation) {
      const ex = data.explanation;
      const factors = [...(ex.top_positive_factors || []), ...(ex.top_negative_factors || [])];
      const maxAbs = Math.max(0.01, ...factors.map((f) => Math.abs(f.shap_value)));
      xaiDiv.innerHTML = `
        <p><strong>SHAP Narrative:</strong> ${esc(ex.narrative_summary)}</p>
        <p class="muted small">Extracted finite non-exploratory indicators: ${extractedCount} | SHAP additivity delta: ${ex.shap_sum_check_delta.toFixed(6)}</p>
        ${factors.map((f) => {
          const pct = Math.min(100, Math.round((Math.abs(f.shap_value) / maxAbs) * 100));
          return `
            <div class="bar-row">
              <span>${esc(prettyName(f.feature_name))}</span>
              <div class="bar-track"><div class="${f.shap_value >= 0 ? "bar-pos" : "bar-neg"}" style="width:${pct}%"></div></div>
              <strong>${f.shap_value >= 0 ? "+" : ""}${f.shap_value.toFixed(4)}</strong>
            </div>`;
        }).join("")}
      `;
    } else if (data.sequence_attribution) {
      const sa = data.sequence_attribution;
      const entries = Object.entries(sa.top_joints || {});
      const maxSal = Math.max(0.01, ...entries.map(([, v]) => v));
      xaiDiv.innerHTML = `
        <p><strong>Sequence Saliency ('${esc(sa.model_name)}'):</strong> Sanity check ${sa.sanity_check_passed ? "PASSED" : "FAILED"} (${esc(sa.sanity_check_details)})</p>
        ${entries.map(([j, v]) => {
          const pct = Math.min(100, Math.round((v / maxSal) * 100));
          return `
            <div class="bar-row">
              <span>${esc(prettyName(j))}</span>
              <div class="bar-track"><div class="bar-pos" style="width:${pct}%"></div></div>
              <strong>${v.toFixed(4)}</strong>
            </div>`;
        }).join("")}
      `;
    } else {
      xaiDiv.innerHTML = `
        <p class="small">
          <strong>Traceability Summary:</strong> ${extractedCount} behavioral indicator measurements were extracted across
          <code>gaze_head</code>, <code>motor_repetitive</code>, <code>posture_gesture</code>, and conditional <code>response_to_name</code>.
          ${data.model_loaded
            ? "Model inference was withheld by quality/missingness gating (no synthetic probability fabricated)."
            : "No trained clinical screening classifier bundle is loaded under <code>artifacts/models/latest/</code>, so SHAP feature attributions and autism screening probabilities are intentionally withheld rather than fabricated."}
        </p>
      `;
    }

    // Domain breakdowns
    if (bf) {
      document.getElementById("resGazeContent").innerHTML = renderMeters(bf.gaze_head, {
        gaze_cone_ratio: "Fraction of valid frames with gaze inside front camera cone.",
        gaze_shift_rate_hz: "Frequency of gaze-state shifts per second.",
      });

      const headSubset = {
        head_yaw_mean_abs_deg: bf.gaze_head.head_yaw_mean_abs_deg ?? null,
        head_yaw_std_deg: bf.gaze_head.head_yaw_std_deg ?? null,
        head_pitch_mean_abs_deg: bf.gaze_head.head_pitch_mean_abs_deg ?? null,
        head_sway_rms: bf.posture_gesture.head_sway_rms ?? null,
        valid_frame_ratio: bf.valid_frame_ratio,
      };
      document.getElementById("resHeadBodyContent").innerHTML = renderMeters(headSubset);

      document.getElementById("resRepetitiveContent").innerHTML = renderMeters(bf.motor_repetitive);
      document.getElementById("resGestureContent").innerHTML = renderMeters({
        pointing_count: bf.posture_gesture.pointing_count ?? null,
        pointing_duration_ratio: bf.posture_gesture.pointing_duration_ratio ?? null,
        waving_count: bf.posture_gesture.waving_count ?? null,
        showing_count: bf.posture_gesture.showing_count ?? null,
        gesture_rate_per_min: bf.posture_gesture.gesture_rate_per_min ?? null,
        total_gesture_count: bf.posture_gesture.total_gesture_count ?? null,
      });

      const hasAudio = data.modality_availability.audio_cues_available;
      document.getElementById("resRtnAffectContent").innerHTML = `
        <p class="small"><strong>Response to Name:</strong> ${
          hasAudio
            ? "Evaluated using supplied audio name-call timestamps."
            : "Audio name-call onset cues were not present in this upload; orienting latency remains unmeasured."
        }</p>
        ${hasAudio ? renderMeters(bf.response_to_name) : ""}
        <div class="mt-14">
          <span class="badge-teal">Exploratory Facial Affect — Excluded From ML Risk Scoring</span>
          ${renderMeters(bf.facial_affect)}
        </div>
      `;
    } else {
      const emptyMsg = "<p class='muted small'>Behavioral indicators unavailable because quality or decoding failed.</p>";
      document.getElementById("resGazeContent").innerHTML = emptyMsg;
      document.getElementById("resHeadBodyContent").innerHTML = emptyMsg;
      document.getElementById("resRepetitiveContent").innerHTML = emptyMsg;
      document.getElementById("resGestureContent").innerHTML = emptyMsg;
      document.getElementById("resRtnAffectContent").innerHTML = emptyMsg;
    }

    renderResultSkeletonSvg(data);

    const warnList = document.getElementById("resWarningsList");
    const combinedWarn = [...(data.warnings || []), ...((data.prediction && data.prediction.ood_warnings) || [])];
    const uniqueWarn = [...new Set(combinedWarn)];
    warnList.innerHTML = uniqueWarn.length
      ? uniqueWarn.map((w) => `<li>${esc(w)}</li>`).join("")
      : "<li class='muted'>No pipeline warnings raised.</li>";
  }

  async function openReportById(analysisId, feedbackEl = null) {
    const targetFb = feedbackEl || document.getElementById("reportsFeedback");
    if (targetFb) hideBanner(targetFb);
    try {
      const data = await apiJson(`/api/v1/reports/${encodeURIComponent(analysisId)}`);
      renderAnalysisResult(data);
      navigateTo("resultsView");
    } catch (err) {
      if (!handleAuthExpired(err) && targetFb) {
        showBanner(targetFb, `Could not load report: ${err.message}`);
      }
    }
  }

  // ---------------- RESEARCH DATASETS & PREVIOUS REPORTS ----------------

  async function loadDatasets() {
    const grid = document.getElementById("datasetsCardsGrid");
    try {
      const datasets = await apiJson("/api/v1/datasets");
      grid.innerHTML = datasets.map((d) => {
        const statusLabelMap = {
          available_usable: "Available (Usable Labels)",
          missing_annotations: "Available (No ASD Labels)",
          metadata_only: "Metadata Only",
          empty_directory: "Empty Directory",
          not_available_locally: "Not Available Locally",
          requires_external_authorisation: "Requires External Auth",
        };
        const badgeText = statusLabelMap[d.availability_status] || d.integration_status;
        const pillClass = d.available_on_disk ? "pill-seafoam" : "pill-warn";
        const countBits = [
          `Files: ${d.local_file_count ?? d.local_item_count}`,
          d.local_record_count !== null && d.local_record_count !== undefined ? `Records: ${d.local_record_count}` : null,
          d.local_session_count !== null && d.local_session_count !== undefined ? `Sessions: ${d.local_session_count}` : null,
          d.local_participant_count !== null && d.local_participant_count !== undefined ? `Participants: ${d.local_participant_count}` : "Participants: Unverified",
        ].filter(Boolean).join(" · ");
        return `
          <article class="card dataset-card">
            <div class="dataset-card-head">
              <h3>${esc(d.display_name)}</h3>
              <span class="status-pill ${pillClass}">${esc(badgeText)}</span>
            </div>
            <p class="small"><strong>Local Counts:</strong> ${esc(countBits)}</p>
            ${d.count_notes ? `<p class="small muted">${esc(d.count_notes)}</p>` : ""}
            <p class="small"><strong>Purpose:</strong> ${esc(d.purpose)}</p>
            <p class="small"><strong>Behavioral Info:</strong> ${esc(d.modalities)}</p>
            <p class="small"><strong>Annotations / Labels:</strong> ${esc(d.annotations_scope)}</p>
            <p class="small"><strong>Research Scope:</strong> ${esc(d.cohort_scope)}</p>
            <p class="small muted"><strong>Known Limits:</strong> ${esc((d.known_limitations || []).join(" "))}</p>
          </article>
        `;
      }).join("");
    } catch (err) {
      if (!handleAuthExpired(err)) {
        grid.innerHTML = `<div class="card"><p class="muted">${esc(err.message)}</p></div>`;
      }
    }
  }

  async function loadPreviousReports() {
    const wrap = document.getElementById("reportsTableWrap");
    const fb = document.getElementById("reportsFeedback");
    hideBanner(fb);
    try {
      const items = await apiJson("/api/v1/reports");
      if (!items.length) {
        wrap.innerHTML = "<p class='muted'>No previous analyses saved under this account yet.</p>";
        return;
      }
      wrap.innerHTML = `
        <table class="data-table">
          <thead>
            <tr>
              <th>Analysis ID</th>
              <th>Source</th>
              <th>Date (UTC)</th>
              <th>QA Status</th>
              <th>Tier / ML</th>
              <th>Actions</th>
            </tr>
          </thead>
          <tbody>
            ${items.map((r) => `
              <tr>
                <td><code>${esc(r.analysis_id)}</code></td>
                <td>${esc(r.source_filename || r.input_type)}</td>
                <td>${esc(r.created_at_utc.slice(0, 19).replace("T", " "))}</td>
                <td>${esc(r.qa_status)}</td>
                <td>${esc(r.indicator_tier)}</td>
                <td>
                  <button type="button" class="btn-secondary btn-sm view-rep-btn" data-id="${esc(r.analysis_id)}">View</button>
                  <a class="btn-secondary btn-sm" href="/api/v1/reports/${encodeURIComponent(r.analysis_id)}/pdf" download>PDF</a>
                  <button type="button" class="btn-danger-outline btn-sm del-rep-btn" data-id="${esc(r.analysis_id)}">Delete</button>
                </td>
              </tr>
            `).join("")}
          </tbody>
        </table>
      `;
      wrap.querySelectorAll(".view-rep-btn").forEach((b) => {
        b.addEventListener("click", () => openReportById(b.dataset.id, fb));
      });
      wrap.querySelectorAll(".del-rep-btn").forEach((b) => {
        b.addEventListener("click", async () => {
          b.disabled = true;
          hideBanner(fb);
          try {
            const deletedId = b.dataset.id;
            await apiJson(`/api/v1/reports/${encodeURIComponent(deletedId)}`, { method: "DELETE" });
            if (currentResult && currentResult.analysis_id === deletedId) {
              clearResultsViewDom();
            }
            showBanner(fb, `Deleted report '${deletedId}'.`, false);
            await loadPreviousReports();
            await loadDashboard();
          } catch (err) {
            if (handleAuthExpired(err)) return;
            b.disabled = false;
            showBanner(fb, `Could not delete report: ${err.message}`);
          }
        });
      });
    } catch (err) {
      if (!handleAuthExpired(err)) {
        wrap.innerHTML = `<p class="muted">${esc(err.message)}</p>`;
      }
    }
  }

  document.getElementById("refreshReportsBtn").addEventListener("click", loadPreviousReports);

  // ---------------- SETTINGS ----------------

  document.getElementById("settingsForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const fb = document.getElementById("settingsFeedback");
    hideBanner(fb);
    try {
      const updated = await apiJson("/api/v1/auth/profile", {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          full_name: document.getElementById("setFullName").value.trim(),
          preferred_export: document.getElementById("setPreferredExport").value,
        }),
      });
      currentUser = updated;
      document.getElementById("userInitialsBadge").textContent = initialsFromName(updated.full_name);
      document.getElementById("userNameText").textContent = updated.full_name;
      showBanner(fb, "Settings saved.", false);
    } catch (err) {
      if (!handleAuthExpired(err)) {
        showBanner(fb, err.message);
      }
    }
  });

  document.getElementById("clearHistoryBtn").addEventListener("click", async () => {
    const fb = document.getElementById("settingsFeedback");
    try {
      const res = await apiJson("/api/v1/reports", { method: "DELETE" });
      clearResultsViewDom();
      showBanner(fb, `Removed ${res.deleted_count} saved report(s) from your account.`, false);
      loadDashboard();
    } catch (err) {
      if (!handleAuthExpired(err)) {
        showBanner(fb, err.message);
      }
    }
  });

  // ---------------- BOOTSTRAP ----------------

  async function init() {
    setAuthMode("signin");
    try {
      const user = await apiJson("/api/v1/auth/me");
      await enterAuthenticatedApp(user);
    } catch {
      appShell.hidden = true;
      authPage.hidden = false;
    }
  }

  init();
})();
