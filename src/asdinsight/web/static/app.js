(() => {
  const PAGE_TITLES = {
    dashboardView: ["Workspace", "Dashboard"],
    videoAnalysisView: ["Workspace", "Video Analysis"],
    resultsView: ["Pipeline Output", "Behavioral Results"],
    howItWorksView: ["Information", "Methodology"],
    researchView: ["Research", "Dataset Explorer"],
    researchDemoView: ["Workspace", "Research Inference"],
    researchEvalView: ["Research", "Legacy v1 Evaluation"],
    temporalEvalView: ["Research", "Model Evaluation"],
    reportsView: ["Research", "Previous Reports"],
    aboutView: ["Information", "About ASDInsight"],
    profileView: ["Account", "Profile"],
    settingsView: ["Information", "Settings"],
  };

  let authMode = "signin";
  let currentUser = null;
  let sessionGeneration = 0;
  let currentPageId = "dashboardView";
  let navHistory = [];
  let selectedVideoFile = null;
  let previewObjectUrl = null;
  let currentResult = null;
  let researchActivityStatus = null;
  let researchDemoMode = "saved";
  let researchEligibleAnalyses = [];
  let researchEvalData = null;
  let activeEvalModelName = null;
  let temporalEvalData = null;
  let activeTemporalModelName = null;
  let isTemporalEvalLoading = false;
  let activeUploadXhr = null;
  let isUploadInFlight = false;
  let isQaInFlight = false;
  let previousReportsItems = [];
  let isReportsLoading = false;
  const activeDownloads = new Set();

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
      ? "Register a local account to save workspace reports."
      : "Access your movement analysis workspace and research reports.";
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
      "resQaChecksWrap",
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
    document.getElementById("resQaChecksCard").hidden = true;
    document.getElementById("resQaSummaryText").textContent = "";
    hideBanner(document.getElementById("resultsFeedback"));
    document.getElementById("resDownloadPdfBtn").href = "#";
    document.getElementById("resDownloadHtmlBtn").href = "#";
    document.getElementById("resDownloadJsonBtn").href = "#";
  }

  function clearSensitiveClientState() {
    sessionGeneration += 1;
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

    // Reset header user pill, dropdown & internal history stack
    closeUserMenu(false);
    navHistory = [];
    currentPageId = "dashboardView";
    const backBtn = document.getElementById("internalBackBtn");
    if (backBtn) backBtn.hidden = true;
    try {
      if (window.location.hash) {
        window.history.replaceState(null, "", window.location.pathname + window.location.search);
      }
    } catch { /* ignore restricted history contexts */ }
    document.getElementById("userInitialsBadge").textContent = "--";
    document.getElementById("userNameText").textContent = "User";
    document.getElementById("userAuthModeText").textContent = "Signed out";

    // Clear profile view
    const profAvatar = document.getElementById("profileAvatarLg");
    if (profAvatar) {
      profAvatar.textContent = "--";
      document.getElementById("profileFullName").textContent = "User";
      document.getElementById("profileAccountBadge").textContent = "Signed out";
      document.getElementById("profileEmail").textContent = "—";
      document.getElementById("profileEmailDetail").textContent = "—";
      document.getElementById("profileAccountType").textContent = "—";
      document.getElementById("profileCreatedAt").textContent = "—";
      document.getElementById("profileExportFmt").textContent = "—";
      document.getElementById("profileTotalAnalyses").textContent = "0";
      document.getElementById("profileRecentCount").textContent = "0";
      document.getElementById("profileDemoNotice").hidden = true;
      hideBanner(document.getElementById("profileFeedback"));
    }

    // Clear dashboard KPIs and cached lists
    document.getElementById("welcomeUserHeading").textContent = "Welcome to ASDInsight";
    document.getElementById("dashTotalAnalyses").textContent = "0";
    document.getElementById("dashRecentCount").textContent = "0";
    document.getElementById("dashDatasetCount").textContent = "—";
    document.getElementById("dashModelDetail").textContent = "Sign in to view pipeline status.";
    document.getElementById("dashRecentList").innerHTML = "";
    previousReportsItems = [];
    isReportsLoading = false;
    document.getElementById("reportsToolbar").hidden = true;
    document.getElementById("reportsSearchInput").value = "";
    document.getElementById("reportsQaFilter").value = "all";
    document.getElementById("reportsTypeFilter").value = "all";
    document.getElementById("reportsCountText").textContent = "";
    document.getElementById("reportsTableWrap").innerHTML = "";
    document.getElementById("datasetsCardsGrid").innerHTML = "";
    document.getElementById("preQaMetricsGrid").innerHTML = "";
    document.getElementById("preQaWarningsList").innerHTML = "";
    document.getElementById("processingStageList").innerHTML = "";
    document.getElementById("processingStepperBox").hidden = true;
    document.getElementById("processingSpinnerRow").hidden = true;

    // Clear isolated MMASD research activity-recognition state
    researchActivityStatus = null;
    researchEligibleAnalyses = [];
    document.getElementById("dashRaAsdStatusPill").textContent = "Research only";
    document.getElementById("dashRaModelStatusPill").textContent = "Signed out";
    document.getElementById("dashRaModelStatusPill").className = "status-pill pill-outline";
    document.getElementById("raAsdStatusPill").textContent = "Research only";
    document.getElementById("raModelStatusPill").textContent = "Signed out";
    document.getElementById("raModelStatusPill").className = "status-pill pill-outline";
    document.getElementById("raStatusMessage").textContent = "Sign in to check research artifact status.";
    document.getElementById("raMetadataGrid").innerHTML = "";
    document.getElementById("raMetadataGrid").hidden = true;
    document.getElementById("raOverfitCallout").hidden = true;
    document.getElementById("raOverfitText").textContent = "";
    document.getElementById("raClassesWrap").innerHTML = "";
    document.getElementById("raLimitationsList").innerHTML = "";
    document.getElementById("raReportSelect").innerHTML = '<option value="">— No analyses loaded —</option>';
    document.getElementById("raAnalysesEmptyState").hidden = true;
    document.getElementById("raSelectedAnalysisPanel").hidden = true;
    document.getElementById("raSelectedCompatWarning").hidden = true;
    document.getElementById("raSelectedCompatWarning").textContent = "";
    document.getElementById("raFeatureInspectorBody").innerHTML = "";
    document.getElementById("raFeaturesInput").value = "";
    document.getElementById("raLoadTemplateBtn").disabled = true;
    document.getElementById("raPredictBtn").disabled = true;
    document.getElementById("raLoadingNote").hidden = true;
    document.getElementById("researchActivityResultBox").hidden = true;
    document.getElementById("raImputationWarningBox").hidden = true;
    document.getElementById("raImputationWarningText").textContent = "";
    document.getElementById("raPredictionMetaGrid").innerHTML = "";
    document.getElementById("raInputQualityBox").textContent = "";
    document.getElementById("raProbabilitiesWrap").innerHTML = "";
    document.getElementById("raPredictionWarnings").innerHTML = "";
    setResearchDemoMode("saved");
    hideBanner(document.getElementById("researchActivityFeedback"));

    // Clear Research Evaluation dashboard state
    researchEvalData = null;
    activeEvalModelName = null;
    document.getElementById("reAsdStatusPill").textContent = "Research only";
    document.getElementById("reEvalStatusPill").textContent = "Evaluation: Signed Out";
    document.getElementById("reEvalStatusPill").className = "status-pill pill-outline";
    document.getElementById("reStatusMessage").textContent = "Sign in to load evaluation artifacts.";
    document.getElementById("researchEvalContent").hidden = true;
    document.getElementById("reOverviewGrid").innerHTML = "";
    document.getElementById("reMetricCardsGrid").innerHTML = "";
    document.getElementById("reComparisonChart").innerHTML = "";
    document.getElementById("reModelTabs").innerHTML = "";
    document.getElementById("reFoldTableBody").innerHTML = "";
    document.getElementById("reCmWrap").innerHTML = "";
    document.getElementById("rePerClassWrap").innerHTML = "";
    document.getElementById("reUnavailableList").innerHTML = "";
    document.getElementById("reLimitationsList").innerHTML = "";
    hideBanner(document.getElementById("researchEvalFeedback"));

    // Clear Temporal Model Evaluation dashboard state
    temporalEvalData = null;
    activeTemporalModelName = null;
    isTemporalEvalLoading = false;
    document.getElementById("teAsdStatusPill").textContent = "Research only";
    document.getElementById("teStatusPill").textContent = "Signed out";
    document.getElementById("teStatusPill").className = "status-pill pill-outline";
    document.getElementById("teStatusMessage").textContent = "Sign in to load model benchmark results.";
    document.getElementById("temporalEvalContent").hidden = true;
    document.getElementById("teLoadingRow").hidden = true;
    document.getElementById("teRetryRow").hidden = true;
    [
      "teOverviewGrid",
      "teLeadersGrid",
      "teComparisonChart",
      "teComparisonTableBody",
      "tePerClassMatrixWrap",
      "teSacDrCallout",
      "teModelTabs",
      "teCmWrap",
      "teParticipantStatsGrid",
      "teParticipantDistChart",
      "teLimitationsList",
      "teUnavailableList",
    ].forEach((id) => {
      const el = document.getElementById(id);
      if (el) el.innerHTML = "";
    });
    document.getElementById("teSelectedModelMeta").textContent = "";
    hideBanner(document.getElementById("temporalEvalFeedback"));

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
    sessionGeneration += 1;
    currentUser = null;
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

  // ---------------- ACCOUNT DROPDOWN & PROFILE ----------------

  const userMenuBtn = document.getElementById("userMenuBtn");
  const userMenuDropdown = document.getElementById("userMenuDropdown");
  const userMenuWrap = document.getElementById("userMenuWrap");

  function getUserMenuItems() {
    return userMenuDropdown ? Array.from(userMenuDropdown.querySelectorAll('[role="menuitem"]')) : [];
  }

  function closeUserMenu(returnFocus = false) {
    if (!userMenuDropdown || !userMenuBtn) return;
    userMenuDropdown.hidden = true;
    userMenuBtn.setAttribute("aria-expanded", "false");
    if (returnFocus) userMenuBtn.focus();
  }

  function openUserMenu(focusFirst = false) {
    if (!userMenuDropdown || !userMenuBtn || !currentUser) return;
    userMenuDropdown.hidden = false;
    userMenuBtn.setAttribute("aria-expanded", "true");
    if (focusFirst) {
      const items = getUserMenuItems();
      if (items.length) items[0].focus();
    }
  }

  if (userMenuBtn && userMenuDropdown) {
    userMenuBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      if (userMenuDropdown.hidden) {
        openUserMenu(false);
      } else {
        closeUserMenu(false);
      }
    });

    userMenuBtn.addEventListener("keydown", (e) => {
      if (e.key === "ArrowDown" || e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        openUserMenu(true);
      } else if (e.key === "ArrowUp") {
        e.preventDefault();
        openUserMenu(false);
        const items = getUserMenuItems();
        if (items.length) items[items.length - 1].focus();
      }
    });

    userMenuDropdown.addEventListener("keydown", (e) => {
      const items = getUserMenuItems();
      const idx = items.indexOf(document.activeElement);
      if (e.key === "Escape") {
        e.preventDefault();
        closeUserMenu(true);
      } else if (e.key === "ArrowDown") {
        e.preventDefault();
        if (items.length) items[(idx + 1) % items.length].focus();
      } else if (e.key === "ArrowUp") {
        e.preventDefault();
        if (items.length) items[(idx - 1 + items.length) % items.length].focus();
      } else if (e.key === "Home") {
        e.preventDefault();
        if (items.length) items[0].focus();
      } else if (e.key === "End") {
        e.preventDefault();
        if (items.length) items[items.length - 1].focus();
      }
    });

    userMenuDropdown.querySelectorAll("[data-menu-action]").forEach((item) => {
      item.addEventListener("click", () => {
        const action = item.dataset.menuAction;
        closeUserMenu(false);
        if (action === "profile") navigateTo("profileView");
        if (action === "settings") navigateTo("settingsView");
        if (action === "reports") navigateTo("reportsView");
        if (action === "logout") document.getElementById("logoutBtn").click();
      });
    });

    document.addEventListener("click", (e) => {
      if (userMenuWrap && !userMenuWrap.contains(e.target) && !userMenuDropdown.hidden) {
        closeUserMenu(false);
      }
    });
  }

  function formatExportLabel(code) {
    if (code === "pdf") return "PDF Report";
    if (code === "html") return "Printable HTML";
    if (code === "json") return "Structured JSON";
    return code || "—";
  }

  function renderProfileIdentity(user) {
    if (!user) return;
    const isDemo = Boolean(user.is_demo);
    document.getElementById("profileAvatarLg").textContent = initialsFromName(user.full_name);
    document.getElementById("profileFullName").textContent = user.full_name || "User";
    document.getElementById("profileEmail").textContent = user.email || "—";
    document.getElementById("profileEmailDetail").textContent = user.email || "—";
    const badge = document.getElementById("profileAccountBadge");
    badge.textContent = isDemo ? "Demo session" : "Local account";
    badge.className = isDemo ? "status-pill pill-warn" : "status-pill pill-indigo";
    document.getElementById("profileAccountType").textContent = isDemo
      ? "Local demo session (temporary)"
      : "Registered local account";
    const createdRaw = user.created_at_utc ? String(user.created_at_utc) : "";
    let createdText = "—";
    if (createdRaw) {
      const parsed = new Date(createdRaw);
      createdText = Number.isNaN(parsed.getTime())
        ? createdRaw.slice(0, 10)
        : parsed.toLocaleDateString(undefined, { year: "numeric", month: "short", day: "numeric" });
    }
    document.getElementById("profileCreatedAt").textContent = createdText;
    document.getElementById("profileExportFmt").textContent = formatExportLabel(user.preferred_export);
    document.getElementById("profileDemoNotice").hidden = !isDemo;
    document.getElementById("profileEditBtn").hidden = isDemo;
  }

  async function loadProfileView() {
    if (!currentUser) return;
    const gen = sessionGeneration;
    const fb = document.getElementById("profileFeedback");
    hideBanner(fb);
    renderProfileIdentity(currentUser);
    try {
      const [me, dash] = await Promise.all([
        apiJson("/api/v1/auth/me"),
        apiJson("/api/v1/dashboard"),
      ]);
      if (gen !== sessionGeneration || !currentUser) return;
      currentUser = me;
      document.getElementById("userInitialsBadge").textContent = initialsFromName(me.full_name);
      document.getElementById("userNameText").textContent = me.full_name;
      document.getElementById("userAuthModeText").textContent = me.is_demo ? "Demo session" : "Local account";
      renderProfileIdentity(me);
      document.getElementById("profileTotalAnalyses").textContent = String(dash.total_analyses ?? 0);
      document.getElementById("profileRecentCount").textContent = String((dash.recent_reports || []).length);
    } catch (err) {
      if (gen !== sessionGeneration) return;
      if (!handleAuthExpired(err)) {
        showBanner(fb, `Could not refresh profile details: ${err.message}`);
      }
    }
  }

  // ---------------- NAVIGATION & INTERNAL BACK STACK ----------------

  const internalBackBtn = document.getElementById("internalBackBtn");

  function syncBackButtonVisibility() {
    if (!internalBackBtn) return;
    internalBackBtn.hidden = !currentUser || currentPageId === "dashboardView";
  }

  function navigateTo(pageId, opts = {}) {
    const { fromBack = false, fromPopState = false, replace = false } = opts;
    if (!(pageId in PAGE_TITLES)) pageId = "dashboardView";

    const prevPageId = currentPageId;
    if (!fromBack && !fromPopState && !replace && prevPageId && prevPageId !== pageId) {
      if (navHistory[navHistory.length - 1] !== prevPageId) {
        navHistory.push(prevPageId);
      }
      if (navHistory.length > 30) navHistory.shift();
    }
    currentPageId = pageId;

    if (!fromPopState && currentUser) {
      try {
        const state = { asdPage: pageId };
        const hash = `#${pageId}`;
        if (replace) {
          window.history.replaceState(state, "", hash);
        } else if (prevPageId !== pageId || window.location.hash !== hash) {
          window.history.pushState(state, "", hash);
        }
      } catch { /* ignore restricted history contexts */ }
    }

    closeUserMenu(false);
    document.querySelectorAll(".sidebar-nav .nav-item").forEach((btn) => {
      const isActive = btn.dataset.page === pageId;
      btn.classList.toggle("active", isActive);
      if (isActive) {
        btn.setAttribute("aria-current", "page");
      } else {
        btn.removeAttribute("aria-current");
      }
    });
    document.querySelectorAll(".page-view").forEach((view) => {
      const match = view.id === pageId;
      view.classList.toggle("active", match);
      view.hidden = !match;
    });
    const [kicker, title] = PAGE_TITLES[pageId] || ["ASDInsight", "Workspace"];
    document.getElementById("headerKicker").textContent = kicker;
    document.getElementById("headerTitle").textContent = title;
    syncBackButtonVisibility();
    sidebar.classList.remove("open");
    const bd = document.getElementById("sidebarBackdrop");
    if (bd) bd.hidden = true;
    document.getElementById("mobileMenuBtn").setAttribute("aria-expanded", "false");

    if (pageId === "dashboardView") loadDashboard();
    if (pageId === "researchView") loadDatasets();
    if (pageId === "researchDemoView") {
      if (!(fromBack && researchActivityStatus)) loadResearchDemoPage();
    }
    if (pageId === "researchEvalView") loadResearchEvaluationPage();
    if (pageId === "temporalEvalView") loadTemporalEvaluationPage();
    if (pageId === "reportsView") loadPreviousReports();
    if (pageId === "profileView") loadProfileView();
    if (pageId === "settingsView") syncSettingsView();
  }

  function goBack() {
    if (!currentUser) return;
    let target = null;
    while (navHistory.length > 0) {
      const candidate = navHistory.pop();
      if (candidate && candidate !== currentPageId && candidate in PAGE_TITLES) {
        target = candidate;
        break;
      }
    }
    if (!target) target = "dashboardView";
    navigateTo(target, { fromBack: true, replace: true });
  }

  if (internalBackBtn) {
    internalBackBtn.addEventListener("click", goBack);
  }

  window.addEventListener("popstate", (e) => {
    if (!currentUser) return;
    const statePage = e.state && e.state.asdPage;
    const hashPage = (window.location.hash || "").replace(/^#/, "");
    const target = (statePage && statePage in PAGE_TITLES)
      ? statePage
      : (hashPage && hashPage in PAGE_TITLES)
        ? hashPage
        : "dashboardView";
    if (target !== currentPageId) {
      // Trim matching entry from local stack to prevent loop after browser back
      const idx = navHistory.lastIndexOf(target);
      if (idx >= 0) navHistory = navHistory.slice(0, idx);
      navigateTo(target, { fromPopState: true, fromBack: true });
    }
  });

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
    const isOpen = sidebar.classList.toggle("open");
    document.getElementById("mobileMenuBtn").setAttribute("aria-expanded", String(isOpen));
    const bd = document.getElementById("sidebarBackdrop");
    if (bd) bd.hidden = !isOpen;
  });

  const sidebarBackdrop = document.getElementById("sidebarBackdrop");
  if (sidebarBackdrop) {
    sidebarBackdrop.addEventListener("click", () => {
      sidebar.classList.remove("open");
      sidebarBackdrop.hidden = true;
      document.getElementById("mobileMenuBtn").setAttribute("aria-expanded", "false");
    });
  }

  const sidebarCollapseBtn = document.getElementById("sidebarCollapseBtn");
  if (sidebarCollapseBtn) {
    try {
      if (localStorage.getItem("asdinsight_sidebar_collapsed") === "1") {
        appShell.classList.add("sidebar-collapsed");
      }
    } catch { /* ignore storage restrictions */ }
    sidebarCollapseBtn.addEventListener("click", () => {
      const collapsed = appShell.classList.toggle("sidebar-collapsed");
      sidebarCollapseBtn.setAttribute("aria-label", collapsed ? "Expand sidebar" : "Collapse sidebar");
      try { localStorage.setItem("asdinsight_sidebar_collapsed", collapsed ? "1" : "0"); } catch { /* ignore */ }
    });
  }

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      if (userMenuDropdown && !userMenuDropdown.hidden) {
        closeUserMenu(true);
      }
      if (sidebar.classList.contains("open")) {
        sidebar.classList.remove("open");
        if (sidebarBackdrop) sidebarBackdrop.hidden = true;
        document.getElementById("mobileMenuBtn").setAttribute("aria-expanded", "false");
      }
    }
  });

  async function enterAuthenticatedApp(user) {
    currentUser = user;
    navHistory = [];
    currentPageId = "dashboardView";
    authPage.hidden = true;
    appShell.hidden = false;

    document.getElementById("userInitialsBadge").textContent = initialsFromName(user.full_name);
    document.getElementById("userNameText").textContent = user.full_name;
    document.getElementById("userAuthModeText").textContent = user.is_demo
      ? "Demo session"
      : "Local account";

    syncSettingsView();
    renderProfileIdentity(user);
    navigateTo("dashboardView", { replace: true });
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
    if (!currentUser) return;
    const gen = sessionGeneration;
    try {
      const data = await apiJson("/api/v1/dashboard");
      if (gen !== sessionGeneration) return;
      document.getElementById("welcomeUserHeading").textContent = "Movement Intelligence, Built for Research";
      document.getElementById("dashTotalAnalyses").textContent = String(data.total_analyses);
      document.getElementById("dashRecentCount").textContent = String(data.recent_reports.length);
      document.getElementById("dashIndicatorsSummary").textContent =
        `${data.behavioral_domains_core} Core + ${data.behavioral_domains_exploratory} Exploratory`;
      document.getElementById("dashModelDetail").textContent = data.model_status_detail;
      document.getElementById("dashDatasetCount").textContent =
        `${data.available_local_datasets} / ${data.total_registered_datasets} folders populated`;

      const modelPill = document.getElementById("headerModelPill");
      if (modelPill) {
        if (data.model_loaded) {
          modelPill.textContent = `Model Ready (${data.model_version || "loaded"})`;
          modelPill.className = "status-pill pill-seafoam";
        } else {
          modelPill.textContent = "Indicators Active · No Classifier Bundle";
          modelPill.className = "status-pill pill-warn";
        }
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

      // Independently fetch isolated MMASD research activity-recognition status & registry snapshot
      if (gen !== sessionGeneration || !currentUser) return;
      await loadResearchActivityStatus();
      if (gen !== sessionGeneration || !currentUser) return;
      loadDashboardResearchExtras();
    } catch (err) {
      if (gen !== sessionGeneration) return;
      if (!handleAuthExpired(err)) {
        showBanner(document.getElementById("dashboardFeedback"), `Could not load dashboard: ${err.message}`);
      }
    }
  }

  // ---------------- ISOLATED MMASD RESEARCH ACTIVITY DEMONSTRATION ----------------

  function setResearchDemoMode(mode) {
    researchDemoMode = mode === "json" ? "json" : "saved";
    const isSaved = researchDemoMode === "saved";
    document.getElementById("raTabSaved").classList.toggle("active", isSaved);
    document.getElementById("raTabSaved").setAttribute("aria-selected", String(isSaved));
    document.getElementById("raTabJson").classList.toggle("active", !isSaved);
    document.getElementById("raTabJson").setAttribute("aria-selected", String(!isSaved));
    document.getElementById("raSavedModePanel").hidden = !isSaved;
    document.getElementById("raJsonModePanel").hidden = isSaved;
    hideBanner(document.getElementById("researchActivityFeedback"));
    updateResearchPredictButtonState();
  }

  document.getElementById("raTabSaved").addEventListener("click", () => setResearchDemoMode("saved"));
  document.getElementById("raTabJson").addEventListener("click", () => setResearchDemoMode("json"));

  function isAnalysisDomainCompatible(item) {
    // Live MediaPipe video_upload outputs differ from MMASD ROMP 2D training preprocessing
    // (auto torso-length vs shoulder_width, 15 FPS vs assumed 30 FPS, active face/iris vs 0.0).
    return Boolean(item && item.eligible && item.input_type !== "video_upload");
  }

  function updateResearchPredictButtonState() {
    const btn = document.getElementById("raPredictBtn");
    if (!researchActivityStatus || !researchActivityStatus.available) {
      btn.disabled = true;
      return;
    }
    if (researchDemoMode === "saved") {
      const selId = document.getElementById("raReportSelect").value;
      const item = researchEligibleAnalyses.find((a) => a.analysis_id === selId);
      btn.disabled = !isAnalysisDomainCompatible(item);
    } else {
      btn.disabled = false;
    }
  }

  function formatClassLabel(name) {
    const tokens = String(name || "").split("_");
    if (tokens.length > 1 && tokens[tokens.length - 1].length <= 3 && /^[a-z]+$/i.test(tokens[tokens.length - 1])) {
      tokens.pop();
    }
    return tokens.map((t) => t.charAt(0).toUpperCase() + t.slice(1)).join(" ");
  }

  async function loadResearchDemoPage() {
    await loadResearchActivityStatus();
    if (researchActivityStatus && researchActivityStatus.available) {
      await loadResearchEligibleAnalyses();
    } else {
      const sel = document.getElementById("raReportSelect");
      if (sel) sel.innerHTML = '<option value="">— Research model unavailable —</option>';
      document.getElementById("raAnalysesEmptyState").hidden = true;
      document.getElementById("raSelectedAnalysisPanel").hidden = true;
      updateResearchPredictButtonState();
    }
  }

  async function loadResearchActivityStatus() {
    const asdPill = document.getElementById("raAsdStatusPill");
    const modelPill = document.getElementById("raModelStatusPill");
    const dashAsdPill = document.getElementById("dashRaAsdStatusPill");
    const dashModelPill = document.getElementById("dashRaModelStatusPill");
    const msgEl = document.getElementById("raStatusMessage");
    const metaGrid = document.getElementById("raMetadataGrid");
    const overfitBox = document.getElementById("raOverfitCallout");
    const overfitText = document.getElementById("raOverfitText");
    const classesWrap = document.getElementById("raClassesWrap");
    const limList = document.getElementById("raLimitationsList");
    const discEl = document.getElementById("raDisclaimerText");
    const tmplBtn = document.getElementById("raLoadTemplateBtn");

    const gen = sessionGeneration;
    try {
      const st = await apiJson("/api/v1/research/activity/status");
      if (gen !== sessionGeneration) return;
      researchActivityStatus = st;
      const asdLabel = st.asd_diagnostic_model_status === "unavailable"
        ? "Research only"
        : "Model loaded";
      const asdClass = `status-pill ${st.asd_diagnostic_model_status === "unavailable" ? "pill-outline" : "pill-seafoam"}`;
      asdPill.textContent = asdLabel;
      asdPill.className = asdClass;
      dashAsdPill.textContent = asdLabel;
      dashAsdPill.className = asdClass;

      const modelLabel = st.available
        ? "Offline model ready"
        : "Offline model unavailable";
      const modelClass = `status-pill ${st.available ? "pill-seafoam" : "pill-danger"}`;
      modelPill.textContent = modelLabel;
      modelPill.className = modelClass;
      dashModelPill.textContent = modelLabel;
      dashModelPill.className = modelClass;

      msgEl.textContent = st.status_message;
      discEl.textContent = st.disclaimer;
      limList.innerHTML = (st.limitations || []).map((l) => `<li>${esc(l)}</li>`).join("");
      classesWrap.innerHTML = (st.classes || [])
        .map((c) => `<span class="class-chip" title="${esc(c)}">${esc(formatClassLabel(c))}</span>`)
        .join("");

      if (st.available && st.provenance) {
        const prov = st.provenance;
        const ev = prov.evaluation_summary || {};
        const fmt = (v, d = 4) => (v !== null && v !== undefined ? Number(v).toFixed(d) : "N/A");
        const cvStr = ev.cv_macro_f1_mean !== null && ev.cv_macro_f1_mean !== undefined
          ? `${fmt(ev.cv_macro_f1_mean)} ± ${fmt(ev.cv_macro_f1_std || 0)}`
          : "N/A";
        const chips = [
          ["Dataset / Modality", `${prov.dataset_source} · ROMP 2D`],
          ["Selected Baseline", prettyModelName(prov.model_name)],
          ["Sample / Participants", `${ev.num_valid_records ?? "N/A"} clips · ${ev.num_participants ?? "N/A"} participants`],
          ["Classes / Features", `${(st.classes || []).length} classes · ${st.expected_feature_count} features`],
          ["OOF Macro-F1", fmt(ev.oof_macro_f1)],
          ["OOF Balanced Accuracy", fmt(ev.oof_balanced_accuracy)],
          ["Training Macro-F1", fmt(ev.training_macro_f1_mean)],
          ["CV Macro-F1 (5-fold)", cvStr],
          ["Generalization Gap", fmt(ev.overfitting_gap_macro_f1)],
          ["Model Version", `v${prov.feature_schema_version} baseline`],
        ];
        metaGrid.innerHTML = chips
          .map(([lbl, val]) => `<div class="qa-chip"><span>${esc(lbl)}</span><strong>${esc(val)}</strong></div>`)
          .join("");
        metaGrid.hidden = false;

        if (ev.overfitting_gap_macro_f1 !== null && ev.overfitting_gap_macro_f1 !== undefined) {
          overfitText.textContent =
            `In the original v1 baseline (110 clips, 31 participants), Training Macro-F1 was ${fmt(ev.training_macro_f1_mean)} versus Out-of-fold Macro-F1 of ${fmt(ev.oof_macro_f1)} — a gap of ${fmt(ev.overfitting_gap_macro_f1)} (${(Number(ev.overfitting_gap_macro_f1) * 100).toFixed(2)} percentage points). This reflects limited generalization on the small 110-clip subset and does not describe the full-cohort benchmark models shown in Model Evaluation.`;
          overfitBox.hidden = false;
        } else {
          overfitBox.hidden = true;
        }
        tmplBtn.disabled = false;
      } else {
        metaGrid.innerHTML = "";
        metaGrid.hidden = true;
        overfitBox.hidden = true;
        tmplBtn.disabled = true;
      }
      updateResearchPredictButtonState();
    } catch (err) {
      if (gen !== sessionGeneration) return;
      if (handleAuthExpired(err)) return;
      researchActivityStatus = null;
      modelPill.textContent = "Status unavailable";
      modelPill.className = "status-pill pill-danger";
      dashModelPill.textContent = "Status unavailable";
      dashModelPill.className = "status-pill pill-danger";
      msgEl.textContent = `Could not inspect research model status: ${err.message}`;
      metaGrid.hidden = true;
      overfitBox.hidden = true;
      tmplBtn.disabled = true;
      updateResearchPredictButtonState();
    }
  }

  async function loadResearchEligibleAnalyses() {
    const sel = document.getElementById("raReportSelect");
    const emptyBox = document.getElementById("raAnalysesEmptyState");
    const detailPanel = document.getElementById("raSelectedAnalysisPanel");
    const fb = document.getElementById("researchActivityFeedback");
    hideBanner(fb);
    sel.innerHTML = '<option value="">Loading your analyses...</option>';
    try {
      const items = await apiJson("/api/v1/research/activity/analyses");
      researchEligibleAnalyses = Array.isArray(items) ? items : [];
      if (!researchEligibleAnalyses.length) {
        sel.innerHTML = '<option value="">— No saved analyses available —</option>';
        emptyBox.hidden = false;
        detailPanel.hidden = true;
        updateResearchPredictButtonState();
        return;
      }
      emptyBox.hidden = true;
      const prev = sel.value;
      sel.innerHTML = researchEligibleAnalyses.map((item) => {
        const tag = item.input_type === "video_upload"
          ? "Incompatible · MediaPipe ≠ ROMP 2D"
          : (item.eligible
            ? (item.will_use_median_imputation ? "Eligible · Imputed" : "Eligible")
            : "Ineligible");
        const label = `${item.source_filename || item.analysis_id} [${tag} · ${item.finite_feature_count}/${item.expected_feature_count}]`;
        return `<option value="${esc(item.analysis_id)}">${esc(label)}</option>`;
      }).join("");
      if (prev && researchEligibleAnalyses.some((a) => a.analysis_id === prev)) {
        sel.value = prev;
      }
      renderSelectedAnalysisEligibility(sel.value);
      updateResearchPredictButtonState();
    } catch (err) {
      if (handleAuthExpired(err)) return;
      researchEligibleAnalyses = [];
      sel.innerHTML = '<option value="">— Unable to load analyses —</option>';
      detailPanel.hidden = true;
      showBanner(fb, `Could not load saved analyses: ${err.message}`);
      updateResearchPredictButtonState();
    }
  }

  function renderSelectedAnalysisEligibility(analysisId) {
    const panel = document.getElementById("raSelectedAnalysisPanel");
    const item = researchEligibleAnalyses.find((a) => a.analysis_id === analysisId);
    if (!item) {
      panel.hidden = true;
      return;
    }
    document.getElementById("raSelectedTitle").textContent =
      `Feature Check: ${item.source_filename || item.analysis_id}`;
    const pill = document.getElementById("raSelectedEligibilityPill");
    const compatWarn = document.getElementById("raSelectedCompatWarning");
    const feats = item.available_features || {};
    const hasActiveFaceIris =
      (Number(feats.gaze_head__valid_face_frame_ratio || 0) > 0) ||
      (Number(feats.gaze_head__iris_available_ratio || 0) > 0);
    if (item.input_type === "video_upload") {
      pill.textContent = "Incompatible Domain (MediaPipe ≠ ROMP 2D)";
      pill.className = "status-pill pill-danger";
      compatWarn.textContent =
        "Video movement measurements are supported. Activity classification currently requires compatible research skeleton data" +
        (hasActiveFaceIris ? " (this clip includes active face and iris ratios absent in training)." : ".");
      compatWarn.hidden = false;
    } else if (item.eligible && !item.will_use_median_imputation) {
      pill.textContent = "Eligible (Complete)";
      pill.className = "status-pill pill-seafoam";
      compatWarn.hidden = !hasActiveFaceIris;
      if (hasActiveFaceIris) {
        compatWarn.textContent =
          "Domain caution: this skeleton input includes non-zero face/iris ratios, whereas all 110 MMASD ROMP 2D training clips had 0.0 for face/iris/audio features.";
      }
    } else if (item.eligible) {
      pill.textContent = `Eligible (${item.missing_feature_count} Imputed)`;
      pill.className = "status-pill pill-warn";
      compatWarn.hidden = !hasActiveFaceIris;
      if (hasActiveFaceIris) {
        compatWarn.textContent =
          "Domain caution: this skeleton input includes non-zero face/iris ratios, whereas all 110 MMASD ROMP 2D training clips had 0.0 for face/iris/audio features.";
      }
    } else {
      pill.textContent = "Ineligible";
      pill.className = "status-pill pill-danger";
      compatWarn.hidden = true;
      compatWarn.textContent = "";
    }
    document.getElementById("raSelectedReason").textContent = item.eligibility_reason;

    const tbody = document.getElementById("raFeatureInspectorBody");
    const keys = Object.keys(item.available_features || {}).sort();
    tbody.innerHTML = keys.map((k) => {
      const val = item.available_features[k];
      const isOk = val !== null && val !== undefined;
      return `
        <tr>
          <td><code>${esc(k)}</code></td>
          <td class="${isOk ? "feat-status-ok" : "feat-status-miss"}">${isOk ? "Finite" : "Missing (median-imputed)"}</td>
          <td>${isOk ? esc(Number(val).toFixed(4)) : "—"}</td>
        </tr>`;
    }).join("");
    panel.hidden = false;
  }

  document.getElementById("raReportSelect").addEventListener("change", (e) => {
    renderSelectedAnalysisEligibility(e.target.value);
    updateResearchPredictButtonState();
  });

  document.getElementById("raRefreshAnalysesBtn").addEventListener("click", () => {
    if (researchActivityStatus && researchActivityStatus.available) {
      loadResearchEligibleAnalyses();
    } else {
      loadResearchDemoPage();
    }
  });

  document.getElementById("raLoadTemplateBtn").addEventListener("click", () => {
    if (!researchActivityStatus || !researchActivityStatus.expected_feature_names) return;
    const obj = {};
    for (const key of researchActivityStatus.expected_feature_names) {
      obj[key] = null;
    }
    document.getElementById("raFeaturesInput").value = JSON.stringify(obj, null, 2);
  });

  document.getElementById("researchActivityForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const fb = document.getElementById("researchActivityFeedback");
    const resBox = document.getElementById("researchActivityResultBox");
    const btn = document.getElementById("raPredictBtn");
    const loadingNote = document.getElementById("raLoadingNote");
    hideBanner(fb);
    resBox.hidden = true;

    let payload;
    if (researchDemoMode === "saved") {
      const selectedReportId = document.getElementById("raReportSelect").value.trim();
      const item = researchEligibleAnalyses.find((a) => a.analysis_id === selectedReportId);
      if (!selectedReportId || !item) {
        showBanner(fb, "Select one of your saved analyses first, or switch to Paste Feature JSON.");
        return;
      }
      if (!item.eligible) {
        showBanner(fb, `Selected analysis is not eligible: ${item.eligibility_reason}`);
        return;
      }
      if (!isAnalysisDomainCompatible(item)) {
        showBanner(
          fb,
          "Prediction blocked: live MediaPipe video_upload analyses are incompatible with the MMASD ROMP 2D research model (normalization, FPS, and modality mismatch)."
        );
        return;
      }
      payload = { analysis_id: selectedReportId };
    } else {
      const rawJson = document.getElementById("raFeaturesInput").value.trim();
      if (!rawJson) {
        showBanner(fb, "Paste a structured 27-feature JSON payload first (or click Load Null Feature Template).");
        return;
      }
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
    }

    btn.disabled = true;
    loadingNote.hidden = false;
    try {
      const pred = await apiJson("/api/v1/research/activity/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      renderResearchActivityPrediction(pred);
      showBanner(fb, "Activity prediction completed.", false);
    } catch (err) {
      if (!handleAuthExpired(err)) {
        showBanner(fb, `Activity prediction unavailable: ${err.message}`);
      }
    } finally {
      loadingNote.hidden = true;
      updateResearchPredictButtonState();
    }
  });

  function renderResearchActivityPrediction(pred) {
    const resBox = document.getElementById("researchActivityResultBox");
    document.getElementById("raPredictedHeading").textContent =
      `Predicted Activity: ${pred.predicted_class_label} (${pred.predicted_class})`;

    const iq = pred.input_quality;
    const prov = pred.provenance;
    const impBox = document.getElementById("raImputationWarningBox");
    const impText = document.getElementById("raImputationWarningText");
    if (iq.imputed_feature_count > 0) {
      impText.textContent =
        `${iq.imputed_feature_count} of ${iq.expected_feature_count} expected features were missing and replaced with training-set medians via SimpleImputer(strategy='median'). Prediction reliability is reduced when imputation is used.`;
      impBox.hidden = false;
    } else {
      impText.textContent = "";
      impBox.hidden = true;
    }

    const metaChips = [
      ["Predicted Activity (Est.)", pred.predicted_class_label],
      ["Uncalibrated Probability (Not Confidence)", Number(pred.top_probability).toFixed(4)],
      ["Input Quality", `${iq.finite_feature_count}/${iq.expected_feature_count} finite (${iq.quality_status})`],
      ["Missing / Imputed", `${iq.missing_feature_count} / ${iq.imputed_feature_count}`],
      ["Provenance", `${prov.dataset_source} · ${prov.model_version}`],
      ["Artifact ID / Schema", `${prov.artifact_id} · v${prov.feature_schema_version}`],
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

  // ---------------- RESEARCH EVALUATION DASHBOARD ----------------

  function prettyModelName(name) {
    const map = {
      random_forest: "Random Forest",
      logistic_regression: "Logistic Regression",
      svm_rbf: "SVM (RBF)",
    };
    return map[name] || prettyName(name);
  }

  async function loadResearchEvaluationPage() {
    const fb = document.getElementById("researchEvalFeedback");
    const content = document.getElementById("researchEvalContent");
    const asdPill = document.getElementById("reAsdStatusPill");
    const statusPill = document.getElementById("reEvalStatusPill");
    const msgEl = document.getElementById("reStatusMessage");
    hideBanner(fb);

    try {
      const data = await apiJson("/api/v1/research/activity/evaluation");
      researchEvalData = data;
      asdPill.textContent = data.asd_diagnostic_model_status === "unavailable"
        ? "Research only"
        : "Model loaded";
      asdPill.className = `status-pill ${data.asd_diagnostic_model_status === "unavailable" ? "pill-outline" : "pill-seafoam"}`;

      if (!data.available) {
        statusPill.textContent = "Unavailable";
        statusPill.className = "status-pill pill-danger";
        msgEl.textContent = data.status_message;
        content.hidden = true;
        return;
      }

      statusPill.textContent = "Legacy v1 results";
      statusPill.className = "status-pill pill-seafoam";
      msgEl.textContent = data.status_message;
      document.getElementById("reDisclaimerText").textContent = data.disclaimer;
      document.getElementById("reArtifactBadge").textContent = "Legacy v1 baseline";

      // A. Experiment overview
      const overviewChips = [
        ["Dataset", data.dataset_source],
        ["Representation", `ROMP 2D (${data.usable_feature_count ?? "?"} features)`],
        ["Clips", String(data.num_clips ?? "N/A")],
        ["Participants", String(data.num_participants ?? "N/A")],
        ["Activity Classes", String(data.num_classes ?? "N/A")],
        ["Validation Split", "5-Fold Grouped CV"],
        ["Grouping", "By participant"],
        ["Target", "Activity class"],
      ];
      document.getElementById("reOverviewGrid").innerHTML = overviewChips
        .map(([lbl, val]) => `<div class="qa-chip"><span>${esc(lbl)}</span><strong>${esc(val)}</strong></div>`)
        .join("");

      const models = data.models || [];
      const selected = models.find((m) => m.is_selected) || models[0];
      if (!selected) {
        showBanner(fb, "Evaluation file contained no model result entries.");
        content.hidden = true;
        return;
      }

      const fmt = (v, d = 4) => (v !== null && v !== undefined ? Number(v).toFixed(d) : "Unavailable");
      document.getElementById("reSelectedModelBadge").textContent = `Selected: ${prettyModelName(selected.model_name)}`;
      document.getElementById("reMetricsHeading").textContent =
        `Training vs. Cross-Validation vs. Out-of-Fold Metrics (${prettyModelName(selected.model_name)})`;

      const cvText = selected.cv_macro_f1_mean !== null && selected.cv_macro_f1_mean !== undefined
        ? `${fmt(selected.cv_macro_f1_mean)} ± ${fmt(selected.cv_macro_f1_std || 0)}`
        : "Unavailable";
      const metricCards = [
        {
          label: "OOF Macro-F1 (Unseen)",
          value: fmt(selected.oof_macro_f1),
          desc: "Average F1 across all 11 activities on pooled unseen-participant predictions.",
          warn: false,
        },
        {
          label: "OOF Balanced Accuracy",
          value: fmt(selected.oof_balanced_accuracy),
          desc: "Average recall across all 11 classes.",
          warn: false,
        },
        {
          label: "CV Macro-F1 (5-Fold)",
          value: cvText,
          desc: "Mean ± standard deviation across 5 participant-grouped folds.",
          warn: false,
        },
        {
          label: "Training Macro-F1 (Seen)",
          value: fmt(selected.training_macro_f1_mean),
          desc: "Fit on seen training clips rather than unseen participants.",
          warn: true,
        },
        {
          label: "Generalization Gap",
          value: fmt(selected.overfitting_gap_macro_f1),
          desc: "Training Macro-F1 minus out-of-fold Macro-F1.",
          warn: true,
        },
      ];
      document.getElementById("reMetricCardsGrid").innerHTML = metricCards.map((c) => `
        <div class="eval-metric-card ${c.warn ? "warn-accent" : ""}">
          <span class="em-label">${esc(c.label)}</span>
          <span class="em-value">${esc(c.value)}</span>
          <p class="em-desc">${esc(c.desc)}</p>
        </div>
      `).join("");

      const ovBox = document.getElementById("reOverfitCallout");
      if (selected.overfitting_gap_macro_f1 !== null && selected.overfitting_gap_macro_f1 !== undefined) {
        document.getElementById("reOverfitText").textContent =
          `The original ${prettyModelName(selected.model_name)} v1 baseline scored ${fmt(selected.training_macro_f1_mean)} on training folds vs. ${fmt(selected.oof_macro_f1)} on unseen out-of-fold participants (gap = ${fmt(selected.overfitting_gap_macro_f1)}, ${(Number(selected.overfitting_gap_macro_f1) * 100).toFixed(2)} percentage points). This small-sample baseline reflects limited generalization and is distinct from the optimized full-cohort models in Model Evaluation.`;
        ovBox.hidden = false;
      } else {
        ovBox.hidden = true;
      }

      // Baseline comparison bars
      document.getElementById("reComparisonChart").innerHTML = models.map((m) => {
        const pct = (v) => (v !== null && v !== undefined ? Math.min(100, Math.round(Number(v) * 100)) : 0);
        return `
          <div class="comp-group">
            <div class="comp-group-head">${esc(prettyModelName(m.model_name))}${m.is_selected ? " · Selected Baseline" : ""}</div>
            <div class="eval-bar-row"><span>Training</span><div class="bar-track"><div class="eval-bar-fill-train" style="width:${pct(m.training_macro_f1_mean)}%"></div></div><strong>${esc(fmt(m.training_macro_f1_mean))}</strong></div>
            <div class="eval-bar-row"><span>CV Mean</span><div class="bar-track"><div class="eval-bar-fill-cv" style="width:${pct(m.cv_macro_f1_mean)}%"></div></div><strong>${esc(fmt(m.cv_macro_f1_mean))}</strong></div>
            <div class="eval-bar-row"><span>OOF</span><div class="bar-track"><div class="eval-bar-fill-oof" style="width:${pct(m.oof_macro_f1)}%"></div></div><strong>${esc(fmt(m.oof_macro_f1))}</strong></div>
          </div>`;
      }).join("");

      // Model switcher tabs for C & D
      activeEvalModelName = selected.model_name;
      renderEvalModelTabs(models);
      renderSelectedEvalModelDetail(activeEvalModelName);

      // F. Unavailable & Limitations
      document.getElementById("reUnavailableList").innerHTML = (data.unavailable_artifacts || [])
        .map((item) => `<li>${esc(item)}</li>`)
        .join("");
      document.getElementById("reLimitationsList").innerHTML = (data.limitations || [])
        .map((item) => `<li>${esc(item)}</li>`)
        .join("");

      content.hidden = false;
    } catch (err) {
      if (!handleAuthExpired(err)) {
        statusPill.textContent = "Evaluation: Load Error";
        statusPill.className = "status-pill pill-danger";
        msgEl.textContent = "Unable to load evaluation metrics.";
        content.hidden = true;
        showBanner(fb, `Could not load research evaluation: ${err.message}`);
      }
    }
  }

  function renderEvalModelTabs(models) {
    const wrap = document.getElementById("reModelTabs");
    wrap.innerHTML = models.map((m) => `
      <button type="button" class="seg-btn ${m.model_name === activeEvalModelName ? "active" : ""}" data-eval-model="${esc(m.model_name)}" role="tab" aria-selected="${String(m.model_name === activeEvalModelName)}">
        ${esc(prettyModelName(m.model_name))}${m.is_selected ? " ★" : ""}
      </button>
    `).join("");
    wrap.querySelectorAll("[data-eval-model]").forEach((btn) => {
      btn.addEventListener("click", () => {
        activeEvalModelName = btn.dataset.evalModel;
        renderEvalModelTabs(models);
        renderSelectedEvalModelDetail(activeEvalModelName);
      });
    });
  }

  function renderSelectedEvalModelDetail(modelName) {
    if (!researchEvalData || !researchEvalData.models) return;
    const m = researchEvalData.models.find((x) => x.model_name === modelName);
    if (!m) return;

    // 5-fold table
    const f1Folds = m.cv_macro_f1_per_fold || [];
    const balFolds = m.cv_balanced_accuracy_per_fold || [];
    const nFolds = Math.max(f1Folds.length, balFolds.length);
    const foldBody = document.getElementById("reFoldTableBody");
    foldBody.innerHTML = nFolds
      ? Array.from({ length: nFolds }, (_, i) => `
          <tr>
            <td>Fold ${i + 1}</td>
            <td>${f1Folds[i] !== undefined ? Number(f1Folds[i]).toFixed(4) : "Unavailable"}</td>
            <td>${balFolds[i] !== undefined ? Number(balFolds[i]).toFixed(4) : "Unavailable"}</td>
          </tr>
        `).join("")
      : "<tr><td colspan='3' class='muted'>Per-fold scores unavailable.</td></tr>";

    // C. Genuine Confusion Matrix
    const cm = m.confusion_matrix;
    const cmNote = document.getElementById("reCmNote");
    const cmLegend = document.getElementById("reCmLegend");
    const cmWrap = document.getElementById("reCmWrap");
    cmNote.textContent = cm.available
      ? `${cm.note} Numbered columns 1–${cm.labels.length} match the numbered activity rows (for touch/mobile readability).`
      : cm.note;

    if (!cm.available || !cm.matrix || !cm.matrix.length) {
      cmLegend.hidden = true;
      cmWrap.innerHTML = `<div class="empty-state-box"><p class="small muted">${esc(cm.note)}</p></div>`;
    } else {
      const flatMax = Math.max(1, ...cm.matrix.flat());
      document.getElementById("reCmMaxLabel").textContent = String(flatMax);
      cmLegend.hidden = false;
      const shortLabels = cm.display_labels.map((lbl, idx) => `${idx + 1}. ${lbl}`);
      const headerRow = cm.display_labels
        .map((lbl, idx) => `<th title="Predicted: ${esc(cm.labels[idx])}">${idx + 1}</th>`)
        .join("");
      const bodyRows = cm.matrix.map((row, r) => {
        const cells = row.map((count, c) => {
          const ratio = count / flatMax;
          const alpha = count === 0 ? 0.04 : 0.14 + ratio * 0.86;
          const bg = `rgba(22, 78, 86, ${alpha.toFixed(2)})`;
          const fg = ratio > 0.55 ? "#FFFFFF" : "#1D2A30";
          const diagCls = r === c ? "cm-cell-diag" : "";
          return `<td class="${diagCls}" style="background:${bg};color:${fg}" title="True: ${esc(cm.display_labels[r])} (${esc(cm.labels[r])}) → Predicted: ${esc(cm.display_labels[c])} (${esc(cm.labels[c])}) | Count: ${count}">${count}</td>`;
        }).join("");
        return `<tr><th class="cm-sticky-col" title="${esc(cm.labels[r])}">${esc(shortLabels[r])}</th>${cells}</tr>`;
      }).join("");
      cmWrap.innerHTML = `
        <table class="cm-table" aria-label="Out-of-fold confusion matrix for ${esc(prettyModelName(m.model_name))}">
          <thead><tr><th class="cm-sticky-col">True \\ Pred</th>${headerRow}</tr></thead>
          <tbody>${bodyRows}</tbody>
        </table>
      `;
    }

    // D. Class-Wise Metrics (derived strictly from saved CM)
    document.getElementById("rePerClassNote").textContent = m.per_class_metrics_source;
    const pcWrap = document.getElementById("rePerClassWrap");
    const rows = m.per_class_metrics || [];
    if (!rows.length) {
      pcWrap.innerHTML = `<div class="empty-state-box"><p class="small muted">${esc(m.per_class_metrics_source)}</p></div>`;
    } else {
      pcWrap.innerHTML = `
        <table class="data-table compact-table">
          <thead>
            <tr>
              <th>Activity Class</th>
              <th>Support</th>
              <th>Predicted</th>
              <th>TP</th>
              <th>Precision</th>
              <th>Recall</th>
              <th>F1-Score</th>
            </tr>
          </thead>
          <tbody>
            ${rows.map((r) => {
              const pct = Math.min(100, Math.round(Number(r.f1_score) * 100));
              return `
                <tr>
                  <td title="${esc(r.class_name)}"><strong>${esc(r.display_label)}</strong><div class="muted small"><code>${esc(r.class_name)}</code></div></td>
                  <td>${r.support}</td>
                  <td>${r.predicted_count}</td>
                  <td>${r.true_positives}</td>
                  <td>${Number(r.precision).toFixed(4)}</td>
                  <td>${Number(r.recall).toFixed(4)}</td>
                  <td>
                    <div class="pc-f1-bar">
                      <div class="bar-track" style="flex:1"><div class="bar-pos" style="width:${pct}%"></div></div>
                      <strong>${Number(r.f1_score).toFixed(4)}</strong>
                    </div>
                  </td>
                </tr>`;
            }).join("")}
          </tbody>
        </table>
      `;
    }
  }

  // ---------------- VIDEO UPLOAD, QA & STAGE PROGRESS ----------------

  function setUploadControlsBusy(busy) {
    const removeBtn = document.getElementById("removeVideoBtn");
    videoFileInput.disabled = busy;
    if (removeBtn) removeBtn.disabled = busy;
    quickQaBtn.disabled = busy || !selectedVideoFile;
    startAnalysisBtn.disabled = busy || !selectedVideoFile;
  }

  function setProgressBar(pct, mode = "upload") {
    const wrap = document.getElementById("uploadProgressWrap");
    const bar = document.getElementById("uploadProgressBar");
    const clamped = Math.max(0, Math.min(100, Math.round(pct)));
    wrap.setAttribute("aria-valuenow", String(clamped));
    bar.style.width = `${clamped}%`;
    bar.classList.remove("is-processing", "is-error");
    if (mode === "processing") bar.classList.add("is-processing");
    if (mode === "error") bar.classList.add("is-error");
  }

  function clearSelectedVideo() {
    if (activeUploadXhr) {
      activeUploadXhr.abort();
      activeUploadXhr = null;
    }
    isUploadInFlight = false;
    isQaInFlight = false;
    selectedVideoFile = null;
    videoFileInput.value = "";
    if (previewObjectUrl) {
      URL.revokeObjectURL(previewObjectUrl);
      previewObjectUrl = null;
    }
    videoPreviewPlayer.removeAttribute("src");
    videoPreviewPlayer.load();
    selectedVideoPanel.hidden = true;
    document.getElementById("preQaLoadingRow").hidden = true;
    preQaResultBox.hidden = true;
    document.getElementById("preQaSummaryText").textContent = "";
    document.getElementById("preQaChecksWrap").innerHTML = "";
    document.getElementById("preQaChecksWrap").hidden = true;
    processingStepperBox.hidden = true;
    document.getElementById("processingActionsRow").hidden = true;
    document.getElementById("cancelUploadBtn").hidden = true;
    document.getElementById("retryAnalysisBtn").hidden = true;
    document.getElementById("replaceAfterErrorBtn").hidden = true;
    setProgressBar(0, "upload");
    setUploadControlsBusy(false);
    hideBanner(videoUploadFeedback);
  }

  function handleVideoSelection(file) {
    if (isUploadInFlight || isQaInFlight) return;
    hideBanner(videoUploadFeedback);
    document.getElementById("preQaLoadingRow").hidden = true;
    preQaResultBox.hidden = true;
    document.getElementById("preQaChecksWrap").hidden = true;
    processingStepperBox.hidden = true;
    document.getElementById("processingActionsRow").hidden = true;
    setProgressBar(0, "upload");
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

  const QA_CHECK_LABELS = {
    video_duration: "Video Duration",
    min_resolution: "Resolution",
    min_fps: "Frame Rate (FPS)",
    frame_decode_integrity: "Frame Decode Integrity",
    brightness: "Brightness / Lighting",
    sharpness_blur: "Sharpness / Focus",
    landmark_coverage: "Landmark Coverage",
    subject_coverage: "Subject Coverage",
    face_coverage: "Face Coverage",
    pose_coverage: "Pose Coverage",
    consecutive_missing_frames: "Continuous Tracking",
  };

  function formatQaCheckLabel(name) {
    return QA_CHECK_LABELS[name] || prettyName(name);
  }

  function qaRemediationHint(check) {
    if (check.passed && check.severity !== "warning") return "";
    const hints = {
      video_duration: "Record or trim the clip to stay within the allowed duration range (typically 10–180 s).",
      min_resolution: "Use a higher-resolution camera or avoid heavy messaging-app compression.",
      min_fps: "Record at 15–30 FPS for reliable movement timing.",
      frame_decode_integrity: "Re-export the file as standard H.264 MP4; some frames could not be read cleanly.",
      brightness: "Adjust room lighting so the subject is evenly lit without harsh backlight or overexposure.",
      sharpness_blur: "Stabilize the camera on a tripod, avoid fast panning, and keep the lens in focus.",
      subject_coverage: "Keep the subject fully inside the camera frame throughout the recording.",
      face_coverage: "Position the camera near eye level so the face stays clearly visible when looking forward.",
      pose_coverage: "Step back slightly so shoulders, elbows, wrists, and hips remain visible.",
      consecutive_missing_frames: "Avoid long occlusions or the subject leaving the frame for extended periods.",
    };
    return hints[check.name] || "Review this video condition before relying on downstream indicators.";
  }

  function renderQaChecksTable(containerEl, checks) {
    if (!containerEl) return;
    if (!Array.isArray(checks) || !checks.length) {
      containerEl.innerHTML = "";
      containerEl.hidden = true;
      return;
    }
    const rowsHtml = checks.map((chk) => {
      const isFail = !chk.passed && chk.severity === "error";
      const isWarn = chk.severity === "warning" || (!chk.passed && chk.severity !== "error");
      const rowCls = isFail ? "qa-row-fail" : (isWarn ? "qa-row-warn" : "");
      const pillCls = isFail ? "pill-danger" : (isWarn ? "pill-warn" : "pill-seafoam");
      const pillTxt = isFail ? "FAIL" : (isWarn ? "WARN" : "PASS");
      const measured = chk.measured_value === null || chk.measured_value === undefined
        ? "—"
        : String(chk.measured_value);
      const thresh = chk.threshold || "—";
      const hint = qaRemediationHint(chk);
      return `
        <tr class="${rowCls}">
          <td><strong>${esc(formatQaCheckLabel(chk.name))}</strong></td>
          <td><span class="status-pill ${pillCls}">${pillTxt}</span></td>
          <td><code>${esc(measured)}</code></td>
          <td><code>${esc(thresh)}</code></td>
          <td>
            <div>${esc(chk.message)}</div>
            ${hint ? `<div class="qa-remediation">Suggested fix: ${esc(hint)}</div>` : ""}
          </td>
        </tr>`;
    }).join("");
    containerEl.innerHTML = `
      <table class="data-table qa-checks-table">
        <thead>
          <tr>
            <th>Check</th>
            <th>Status</th>
            <th>Measured</th>
            <th>Expected</th>
            <th>Details</th>
          </tr>
        </thead>
        <tbody>${rowsHtml}</tbody>
      </table>`;
    containerEl.hidden = false;
  }

  function qaSummarySentence(qa) {
    const checks = Array.isArray(qa.checks) ? qa.checks : [];
    const failedCount = checks.filter((c) => !c.passed && c.severity === "error").length;
    const warnCount = checks.filter((c) => c.severity === "warning").length;
    if (!qa.passed) {
      return `Failed ${failedCount || qa.failure_reasons.length || 1} required quality check${failedCount === 1 ? "" : "s"}. Review the highlighted rows below before running full analysis.`;
    }
    if (warnCount > 0 || qa.status === "warning") {
      return `Passed required checks with ${warnCount || qa.warnings.length || 1} warning${warnCount === 1 ? "" : "s"}. You can continue, though indicator reliability may be reduced.`;
    }
    return `All ${checks.length} evaluated technical checks passed. Ready for behavioral landmark extraction.`;
  }

  quickQaBtn.addEventListener("click", async () => {
    if (!selectedVideoFile || isQaInFlight || isUploadInFlight) return;
    isQaInFlight = true;
    hideBanner(videoUploadFeedback);
    preQaResultBox.hidden = true;
    const loadingRow = document.getElementById("preQaLoadingRow");
    loadingRow.hidden = false;
    setUploadControlsBusy(true);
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
      isQaInFlight = false;
      loadingRow.hidden = true;
      setUploadControlsBusy(false);
      quickQaBtn.textContent = "Run Video Quality Check";
    }
  });

  function renderPreQaResult(qaRes) {
    preQaResultBox.hidden = false;
    const qa = qaRes.qa_report;
    const badge = document.getElementById("preQaStatusBadge");
    if (!qa.passed) {
      badge.textContent = "QA FAILED — REVIEW CHECKS";
      badge.className = "status-pill pill-danger";
    } else if (qa.status === "warning") {
      badge.textContent = "QA PASSED WITH WARNINGS";
      badge.className = "status-pill pill-warn";
    } else {
      badge.textContent = "QA PASSED";
      badge.className = "status-pill pill-seafoam";
    }

    document.getElementById("preQaSummaryText").textContent = qaSummarySentence(qa);

    const vm = qaRes.video_metadata;
    const chips = [
      ["Resolution", vm ? `${vm.width}x${vm.height}` : "Unreadable"],
      ["Duration", vm ? `${vm.duration_sec.toFixed(1)}s` : "Unreadable"],
      ["FPS", vm ? vm.fps.toFixed(1) : "N/A"],
      ["Frames / Codec", vm ? `${vm.frame_count} · ${vm.codec || "Unknown"}` : "N/A"],
      ["File Size", vm ? `${(vm.file_size_bytes / (1024 * 1024)).toFixed(2)} MB` : "N/A"],
      ["Brightness Mean", fmtNum(qa.brightness_mean, 1)],
      ["Blur Variance", fmtNum(qa.blur_score, 1)],
      ["Temp Video Wiped", qaRes.privacy.raw_media_deleted ? "Yes" : "Pending"],
    ];
    document.getElementById("preQaMetricsGrid").innerHTML = chips
      .map(([lbl, val]) => `<div class="qa-chip"><span>${esc(lbl)}</span><strong>${esc(val)}</strong></div>`)
      .join("");

    renderQaChecksTable(document.getElementById("preQaChecksWrap"), qa.checks || []);

    const warnEl = document.getElementById("preQaWarningsList");
    const msgs = (qaRes.warnings || []).filter(
      (m) => !(qa.checks || []).some((c) => c.message === m)
    );
    warnEl.innerHTML = msgs.length
      ? msgs.map((m) => `<li>${esc(m)}</li>`).join("")
      : "";
    warnEl.hidden = msgs.length === 0;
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
      activeUploadXhr = xhr;
      xhr.open("POST", "/api/v1/analyze/video");
      xhr.withCredentials = true;
      const csrf = getCookie("asdinsight_csrf");
      if (csrf) xhr.setRequestHeader("X-CSRF-Token", csrf);

      const badge = document.getElementById("uploadPctBadge");
      const statusNote = document.getElementById("processingStatusNote");
      const spinnerRow = document.getElementById("processingSpinnerRow");
      const cancelBtn = document.getElementById("cancelUploadBtn");

      xhr.upload.onprogress = (ev) => {
        if (ev.lengthComputable && ev.total > 0) {
          const pct = Math.min(100, Math.round((ev.loaded / ev.total) * 100));
          if (pct < 100) {
            badge.textContent = `${pct}% uploaded`;
            badge.className = "status-pill pill-seafoam";
            setProgressBar(pct, "upload");
            statusNote.textContent = `Uploading video bytes (${pct}%)...`;
            spinnerRow.hidden = true;
            cancelBtn.hidden = false;
          } else {
            badge.textContent = "Upload complete · Analyzing";
            badge.className = "status-pill pill-outline";
            setProgressBar(100, "processing");
            statusNote.textContent = "Upload finished. Running OpenCV QA, MediaPipe landmark extraction, and feature extraction on server...";
            spinnerRow.hidden = false;
            cancelBtn.hidden = true;
          }
        }
      };

      xhr.upload.onload = () => {
        badge.textContent = "Upload complete · Analyzing";
        badge.className = "status-pill pill-outline";
        setProgressBar(100, "processing");
        statusNote.textContent = "Upload finished. Running OpenCV QA, MediaPipe landmark extraction, and feature extraction on server...";
        spinnerRow.hidden = false;
        cancelBtn.hidden = true;
      };

      xhr.onload = () => {
        activeUploadXhr = null;
        spinnerRow.hidden = true;
        cancelBtn.hidden = true;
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
        activeUploadXhr = null;
        spinnerRow.hidden = true;
        cancelBtn.hidden = true;
        reject(new Error("Network error while communicating with analysis backend."));
      };

      xhr.onabort = () => {
        activeUploadXhr = null;
        spinnerRow.hidden = true;
        cancelBtn.hidden = true;
        const err = new Error("Upload cancelled by user.");
        err.aborted = true;
        reject(err);
      };

      xhr.send(formData);
    });
  }

  async function startVideoAnalysisSubmit() {
    if (!selectedVideoFile || isUploadInFlight || isQaInFlight) {
      if (!selectedVideoFile) showBanner(videoUploadFeedback, "Please select a video clip first.");
      return;
    }
    isUploadInFlight = true;
    hideBanner(videoUploadFeedback);
    processingStepperBox.hidden = false;
    document.getElementById("processingStageList").innerHTML = "";
    document.getElementById("processingStatusNote").textContent = "Starting upload...";
    document.getElementById("processingSpinnerRow").hidden = true;
    const badge = document.getElementById("uploadPctBadge");
    badge.textContent = "0%";
    badge.className = "status-pill pill-seafoam";
    setProgressBar(0, "upload");
    document.getElementById("processingActionsRow").hidden = false;
    document.getElementById("cancelUploadBtn").hidden = false;
    document.getElementById("retryAnalysisBtn").hidden = true;
    document.getElementById("replaceAfterErrorBtn").hidden = true;
    setUploadControlsBusy(true);
    startAnalysisBtn.textContent = "Analyzing...";

    try {
      const fd = new FormData();
      fd.append("file", selectedVideoFile);
      const cuesRaw = document.getElementById("audioCuesField").value.trim();
      if (cuesRaw) fd.append("audio_cues_json", cuesRaw);

      const result = await uploadVideoWithProgress(fd);
      document.getElementById("processingStatusNote").textContent = "Backend pipeline completed. Actual stage outcomes:";
      renderActualStages(result.processing_stages || []);
      badge.textContent = "Completed";
      badge.className = "status-pill pill-seafoam";
      setProgressBar(100, "upload");
      document.getElementById("processingActionsRow").hidden = true;
      renderAnalysisResult(result);
      navigateTo("resultsView");
    } catch (err) {
      if (handleAuthExpired(err)) return;
      document.getElementById("processingSpinnerRow").hidden = true;
      document.getElementById("cancelUploadBtn").hidden = true;
      document.getElementById("processingActionsRow").hidden = false;
      document.getElementById("retryAnalysisBtn").hidden = !selectedVideoFile;
      document.getElementById("replaceAfterErrorBtn").hidden = false;
      if (err && err.aborted) {
        document.getElementById("processingStatusNote").textContent = "Upload cancelled before completion.";
        badge.textContent = "Cancelled";
        badge.className = "status-pill pill-warn";
        setProgressBar(0, "upload");
        showBanner(videoUploadFeedback, "Upload cancelled. You can retry with this clip or choose another video.");
      } else {
        document.getElementById("processingStatusNote").textContent = "Processing did not complete.";
        badge.textContent = "Failed";
        badge.className = "status-pill pill-danger";
        setProgressBar(100, "error");
        showBanner(videoUploadFeedback, `Analysis failed cleanly: ${err.message}`);
      }
    } finally {
      isUploadInFlight = false;
      setUploadControlsBusy(false);
      startAnalysisBtn.textContent = "Start Behavioral Analysis";
    }
  }

  document.getElementById("videoUploadForm").addEventListener("submit", (e) => {
    e.preventDefault();
    startVideoAnalysisSubmit();
  });

  document.getElementById("cancelUploadBtn").addEventListener("click", () => {
    if (activeUploadXhr) activeUploadXhr.abort();
  });
  document.getElementById("retryAnalysisBtn").addEventListener("click", () => {
    startVideoAnalysisSubmit();
  });
  document.getElementById("replaceAfterErrorBtn").addEventListener("click", () => {
    clearSelectedVideo();
    videoFileInput.click();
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
      return `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${poseOk ? "#0D9488" : "#CBD5E1"}" stroke-width="3" stroke-linecap="round"/>`;
    }).join("");
    const maxS = sal ? Math.max(0.05, ...Object.values(sal)) : 1.0;
    const dots = Object.entries(coords).map(([name, [cx, cy]]) => {
      let r = 6.5;
      let fill = poseOk ? "#4F46E5" : "#CBD5E1";
      if (sal && name in sal) {
        const w = Number(sal[name]);
        r = 5.5 + (w / maxS) * 7.5;
        fill = w > 0 ? "#4F46E5" : "#0D9488";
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

    // Section A.1: Individual QA check breakdown (video uploads)
    const resQaCard = document.getElementById("resQaChecksCard");
    if (qa && Array.isArray(qa.checks) && qa.checks.length) {
      const qaPill = document.getElementById("resQaStatusPill");
      qaPill.textContent = !qa.passed ? "QA FAILED" : (qa.status === "warning" ? "QA WARNING" : "QA PASSED");
      qaPill.className = `status-pill ${!qa.passed ? "pill-danger" : (qa.status === "warning" ? "pill-warn" : "pill-seafoam")}`;
      document.getElementById("resQaSummaryText").textContent = qaSummarySentence(qa);
      renderQaChecksTable(document.getElementById("resQaChecksWrap"), qa.checks);
      resQaCard.hidden = false;
    } else {
      resQaCard.hidden = true;
      document.getElementById("resQaChecksWrap").innerHTML = "";
    }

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

  async function downloadReportWithFeedback(url, fallbackName, triggerEl, feedbackEl) {
    if (!url || url === "#" || activeDownloads.has(url)) return;
    if (feedbackEl) hideBanner(feedbackEl);
    activeDownloads.add(url);
    const prevText = triggerEl ? triggerEl.textContent : "";
    if (triggerEl) {
      triggerEl.classList.add("is-downloading");
      triggerEl.setAttribute("aria-busy", "true");
      triggerEl.textContent = "Downloading...";
    }
    try {
      const res = await fetch(url, { credentials: "same-origin" });
      if (!res.ok) {
        let msg = `Download failed (HTTP ${res.status}).`;
        try {
          const data = await res.json();
          if (data && data.detail) msg = data.detail;
        } catch {
          // non-JSON error body
        }
        const err = new Error(msg);
        err.status = res.status;
        throw err;
      }
      const cd = res.headers.get("Content-Disposition") || "";
      const match = cd.match(/filename="([^"]+)"/i);
      const filename = match ? match[1] : fallbackName;
      const blob = await res.blob();
      const objUrl = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = objUrl;
      a.download = filename;
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(objUrl), 1000);
    } catch (err) {
      if (!handleAuthExpired(err) && feedbackEl) {
        showBanner(feedbackEl, `Could not download report: ${err.message}`);
      }
    } finally {
      activeDownloads.delete(url);
      if (triggerEl) {
        triggerEl.classList.remove("is-downloading");
        triggerEl.removeAttribute("aria-busy");
        triggerEl.textContent = prevText;
      }
    }
  }

  ["resDownloadPdfBtn", "resDownloadHtmlBtn", "resDownloadJsonBtn"].forEach((id) => {
    const el = document.getElementById(id);
    if (!el) return;
    el.addEventListener("click", (e) => {
      const url = el.getAttribute("href");
      if (!url || url === "#") {
        e.preventDefault();
        return;
      }
      e.preventDefault();
      const ext = id.includes("Pdf") ? "pdf" : (id.includes("Html") ? "html" : "json");
      const aid = currentResult ? currentResult.analysis_id : "report";
      downloadReportWithFeedback(
        url,
        `asdinsight_report_${aid}.${ext}`,
        el,
        document.getElementById("resultsFeedback")
      );
    });
  });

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

  function renderFilteredReports() {
    const wrap = document.getElementById("reportsTableWrap");
    const fb = document.getElementById("reportsFeedback");
    const toolbar = document.getElementById("reportsToolbar");
    const countEl = document.getElementById("reportsCountText");

    if (!previousReportsItems.length) {
      toolbar.hidden = true;
      countEl.textContent = "";
      wrap.innerHTML = `
        <div class="reports-state-box">
          <p class="muted">No previous analyses are saved under this account yet.</p>
          <button type="button" class="btn-primary btn-sm" id="reportsEmptyStartBtn">Start Video Analysis</button>
        </div>
      `;
      document.getElementById("reportsEmptyStartBtn").addEventListener("click", () => {
        navigateTo("videoAnalysisView");
      });
      return;
    }

    toolbar.hidden = false;
    const q = document.getElementById("reportsSearchInput").value.trim().toLowerCase();
    const qaFilter = document.getElementById("reportsQaFilter").value;
    const typeFilter = document.getElementById("reportsTypeFilter").value;

    const filtered = previousReportsItems.filter((r) => {
      if (qaFilter !== "all" && String(r.qa_status).toLowerCase() !== qaFilter) return false;
      if (typeFilter !== "all" && r.input_type !== typeFilter) return false;
      if (q) {
        const hay = `${r.analysis_id} ${r.source_filename || ""} ${r.input_type}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });

    countEl.textContent = `Showing ${filtered.length} of ${previousReportsItems.length} report${previousReportsItems.length === 1 ? "" : "s"}`;

    if (!filtered.length) {
      wrap.innerHTML = `
        <div class="reports-state-box">
          <p class="muted">No reports match your current search or filters.</p>
          <button type="button" class="btn-secondary btn-sm" id="reportsClearFiltersBtn">Clear Filters</button>
        </div>
      `;
      document.getElementById("reportsClearFiltersBtn").addEventListener("click", () => {
        document.getElementById("reportsSearchInput").value = "";
        document.getElementById("reportsQaFilter").value = "all";
        document.getElementById("reportsTypeFilter").value = "all";
        renderFilteredReports();
      });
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
          ${filtered.map((r) => {
            const aidEnc = encodeURIComponent(r.analysis_id);
            const qaLower = String(r.qa_status).toLowerCase();
            const qaPill = qaLower === "passed" ? "pill-seafoam" : (qaLower === "warning" ? "pill-warn" : "pill-danger");
            return `
            <tr>
              <td><code>${esc(r.analysis_id)}</code></td>
              <td>${esc(r.source_filename || r.input_type)}</td>
              <td>${esc(r.created_at_utc.slice(0, 19).replace("T", " "))}</td>
              <td><span class="status-pill ${qaPill}">${esc(r.qa_status)}</span></td>
              <td>${esc(r.indicator_tier)}</td>
              <td>
                <div class="report-actions-cell">
                  <button type="button" class="btn-secondary btn-sm view-rep-btn" data-id="${esc(r.analysis_id)}">View</button>
                  <a class="btn-secondary btn-sm dl-rep-link" href="/api/v1/reports/${aidEnc}/pdf" data-id="${esc(r.analysis_id)}" data-ext="pdf" download>PDF</a>
                  <a class="btn-secondary btn-sm dl-rep-link" href="/api/v1/reports/${aidEnc}/html" data-id="${esc(r.analysis_id)}" data-ext="html" download>HTML</a>
                  <button type="button" class="btn-danger-outline btn-sm del-rep-btn" data-id="${esc(r.analysis_id)}">Delete</button>
                </div>
              </td>
            </tr>`;
          }).join("")}
        </tbody>
      </table>
    `;
    wrap.querySelectorAll(".view-rep-btn").forEach((b) => {
      b.addEventListener("click", () => openReportById(b.dataset.id, fb));
    });
    wrap.querySelectorAll(".dl-rep-link").forEach((a) => {
      a.addEventListener("click", (e) => {
        e.preventDefault();
        downloadReportWithFeedback(
          a.getAttribute("href"),
          `asdinsight_report_${a.dataset.id}.${a.dataset.ext}`,
          a,
          fb
        );
      });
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
  }

  async function loadPreviousReports() {
    if (isReportsLoading) return;
    isReportsLoading = true;
    const wrap = document.getElementById("reportsTableWrap");
    const fb = document.getElementById("reportsFeedback");
    const refreshBtn = document.getElementById("refreshReportsBtn");
    hideBanner(fb);
    refreshBtn.disabled = true;
    wrap.innerHTML = `
      <div class="spinner-row">
        <span class="spinner" aria-hidden="true"></span>
        <span>Loading saved reports...</span>
      </div>
    `;
    try {
      const items = await apiJson("/api/v1/reports");
      previousReportsItems = Array.isArray(items) ? items : [];
      renderFilteredReports();
    } catch (err) {
      if (handleAuthExpired(err)) return;
      document.getElementById("reportsToolbar").hidden = true;
      wrap.innerHTML = `
        <div class="reports-state-box">
          <p class="muted">Could not load saved reports: ${esc(err.message)}</p>
          <button type="button" class="btn-secondary btn-sm" id="reportsRetryBtn">Retry</button>
        </div>
      `;
      document.getElementById("reportsRetryBtn").addEventListener("click", loadPreviousReports);
    } finally {
      isReportsLoading = false;
      refreshBtn.disabled = false;
    }
  }

  document.getElementById("refreshReportsBtn").addEventListener("click", loadPreviousReports);
  document.getElementById("reportsSearchInput").addEventListener("input", renderFilteredReports);
  document.getElementById("reportsQaFilter").addEventListener("change", renderFilteredReports);
  document.getElementById("reportsTypeFilter").addEventListener("change", renderFilteredReports);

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
      renderProfileIdentity(updated);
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

  // ---------------- TASK 8: TEMPORAL MODEL EVALUATION (TASK 4 ROMP2D ONLY) ----------------

  function shortClassLabel(cls) {
    const map = {
      arm_swing_as: "Arm Swing",
      body_swing_bs: "Body Swing",
      chest_expansion_ce: "Chest Exp.",
      drumming_dr: "Drumming",
      frog_pose_fg: "Frog Pose",
      maracas_forward_shaking_mfs: "Maracas Fwd",
      maracas_shaking_ms: "Maracas Side",
      sing_and_clap_sac: "Sing & Clap",
      squat_sq: "Squat",
      tree_pose_tr: "Tree Pose",
      twist_pose_tw: "Twist Pose",
    };
    return map[cls] || prettyName(cls);
  }

  function f1CellStyle(v) {
    if (v < 0.60) return "background:#FEF3C7;color:#92400E;font-weight:700;";
    if (v < 0.72) return "background:#F1F5F9;color:#334155;";
    if (v < 0.82) return "background:#EEF2FF;color:#3730A3;font-weight:600;";
    return "background:#4F46E5;color:#FFFFFF;font-weight:600;";
  }

  function renderTemporalModelDetails(modelName) {
    if (!temporalEvalData || !temporalEvalData.models.length) return;
    const model = temporalEvalData.models.find((m) => m.model_name === modelName) || temporalEvalData.models[0];
    activeTemporalModelName = model.model_name;

    document.querySelectorAll("#teModelTabs .eval-tab-btn").forEach((b) => {
      const isAct = b.dataset.model === model.model_name;
      b.classList.toggle("active", isAct);
      b.setAttribute("aria-selected", String(isAct));
    });

    const extraParts = [
      `Family: ${model.model_family}`,
      `Input: ${model.input_schema}`,
      `Fold Macro-F1: ${model.fold_macro_f1_mean.toFixed(4)} ± ${model.fold_macro_f1_std.toFixed(4)}`,
      model.parameter_count ? `Parameters: ${model.parameter_count.toLocaleString()}` : null,
      model.probabilities_calibrated ? "Calibrated" : "Uncalibrated",
    ].filter(Boolean);
    document.getElementById("teSelectedModelMeta").textContent = extraParts.join(" · ");

    // D. Confusion Matrix
    const classes = temporalEvalData.classes || [];
    const cm = model.confusion_matrix || [];
    if (!cm.length || cm.length !== classes.length) {
      document.getElementById("teCmWrap").innerHTML = "<p class='muted small'>Confusion matrix unavailable for this model.</p>";
    } else {
      const maxVal = Math.max(1, ...cm.flat());
      const head = classes.map((c) => `<th title="${esc(c)}">${esc(shortClassLabel(c))}</th>`).join("");
      const body = cm.map((row, ri) => {
        const clsName = classes[ri];
        const cells = row.map((cnt, ci) => {
          const isDiag = ri === ci;
          const intensity = cnt / maxVal;
          let bg = "#FFFFFF";
          let fg = "#263238";
          if (cnt > 0 && isDiag) {
            const alpha = (0.18 + 0.78 * intensity).toFixed(2);
            bg = `rgba(22, 78, 86, ${alpha})`;
            fg = intensity > 0.45 ? "#FFFFFF" : "#12343B";
          } else if (cnt > 0 && !isDiag) {
            const alpha = (0.10 + 0.65 * Math.min(1, cnt / 90)).toFixed(2);
            bg = `rgba(184, 122, 30, ${alpha})`;
            fg = cnt >= 45 ? "#FFFFFF" : "#5B3B0A";
          }
          return `<td style="background:${bg};color:${fg};${isDiag ? "font-weight:700;" : ""}" title="Actual: ${esc(clsName)} | Pred: ${esc(classes[ci])} | Count: ${cnt}">${cnt}</td>`;
        }).join("");
        return `<tr><td title="${esc(clsName)}">${esc(shortClassLabel(clsName))}</td>${cells}</tr>`;
      }).join("");
      document.getElementById("teCmWrap").innerHTML = `
        <table class="data-table te-cm-table">
          <thead><tr><th>Actual \\ Pred</th>${head}</tr></thead>
          <tbody>${body}</tbody>
        </table>`;
    }

    // E. Anonymized Participant-Level Performance
    const pa = model.participant_summary;
    const statsGrid = document.getElementById("teParticipantStatsGrid");
    const distChart = document.getElementById("teParticipantDistChart");
    if (!pa) {
      statsGrid.innerHTML = "<div class='qa-chip'><span>Participant Summary</span><strong>Unavailable</strong></div>";
      distChart.innerHTML = "<p class='muted small'>Participant-level distribution unavailable.</p>";
    } else {
      const chips = [
        ["Participants", `${pa.n_participants} (anonymized)`],
        ["Mean Accuracy", pa.mean.toFixed(4)],
        ["Std Dev", pa.std.toFixed(4)],
        ["Median", pa.median.toFixed(4)],
        ["Minimum", pa.min.toFixed(4)],
        ["Maximum", pa.max.toFixed(4)],
      ];
      statsGrid.innerHTML = chips
        .map(([lbl, val]) => `<div class="qa-chip"><span>${esc(lbl)}</span><strong>${esc(val)}</strong></div>`)
        .join("");

      const vals = pa.sorted_accuracies_anonymized || [];
      distChart.innerHTML = vals.length
        ? vals.map((v, idx) => {
            const pct = Math.max(4, Math.round(v * 100));
            const cls = v < 0.55 ? "is-low" : (v >= 0.85 ? "is-high" : "");
            return `<div class="te-part-bar ${cls}" style="height:${pct}%" title="Anonymized participant #${idx + 1}: ${(v * 100).toFixed(1)}%"></div>`;
          }).join("")
        : "<p class='muted small'>Sorted participant distribution unavailable.</p>";
    }
  }

  function renderTemporalEvaluationDashboard(data) {
    temporalEvalData = data;
    const content = document.getElementById("temporalEvalContent");
    const asdPill = document.getElementById("teAsdStatusPill");
    const statusPill = document.getElementById("teStatusPill");
    document.getElementById("teStatusMessage").textContent = "Compare six motor activity recognition models trained on 1,693 MMASD skeleton clips from 32 participants.";

    asdPill.textContent = data.asd_diagnostic_model_status === "unavailable"
      ? "Research only"
      : "Model loaded";
    asdPill.className = `status-pill ${data.asd_diagnostic_model_status === "unavailable" ? "pill-outline" : "pill-seafoam"}`;

    if (!data.available || !data.models.length) {
      statusPill.textContent = "Unavailable";
      statusPill.className = "status-pill pill-danger";
      content.hidden = true;
      document.getElementById("teRetryRow").hidden = false;
      return;
    }

    statusPill.textContent = `${data.models.length} models loaded`;
    statusPill.className = "status-pill pill-seafoam";
    document.getElementById("teRetryRow").hidden = true;
    content.hidden = false;

    // A. Overview
    const ov = [
      ["Dataset", data.dataset_name],
      ["Modality", data.modality],
      ["Clips", data.n_clips !== null ? data.n_clips.toLocaleString() : "Unavailable"],
      ["Participants", data.n_participants !== null ? String(data.n_participants) : "Unavailable"],
      ["Activity Classes", data.n_classes !== null ? String(data.n_classes) : "Unavailable"],
      ["Validation Split", "3-Fold Grouped CV"],
    ];
    document.getElementById("teOverviewGrid").innerHTML = ov
      .map(([lbl, val]) => `<div class="qa-chip"><span>${esc(lbl)}</span><strong>${esc(val)}</strong></div>`)
      .join("");

    // B. Metric leaders + grouped bar chart + table
    const leaderLabels = {
      macro_f1: "Highest Macro-F1",
      balanced_accuracy: "Highest Balanced Acc",
      weighted_f1: "Highest Weighted-F1",
      accuracy: "Highest Accuracy",
      participant_mean_accuracy: "Highest Participant Mean",
      lowest_overfitting_gap: "Lowest Train-to-OOF Gap",
      lowest_fold_std: "Lowest Fold Std",
    };
    document.getElementById("teLeadersGrid").innerHTML = Object.entries(data.metric_leaders || {})
      .map(([k, v]) => `<div class="qa-chip"><span>${esc(leaderLabels[k] || prettyName(k))}</span><strong>${esc(v)}</strong></div>`)
      .join("");

    document.getElementById("teComparisonChart").innerHTML = data.models.map((m) => `
      <div class="te-bar-group">
        <div class="te-bar-label">
          <strong>${esc(m.display_name)}</strong>
          <span class="muted small">Macro-F1: <strong>${m.macro_f1.toFixed(4)}</strong> · Bal Acc: ${m.balanced_accuracy.toFixed(4)} · Acc: ${m.accuracy.toFixed(4)}</span>
        </div>
        <div class="te-bar-track"><div class="te-bar-fill te-fill-f1" style="width:${Math.round(m.macro_f1 * 100)}%"></div></div>
        <div class="te-bar-track"><div class="te-bar-fill te-fill-bal" style="width:${Math.round(m.balanced_accuracy * 100)}%"></div></div>
        <div class="te-bar-track"><div class="te-bar-fill te-fill-acc" style="width:${Math.round(m.accuracy * 100)}%"></div></div>
      </div>
    `).join("");

    document.getElementById("teComparisonTableBody").innerHTML = data.models.map((m) => `
      <tr>
        <td><strong>${esc(m.display_name)}</strong></td>
        <td>${m.macro_f1.toFixed(4)}</td>
        <td>${m.balanced_accuracy.toFixed(4)}</td>
        <td>${m.weighted_f1.toFixed(4)}</td>
        <td>${m.accuracy.toFixed(4)}</td>
        <td>${m.train_macro_f1_mean !== null ? m.train_macro_f1_mean.toFixed(4) : "N/A"}</td>
        <td>${m.train_to_oof_macro_f1_gap !== null ? m.train_to_oof_macro_f1_gap.toFixed(4) : "N/A"}</td>
        <td>${m.fold_macro_f1_std.toFixed(4)}</td>
        <td>${m.elapsed_sec !== null ? `${m.elapsed_sec.toFixed(1)}s` : "N/A"}</td>
      </tr>
    `).join("");

    // C. Per-Class F1 Heatmap Matrix + sing_and_clap_sac callout
    const mHeads = data.models.map((m) => `<th>${esc(m.display_name)}</th>`).join("");
    const mRows = data.classes.map((cls) => {
      const sup = data.class_supports[cls] ?? 0;
      const isWeak = cls === "sing_and_clap_sac";
      const cells = data.models.map((m) => {
        const val = m.per_class_metrics[cls] ? m.per_class_metrics[cls].f1 : null;
        return val !== null
          ? `<td style="${f1CellStyle(val)}">${val.toFixed(3)}</td>`
          : "<td class='muted'>N/A</td>";
      }).join("");
      return `<tr class="${isWeak ? "te-weak-row" : ""}"><td><strong>${esc(shortClassLabel(cls))}</strong> <span class="muted small">(n=${sup})</span></td>${cells}</tr>`;
    }).join("");
    document.getElementById("tePerClassMatrixWrap").innerHTML = `
      <table class="data-table te-matrix-table">
        <thead><tr><th>Activity Class (Support)</th>${mHeads}</tr></thead>
        <tbody>${mRows}</tbody>
      </table>`;

    const sacDetails = data.models
      .filter((m) => m.sac_vs_dr_analysis)
      .map((m) => {
        const s = m.sac_vs_dr_analysis;
        return `${esc(m.display_name)}: F1 ${s.sac_f1.toFixed(3)} (<code>sac→dr: ${s.sac_predicted_as_dr}</code>, <code>dr→sac: ${s.dr_predicted_as_sac}</code>)`;
      }).join(" · ");
    document.getElementById("teSacDrCallout").innerHTML = `
      <strong>Lowest-F1 Class — Sing &amp; Clap vs. Drumming:</strong>
      Sing &amp; Clap is the most challenging class across every model because both activities involve seated rhythmic arm motion and Drumming represents a larger share of clips (545 vs. 113).
      <br/><span class="small">${sacDetails}</span>`;

    // Model selector tabs
    document.getElementById("teModelTabs").innerHTML = data.models.map((m) => `
      <button type="button" class="eval-tab-btn" role="tab" data-model="${esc(m.model_name)}">${esc(m.display_name)}</button>
    `).join("");
    document.querySelectorAll("#teModelTabs .eval-tab-btn").forEach((b) => {
      b.addEventListener("click", () => renderTemporalModelDetails(b.dataset.model));
    });
    renderTemporalModelDetails(activeTemporalModelName || data.models[0].model_name);

    // F. Limitations & Unavailable
    document.getElementById("teLimitationsList").innerHTML = (data.limitations || [])
      .map((x) => `<li>${esc(x)}</li>`).join("");
    document.getElementById("teUnavailableList").innerHTML = (data.unavailable_metrics || [])
      .map((x) => `<li>${esc(x)}</li>`).join("");
  }

  async function loadTemporalEvaluationPage() {
    if (isTemporalEvalLoading) return;
    isTemporalEvalLoading = true;
    const fb = document.getElementById("temporalEvalFeedback");
    const loading = document.getElementById("teLoadingRow");
    const retryRow = document.getElementById("teRetryRow");
    hideBanner(fb);
    loading.hidden = false;
    retryRow.hidden = true;
    try {
      const data = await apiJson("/api/v1/research/temporal-evaluation");
      renderTemporalEvaluationDashboard(data);
    } catch (err) {
      if (handleAuthExpired(err)) return;
      document.getElementById("temporalEvalContent").hidden = true;
      document.getElementById("teStatusPill").textContent = "Load Failed";
      document.getElementById("teStatusPill").className = "status-pill pill-danger";
      retryRow.hidden = false;
      showBanner(fb, `Could not load model benchmark results: ${err.message}`);
    } finally {
      isTemporalEvalLoading = false;
      loading.hidden = true;
    }
  }

  async function loadDashboardResearchExtras() {
    const gen = sessionGeneration;
    if (!currentUser) return;
    const regEl = document.getElementById("dashOfflineRegistryStatus");
    const perfWrap = document.getElementById("dashMiniPerfWrap");
    try {
      const reg = await apiJson("/api/v1/research/models");
      if (gen !== sessionGeneration || !currentUser) return;
      const readyCount = (reg.models || []).filter((m) => m.supports_offline_predict && m.availability === "ready").length;
      if (regEl) {
        regEl.textContent = readyCount > 0
          ? `${readyCount} verified local model${readyCount === 1 ? "" : "s"} ready`
          : "No local offline artifacts present";
      }
    } catch {
      if (regEl && currentUser) regEl.textContent = "Registry unavailable";
    }
    if (!perfWrap || !currentUser) return;
    try {
      const te = await apiJson("/api/v1/research/temporal-evaluation");
      if (!te.available || !(te.models || []).length) {
        perfWrap.innerHTML = "<p class='muted small'>Benchmark report is unavailable in this environment.</p>";
        return;
      }
      const sorted = [...te.models].sort((a, b) => (b.macro_f1 || 0) - (a.macro_f1 || 0));
      const topVal = sorted[0].macro_f1 || 0;
      perfWrap.innerHTML = sorted.map((m) => {
        const val = Number(m.macro_f1 || 0);
        const pct = (val * 100).toFixed(2);
        const label = m.display_name || m.model_name;
        return `
          <div class="dash-bar-row">
            <span class="dash-bar-name" title="${esc(label)}">${esc(label)}</span>
            <div class="dash-bar-track"><div class="dash-bar-fill ${val === topVal ? "is-top" : ""}" style="width:${Math.max(4, Math.min(100, val * 100)).toFixed(1)}%"></div></div>
            <span class="dash-bar-val">${pct}%</span>
          </div>
        `;
      }).join("");
    } catch {
      perfWrap.innerHTML = "<p class='muted small'>Could not load benchmark snapshot right now.</p>";
    }
  }

  document.getElementById("teRetryBtn").addEventListener("click", loadTemporalEvaluationPage);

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
