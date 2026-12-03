/**
 * ============================================================================
 * PARTITION 11: FRONTEND API CLIENT & INTERACTIVE WORKSPACE CONTROLLER (ES6)
 * ============================================================================
 * Professional Description:
 *     Manages client-side state, RBAC-aware UI rendering, drag-and-drop batch
 *     uploading, flexible date search queries, split-screen scan zoom/rotate
 *     controls, inline metadata diff submission, version management, and
 *     cryptographic blockchain audit trail inspection.
 * ============================================================================
 */

const state = {
  token: localStorage.getItem("sdms_token") || null,
  user: null,
  taxonomy: [],
  pendingFiles: [],
  activeDoc: null,
  zoom: 1.0,
  rotation: 0,
};

const $ = (id) => document.getElementById(id);

async function api(path, options = {}) {
  const headers = { ...(options.headers || {}) };
  if (state.token) {
    headers["Authorization"] = `Bearer ${state.token}`;
  }
  if (options.json) {
    headers["Content-Type"] = "application/json";
    options.body = JSON.stringify(options.json);
    delete options.json;
  }
  const resp = await fetch(path, { ...options, headers });
  if (!resp.ok) {
    let msg = `HTTP ${resp.status}`;
    try {
      const err = await resp.json();
      msg = err.detail || msg;
    } catch (_) {}
    throw new Error(msg);
  }
  const ct = resp.headers.get("content-type") || "";
  if (ct.includes("application/json")) return resp.json();
  return resp.text();
}

// ----------------------------------------------------------------------------
// Authentication & Role Initialization
// ----------------------------------------------------------------------------
async function initSession() {
  if (!state.token) {
    $("login-view").classList.remove("hidden");
    $("app-shell").classList.add("hidden");
    return;
  }
  try {
    state.user = await api("/api/auth/me");
    const tax = await api("/api/meta/taxonomy");
    state.taxonomy = tax.categories || [];
    renderShellForRole();
    $("login-view").classList.add("hidden");
    $("app-shell").classList.remove("hidden");
    await Promise.all([loadDashboardStats(), runSearch()]);
  } catch (_) {
    logout();
  }
}

function logout() {
  state.token = null;
  state.user = null;
  localStorage.removeItem("sdms_token");
  $("app-shell").classList.add("hidden");
  $("login-view").classList.remove("hidden");
}

function hasPerm(perm) {
  return state.user && (state.user.permissions || []).includes(perm);
}

function renderShellForRole() {
  const u = state.user;
  $("user-pill").textContent = `${u.full_name} • ${u.role}${u.roll_no ? ` (${u.roll_no})` : ""}`;

  $("nav-upload").classList.toggle("hidden", !hasPerm("upload"));
  $("nav-blockchain").classList.toggle("hidden", !hasPerm("view_audit"));
  $("export-csv-btn").classList.toggle("hidden", !hasPerm("export_csv"));
  $("student-privacy-banner").classList.toggle("hidden", u.role !== "Student");
  $("kpi-chain-card").classList.toggle("hidden", u.role === "Student");

  const filterCat = $("filter-category");
  const editCat = $("edit-category");
  filterCat.innerHTML = `<option value="">All Categories</option>`;
  editCat.innerHTML = "";
  for (const c of state.taxonomy) {
    filterCat.innerHTML += `<option value="${c.id}">${c.group}: ${c.label}</option>`;
    editCat.innerHTML += `<option value="${c.id}">${c.group}: ${c.label}</option>`;
  }
}

// ----------------------------------------------------------------------------
// Dashboard & Smart Search
// ----------------------------------------------------------------------------
async function loadDashboardStats() {
  const stats = await api("/api/dashboard/stats");
  $("kpi-total").textContent = stats.total_documents;
  $("kpi-review").textContent = stats.needs_review;
  $("kpi-links").textContent = stats.connected_links;
  if (stats.blockchain && !stats.blockchain.restricted) {
    const ok = stats.blockchain.valid;
    $("kpi-chain").textContent = ok
      ? `Verified (${stats.blockchain.total_blocks} blocks)`
      : "TAMPER DETECTED!";
    $("kpi-chain").className = `kpi-value ${ok ? "ok" : "warn"}`;
  }
}

async function runSearch() {
  const params = new URLSearchParams();
  const q = $("search-input").value.trim();
  if (q) params.set("q", q);
  if ($("filter-group").value) params.set("doc_group", $("filter-group").value);
  if ($("filter-category").value) params.set("category_id", $("filter-category").value);
  if ($("filter-review").checked) params.set("needs_review", "true");
  if ($("filter-archived").checked) params.set("include_archived", "true");

  const data = await api(`/api/documents?${params.toString()}`);
  $("results-meta").textContent = `Showing ${data.count} matching document(s)`;
  const list = $("documents-list");
  if (!data.items.length) {
    list.innerHTML = `<div class="muted">No documents matched your filters.</div>`;
    return;
  }

  list.innerHTML = data.items
    .map(
      (d) => `
      <article class="doc-card" data-doc-id="${d.id}">
        <div class="badge-row">
          <span class="badge badge-${d.doc_group}">${d.doc_group}</span>
          <span class="badge badge-ver">${d.category_label}</span>
          <span class="badge badge-ver">v${d.current_version}</span>
          <span class="badge badge-ver">${Math.round(d.confidence * 100)}% ML</span>
          ${d.needs_review ? `<span class="badge badge-review">Needs Review</span>` : ""}
          ${d.is_confidential ? `<span class="badge badge-conf">Confidential</span>` : ""}
          ${d.is_archived ? `<span class="badge badge-review">Archived</span>` : ""}
        </div>
        <div class="doc-card-title">${escapeHtml(d.title)}</div>
        <div class="doc-meta-row">
          ${d.doc_date ? `Date: <strong>${d.doc_date}</strong> • ` : ""}
          ${d.faculty_name ? `Faculty: ${escapeHtml(d.faculty_name)} • ` : ""}
          ${d.roll_no ? `Roll: <strong>${escapeHtml(d.roll_no)}</strong> • ` : ""}
          ${d.project_ref ? `Project: ${escapeHtml(d.project_ref)} • ` : ""}
          ${d.grant_ref ? `Grant: ${escapeHtml(d.grant_ref)}` : ""}
        </div>
        <div class="doc-snippet">${d.snippet || ""}</div>
      </article>
    `
    )
    .join("");

  list.querySelectorAll(".doc-card").forEach((el) => {
    el.addEventListener("click", () => openViewer(Number(el.dataset.docId)));
  });
}

// ----------------------------------------------------------------------------
// Batch Upload & OCR
// ----------------------------------------------------------------------------
function handleFilesSelected(fileList) {
  state.pendingFiles = Array.from(fileList);
  const q = $("upload-queue");
  if (!state.pendingFiles.length) {
    q.innerHTML = "";
    $("start-upload-btn").classList.add("hidden");
    return;
  }
  q.innerHTML = `<p><strong>${state.pendingFiles.length} file(s) queued:</strong> ${state.pendingFiles
    .map((f) => escapeHtml(f.name))
    .join(", ")}</p>`;
  $("start-upload-btn").classList.remove("hidden");
}

async function runBatchUpload() {
  const btn = $("start-upload-btn");
  btn.disabled = true;
  btn.textContent = "Running OCR & ML Classification...";
  try {
    const fd = new FormData();
    for (const f of state.pendingFiles) fd.append("files", f);
    const key = $("ai-vision-key").value.trim();
    if (key) fd.append("ai_vision_key", key);

    const res = await api("/api/documents/upload", { method: "POST", body: fd });
    $("upload-results").innerHTML = res.items
      .map((item) => {
        if (item.status !== "uploaded") {
          return `<div class="upload-result-item">❌ ${escapeHtml(item.filename)}: ${escapeHtml(item.error)}</div>`;
        }
        const d = item.document;
        return `
          <div class="upload-result-item">
            ✅ <strong>${escapeHtml(d.original_filename)}</strong> →
            <span class="badge badge-${d.doc_group}">${d.doc_group}</span>
            <strong>${escapeHtml(d.category_label)}</strong> (${Math.round(d.confidence * 100)}% confidence)
            • Date: ${d.doc_date || "N/A"} • Links discovered: ${item.links_discovered}
            • Sealed Blocks #${item.blockchain_blocks.join(", #")}
            ${item.duplicate_warning ? `<div class="dup-warn">⚠️ ${escapeHtml(item.duplicate_warning.message)}</div>` : ""}
          </div>
        `;
      })
      .join("");
    state.pendingFiles = [];
    $("upload-queue").innerHTML = "";
    btn.classList.add("hidden");
    await Promise.all([loadDashboardStats(), runSearch()]);
  } catch (err) {
    alert(`Upload failed: ${err.message}`);
  } finally {
    btn.disabled = false;
    btn.textContent = "Run OCR, ML Classification & Seal to Blockchain";
  }
}

// ----------------------------------------------------------------------------
// Split-Screen Document Viewer & Inline Metadata Editor
// ----------------------------------------------------------------------------
async function openViewer(docId) {
  const detail = await api(`/api/documents/${docId}`);
  state.activeDoc = detail;
  state.zoom = 1.0;
  state.rotation = 0;

  const d = detail.document;
  $("viewer-title").textContent = d.title;
  $("viewer-badges").innerHTML = `
    <span class="badge badge-${d.doc_group}">${d.doc_group}</span>
    <span class="badge badge-ver">${d.category_label}</span>
    <span class="badge badge-ver">OCR: ${d.ocr_engine}</span>
    ${d.needs_review ? `<span class="badge badge-review">Needs Review</span>` : ""}
  `;

  // Populate version selector
  const verSel = $("version-select");
  verSel.innerHTML = detail.versions
    .map((v) => `<option value="${v.version_number}">v${v.version_number} — ${escapeHtml(v.original_filename)}</option>`)
    .join("");
  loadPreviewImage(d.id, d.current_version);

  // Fill inline metadata form
  const form = $("metadata-form");
  const fields = [
    "title", "category_id", "doc_date", "faculty_name", "faculty_id",
    "student_name", "roll_no", "project_ref", "grant_ref", "reference_no",
    "amount_inr", "department",
  ];
  for (const name of fields) {
    if (form.elements[name]) form.elements[name].value = d[name] || "";
  }
  form.elements["needs_review"].checked = Boolean(d.needs_review);

  const canEdit = hasPerm("edit_metadata");
  Array.from(form.elements).forEach((el) => {
    if (el.tagName !== "BUTTON") el.disabled = !canEdit;
  });
  $("editor-actions").classList.toggle("hidden", !canEdit);
  $("upload-version-box").classList.toggle("hidden", !hasPerm("upload_version"));
  $("archive-toggle-btn").textContent = d.is_archived ? "Restore" : "Archive";
  $("delete-doc-btn").classList.toggle("hidden", !hasPerm("delete_permanent"));

  // Connected records
  $("related-docs-list").innerHTML = detail.related_documents.length
    ? detail.related_documents
        .map(
          (r) => `
          <div class="related-item">
            <strong>${escapeHtml(r.title)}</strong> (${r.category_label})<br/>
            <span class="muted">Link: ${r.relation_type} via <code>${escapeHtml(r.shared_key)}</code></span>
          </div>
        `
        )
        .join("")
    : `<div class="muted">No connected records yet.</div>`;

  // Blockchain timeline
  $("doc-timeline-box").classList.toggle("hidden", !hasPerm("view_audit"));
  $("doc-timeline-list").innerHTML = detail.blockchain_timeline
    .map(
      (b) => `
      <div class="timeline-item">
        <strong>Block #${b.block_index} • ${b.action}</strong> by ${escapeHtml(b.actor_username)} (${b.actor_role})<br/>
        <span class="muted">${b.timestamp}</span>
        <div class="diff-box">${escapeHtml(JSON.stringify(b.payload))}</div>
      </div>
    `
    )
    .join("");

  $("viewer-modal").classList.remove("hidden");
}

function loadPreviewImage(docId, versionNumber) {
  const img = $("preview-img");
  img.src = `/api/documents/${docId}/versions/${versionNumber}/file?render_image=true&token=${encodeURIComponent(state.token)}`;
  applyPreviewTransform();
}

function applyPreviewTransform() {
  $("preview-img").style.transform = `scale(${state.zoom}) rotate(${state.rotation}deg)`;
}

// ----------------------------------------------------------------------------
// Blockchain Audit Explorer
// ----------------------------------------------------------------------------
async function loadBlockchain() {
  const data = await api("/api/audit/blocks");
  renderChainBanner(data.verification);
  $("blockchain-list").innerHTML = data.blocks
    .map(
      (b) => `
      <div class="block-card">
        <div>
          <strong>Block #${b.block_index}</strong> — <span class="badge badge-ver">${b.action}</span>
          ${b.document_id ? `• Doc #${b.document_id}` : ""}
          • Actor: <strong>${escapeHtml(b.actor_username)}</strong> (${b.actor_role})
          • <span class="muted">${b.timestamp}</span>
        </div>
        <div class="diff-box">${escapeHtml(JSON.stringify(b.payload))}</div>
        <div class="block-hashes">
          Prev: ${b.previous_hash}<br/>
          Hash: <strong>${b.block_hash}</strong> (nonce=${b.nonce})
        </div>
      </div>
    `
    )
    .join("");
}

function renderChainBanner(v) {
  const el = $("chain-verify-banner");
  el.classList.remove("hidden", "verify-ok", "verify-fail");
  if (v.valid) {
    el.classList.add("verify-ok");
    el.textContent = `✅ Cryptographic Chain Verified: All ${v.total_blocks} blocks match SHA-256 hash links from Genesis to tip.`;
  } else {
    el.classList.add("verify-fail");
    el.textContent = `🚨 TAMPERING DETECTED: ${v.errors.map((e) => `Block #${e.block_index}: ${e.reason}`).join("; ")}`;
  }
}

function escapeHtml(str) {
  return String(str || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

// ----------------------------------------------------------------------------
// Event Listeners
// ----------------------------------------------------------------------------
document.addEventListener("DOMContentLoaded", () => {
  $("login-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    $("login-error").classList.add("hidden");
    try {
      const res = await api("/api/auth/login", {
        method: "POST",
        json: {
          username: $("login-username").value.trim(),
          password: $("login-password").value,
        },
      });
      state.token = res.access_token;
      localStorage.setItem("sdms_token", state.token);
      await initSession();
    } catch (err) {
      $("login-error").textContent = err.message;
      $("login-error").classList.remove("hidden");
    }
  });

  document.querySelectorAll(".role-chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      $("login-username").value = btn.dataset.user;
      $("login-password").value = btn.dataset.pass;
      $("login-form").requestSubmit();
    });
  });

  $("logout-btn").addEventListener("click", logout);

  document.querySelectorAll(".nav-tab").forEach((tab) => {
    tab.addEventListener("click", async () => {
      document.querySelectorAll(".nav-tab").forEach((t) => t.classList.remove("active"));
      tab.classList.add("active");
      const target = tab.dataset.tab;
      ["archive", "upload", "blockchain"].forEach((name) => {
        $(`tab-${name}`).classList.toggle("hidden", name !== target);
      });
      if (target === "blockchain") await loadBlockchain();
      if (target === "archive") await runSearch();
    });
  });

  $("search-btn").addEventListener("click", runSearch);
  $("search-input").addEventListener("keydown", (e) => { if (e.key === "Enter") runSearch(); });
  ["filter-group", "filter-category", "filter-review", "filter-archived"].forEach((id) =>
    $(id).addEventListener("change", runSearch)
  );

  $("export-csv-btn").addEventListener("click", () => {
    const q = encodeURIComponent($("search-input").value.trim());
    window.open(`/api/documents/export/csv?q=${q}&token=${encodeURIComponent(state.token)}`, "_blank");
  });

  // Drag & drop upload
  const dz = $("dropzone");
  $("browse-files-btn").addEventListener("click", () => $("file-input").click());
  $("file-input").addEventListener("change", (e) => handleFilesSelected(e.target.files));
  dz.addEventListener("dragover", (e) => { e.preventDefault(); dz.classList.add("dragover"); });
  dz.addEventListener("dragleave", () => dz.classList.remove("dragover"));
  dz.addEventListener("drop", (e) => {
    e.preventDefault();
    dz.classList.remove("dragover");
    handleFilesSelected(e.dataTransfer.files);
  });
  $("start-upload-btn").addEventListener("click", runBatchUpload);

  // Viewer controls
  $("close-viewer-btn").addEventListener("click", () => $("viewer-modal").classList.add("hidden"));
  $("zoom-in-btn").addEventListener("click", () => { state.zoom = Math.min(2.5, state.zoom + 0.2); applyPreviewTransform(); });
  $("zoom-out-btn").addEventListener("click", () => { state.zoom = Math.max(0.5, state.zoom - 0.2); applyPreviewTransform(); });
  $("rotate-btn").addEventListener("click", () => { state.rotation = (state.rotation + 90) % 360; applyPreviewTransform(); });
  $("version-select").addEventListener("change", (e) => {
    if (state.activeDoc) loadPreviewImage(state.activeDoc.document.id, Number(e.target.value));
  });

  // Inline metadata save
  $("metadata-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!state.activeDoc) return;
    const fd = new FormData(e.target);
    const payload = {};
    for (const [k, v] of fd.entries()) payload[k] = v || null;
    payload.needs_review = e.target.elements["needs_review"].checked;
    await api(`/api/documents/${state.activeDoc.document.id}`, { method: "PATCH", json: payload });
    await openViewer(state.activeDoc.document.id);
    await Promise.all([loadDashboardStats(), runSearch()]);
  });

  // Upload vNext
  $("upload-version-btn").addEventListener("click", async () => {
    const file = $("new-version-file").files[0];
    if (!file || !state.activeDoc) return alert("Choose a scan file first.");
    const fd = new FormData();
    fd.append("file", file);
    fd.append("notes", $("new-version-notes").value || "Revised scan");
    await api(`/api/documents/${state.activeDoc.document.id}/versions`, { method: "POST", body: fd });
    $("new-version-file").value = "";
    $("new-version-notes").value = "";
    await openViewer(state.activeDoc.document.id);
    await Promise.all([loadDashboardStats(), runSearch()]);
  });

  // Archive / Restore
  $("archive-toggle-btn").addEventListener("click", async () => {
    if (!state.activeDoc) return;
    const d = state.activeDoc.document;
    const ep = d.is_archived ? "restore" : "archive";
    await api(`/api/documents/${d.id}/${ep}`, { method: "POST" });
    await openViewer(d.id);
    await Promise.all([loadDashboardStats(), runSearch()]);
  });

  // Admin-only Permanent Delete
  $("delete-doc-btn").addEventListener("click", async () => {
    if (!state.activeDoc) return;
    if (!confirm("Permanently delete this document? A DOCUMENT_DELETED block will remain on the blockchain.")) return;
    await api(`/api/documents/${state.activeDoc.document.id}`, { method: "DELETE" });
    $("viewer-modal").classList.add("hidden");
    await Promise.all([loadDashboardStats(), runSearch()]);
  });

  $("verify-chain-btn").addEventListener("click", async () => {
    const v = await api("/api/audit/verify");
    renderChainBanner(v);
  });

  $("export-audit-csv-btn").addEventListener("click", () => {
    window.open(`/api/audit/export/csv?token=${encodeURIComponent(state.token)}`, "_blank");
  });

  initSession();
});
