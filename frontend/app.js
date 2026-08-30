const API_BASE = "http://127.0.0.1:5000/api";

let selectedFile = null;

/* =========================================================
   TABS
   ========================================================= */

document.querySelectorAll(".tab-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach(b => {
      b.classList.remove("active");
    });

    document.querySelectorAll(".tab-panel").forEach(p => {
      p.classList.remove("active");
    });

    btn.classList.add("active");

    const panel = document.getElementById(`tab-${btn.dataset.tab}`);

    if (panel) {
      panel.classList.add("active");
    }

    if (btn.dataset.tab === "history") {
      loadHistory();
    }
  });
});


/* =========================================================
   API HEALTH
   ========================================================= */

async function checkHealth() {
  const dot = document.getElementById("healthDot");
  const text = document.getElementById("healthText");

  if (!dot || !text) return;

  try {
    const res = await fetch(`${API_BASE}/health`);

    if (!res.ok) {
      throw new Error("Bad status");
    }

    await res.json();

    dot.className = "dot ok";
    text.textContent = "API online";

  } catch (e) {

    dot.className = "dot bad";
    text.textContent = "API unreachable";
  }
}

checkHealth();
setInterval(checkHealth, 20000);


/* =========================================================
   UPLOAD ELEMENTS
   ========================================================= */

const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("fileInput");
const dzEmpty = document.getElementById("dropzoneEmpty");
const previewImg = document.getElementById("previewImg");
const analyzeBtn = document.getElementById("analyzeBtn");
const clearBtn = document.getElementById("clearBtn");
const uploadError = document.getElementById("uploadError");


/* =========================================================
   FILE UPLOAD
   ========================================================= */

if (dropzone && fileInput) {

  dropzone.addEventListener("click", () => {
    fileInput.click();
  });

  dropzone.addEventListener("dragover", e => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });

  dropzone.addEventListener("dragleave", () => {
    dropzone.classList.remove("dragover");
  });

  dropzone.addEventListener("drop", e => {
    e.preventDefault();

    dropzone.classList.remove("dragover");

    if (e.dataTransfer.files.length) {
      handleFile(e.dataTransfer.files[0]);
    }
  });
}


if (fileInput) {

  fileInput.addEventListener("change", () => {

    if (fileInput.files.length) {
      handleFile(fileInput.files[0]);
    }

  });

}


/* =========================================================
   HANDLE SELECTED FILE
   ========================================================= */

function handleFile(file) {

  if (!file) return;

  hideError();

  selectedFile = file;

  const url = URL.createObjectURL(file);

  if (previewImg) {
    previewImg.src = url;
    previewImg.hidden = false;
  }

  if (dzEmpty) {
    dzEmpty.hidden = true;
  }

  if (analyzeBtn) {
    analyzeBtn.disabled = false;
  }

  if (clearBtn) {
    clearBtn.disabled = false;
  }

  resetResult();
}


/* =========================================================
   CLEAR FILE
   ========================================================= */

if (clearBtn) {

  clearBtn.addEventListener("click", () => {

    selectedFile = null;

    if (fileInput) {
      fileInput.value = "";
    }

    if (previewImg) {
      previewImg.hidden = true;
      previewImg.removeAttribute("src");
    }

    if (dzEmpty) {
      dzEmpty.hidden = false;
    }

    if (analyzeBtn) {
      analyzeBtn.disabled = true;
    }

    clearBtn.disabled = true;

    hideError();

    resetResult();
  });

}


/* =========================================================
   ERROR HANDLING
   ========================================================= */

function showError(msg) {

  if (!uploadError) return;

  uploadError.textContent = msg;
  uploadError.hidden = false;
}


function hideError() {

  if (!uploadError) return;

  uploadError.hidden = true;
}


/* =========================================================
   RESULT ELEMENTS
   ========================================================= */

const resultEmpty = document.getElementById("resultEmpty");
const resultLoading = document.getElementById("resultLoading");
const resultContent = document.getElementById("resultContent");


/* =========================================================
   RESET RESULT
   ========================================================= */

function resetResult() {

  if (resultContent) {
    resultContent.hidden = true;
  }

  if (resultLoading) {
    resultLoading.hidden = true;
  }

  if (resultEmpty) {
    resultEmpty.hidden = false;
  }
}


/* =========================================================
   SCORE COLOR
   ========================================================= */

function scoreColor(score) {

  if (score >= 70) {
    return "var(--good)";
  }

  if (score >= 40) {
    return "var(--warn)";
  }

  return "var(--bad)";
}


/* =========================================================
   RENDER ANALYSIS RESULT
   ========================================================= */

function renderResult(data) {

  if (!data) {
    throw new Error("No result received from API.");
  }

  if (resultEmpty) {
    resultEmpty.hidden = true;
  }

  if (resultLoading) {
    resultLoading.hidden = true;
  }

  if (resultContent) {
    resultContent.hidden = false;
  }


  /* -------------------------
     SCORE GAUGE
     ------------------------- */

  const pathLen = 172;

  const arc = document.getElementById("gaugeArc");

  if (arc && typeof data.quality_score === "number") {

    const score = Math.max(
      0,
      Math.min(100, data.quality_score)
    );

    const offset = pathLen * (1 - score / 100);

    arc.style.stroke = scoreColor(score);

    arc.setAttribute(
      "stroke-dasharray",
      pathLen
    );

    arc.setAttribute(
      "stroke-dashoffset",
      offset
    );
  }


  /* -------------------------
     SCORE VALUE
     ------------------------- */

  const scoreValue =
    document.getElementById("scoreValue");

  if (scoreValue) {

    scoreValue.textContent =
      data.quality_score ?? "—";

    scoreValue.style.color =
      scoreColor(data.quality_score);
  }


  /* -------------------------
     QUALITY LABEL
     ------------------------- */

  const badge =
    document.getElementById("labelBadge");

  if (badge) {

    badge.textContent =
      data.quality_label || "UNKNOWN";

    badge.className =
      "label-badge " +
      (data.quality_label || "");
  }


  /* -------------------------
     IMAGE DIMENSIONS
     ------------------------- */

  const metaLine =
    document.getElementById("metaLine");

  if (metaLine && data.image_stats) {

    metaLine.textContent =
      `${data.image_stats.width}×${data.image_stats.height}px`;
  }


  /* -------------------------
     CONFIDENCE
     ------------------------- */

  const confLine =
    document.getElementById("confLine");

  if (
    confLine &&
    data.explanation &&
    typeof data.explanation.quality_label_confidence === "number"
  ) {

    confLine.textContent =
      `Label confidence: ${(data.explanation.quality_label_confidence * 100).toFixed(1)}%`;
  }


  /* -------------------------
     ISSUES
     ------------------------- */

  const issuesList =
    document.getElementById("issuesList");

  if (issuesList) {

    issuesList.innerHTML = "";

    const issues =
      Array.isArray(data.issues)
        ? data.issues
        : [];

    if (!issues.length) {

      issuesList.innerHTML =
        '<div class="no-issues">✓ No significant issues detected</div>';

    } else {

      issues.forEach(issue => {

        const row =
          document.createElement("div");

        row.className =
          `issue-row ${issue.severity || ""}`;

        row.innerHTML = `
          <div style="flex:1">

            <div class="issue-type">
              ${(issue.type || "Unknown").replace(/_/g, " ")}
            </div>

            <div class="issue-badges">

              <span class="badge">
                severity: ${issue.severity || "unknown"}
              </span>

              <span class="badge">
                confidence: ${
                  typeof issue.confidence === "number"
                    ? (issue.confidence * 100).toFixed(0)
                    : 0
                }%
              </span>

            </div>

            <div class="issue-explain">
              ${issue.explanation || ""}
            </div>

          </div>
        `;

        issuesList.appendChild(row);
      });
    }
  }


  /* -------------------------
     KEY STATISTICS
     ------------------------- */

  const statsGrid =
    document.getElementById("statsGrid");

  if (statsGrid) {

    statsGrid.innerHTML = "";

    const stats =
      data.explanation &&
      data.explanation.key_statistics
        ? data.explanation.key_statistics
        : {};

    Object.entries(stats).forEach(([key, value]) => {

      const row =
        document.createElement("div");

      row.className =
        "stat-row";

      row.innerHTML = `
        <span>${key.replace(/_/g, " ")}</span>
        <span>${value}</span>
      `;

      statsGrid.appendChild(row);
    });
  }


  /* -------------------------
     METHOD
     ------------------------- */

  const methodText =
    document.getElementById("methodText");

  if (methodText) {

    methodText.textContent =
      data.explanation?.method || "";
  }
}


/* =========================================================
   ANALYZE IMAGE
   ========================================================= */

if (analyzeBtn) {

  analyzeBtn.addEventListener("click", async () => {

    if (!selectedFile) {
      return;
    }

    hideError();

    if (resultEmpty) {
      resultEmpty.hidden = true;
    }

    if (resultContent) {
      resultContent.hidden = true;
    }

    if (resultLoading) {
      resultLoading.hidden = false;
    }

    analyzeBtn.disabled = true;


    const formData = new FormData();

    formData.append(
      "image",
      selectedFile
    );


    try {

      const res = await fetch(
        `${API_BASE}/analyze`,
        {
          method: "POST",
          body: formData
        }
      );


      let data;

      try {
        data = await res.json();
      } catch {
        throw new Error(
          "Server returned an invalid response."
        );
      }


      if (!res.ok) {

        throw new Error(
          data.error ||
          `Request failed with status ${res.status}`
        );
      }


      console.log(
        "Analysis result:",
        data
      );


      renderResult(data);


    } catch (e) {

      console.error(
        "Analysis error:",
        e
      );

      if (resultLoading) {
        resultLoading.hidden = true;
      }

      if (resultEmpty) {
        resultEmpty.hidden = false;
      }

      showError(
        e.message ||
        "Something went wrong while analyzing the image."
      );


    } finally {

      analyzeBtn.disabled = false;
    }

  });

}


/* =========================================================
   HISTORY
   ========================================================= */

const historyGrid =
  document.getElementById("historyGrid");

const historyEmpty =
  document.getElementById("historyEmpty");

const labelFilter =
  document.getElementById("labelFilter");

const refreshHistoryBtn =
  document.getElementById("refreshHistoryBtn");


async function loadHistory() {

  if (!historyGrid || !historyEmpty) {
    return;
  }

  historyGrid.innerHTML = "";

  historyEmpty.hidden = false;

  historyEmpty.textContent =
    "Loading…";


  const params =
    new URLSearchParams({
      limit: "60"
    });


  if (
    labelFilter &&
    labelFilter.value
  ) {

    params.set(
      "label",
      labelFilter.value
    );
  }


  try {

    const res = await fetch(
      `${API_BASE}/history?${params.toString()}`
    );


    const data = await res.json();


    if (!res.ok) {

      throw new Error(
        data.error ||
        "Failed to load history"
      );
    }


    const results =
      Array.isArray(data.results)
        ? data.results
        : [];


    if (!results.length) {

      historyEmpty.textContent =
        "No analyses yet. Analyze an image to see it here.";

      historyEmpty.hidden = false;

      return;
    }


    historyEmpty.hidden = true;


    results.forEach(r => {

      const card =
        document.createElement("div");

      card.className =
        "history-card";


      const dateStr =
        new Date(
          r.created_at
        ).toLocaleString();


      card.innerHTML = `
        <img
          class="history-thumb"
          src="${r.thumbnail || ""}"
          alt="${r.filename || "Image"}"
        >

        <div class="history-body">

          <div
            class="history-score"
            style="color:${scoreColor(r.quality_score)}"
          >
            ${r.quality_score} · ${r.quality_label}
          </div>

          <div class="history-date">
            ${dateStr}
          </div>

        </div>
      `;


      card.addEventListener(
        "click",
        () => openHistoryModal(r)
      );


      historyGrid.appendChild(card);
    });


  } catch (e) {

    console.error(
      "History error:",
      e
    );

    historyEmpty.textContent =
      `Error loading history: ${e.message}`;

    historyEmpty.hidden = false;
  }
}


/* =========================================================
   HISTORY CONTROLS
   ========================================================= */

if (refreshHistoryBtn) {

  refreshHistoryBtn.addEventListener(
    "click",
    loadHistory
  );
}


if (labelFilter) {

  labelFilter.addEventListener(
    "change",
    loadHistory
  );
}


/* =========================================================
   HISTORY MODAL
   ========================================================= */

const modal =
  document.getElementById("historyModal");

const modalCard =
  document.getElementById("modalCard");

const modalBackdrop =
  document.getElementById("modalBackdrop");


/*
   IMPORTANT:

   Force the modal to be completely invisible and
   non-interactive when the page starts.

   This prevents the modal from blocking the upload
   area even if CSS [hidden] behaves unexpectedly.
*/

function forceCloseModal() {

  if (!modal) return;

  modal.hidden = true;
  modal.style.display = "none";
  modal.style.pointerEvents = "none";

  if (modalBackdrop) {

    modalBackdrop.style.display = "none";
    modalBackdrop.style.pointerEvents = "none";
  }

  if (modalCard) {

    modalCard.style.display = "none";
    modalCard.style.pointerEvents = "none";
  }
}


/* Force modal closed immediately */
forceCloseModal();


/* Also force it closed after DOM is ready */
document.addEventListener(
  "DOMContentLoaded",
  () => {
    forceCloseModal();
  }
);


/* =========================================================
   OPEN HISTORY MODAL
   ========================================================= */

function openHistoryModal(r) {

  if (!modal || !modalCard) {
    console.warn(
      "History modal elements not found."
    );

    return;
  }


  const issues =
    Array.isArray(r.issues)
      ? r.issues
      : [];


  const issuesHtml =
    issues.length

      ? issues.map(i => `

          <div class="issue-row ${i.severity || ""}">

            <div style="flex:1">

              <div class="issue-type">
                ${(i.type || "Unknown").replace(/_/g, " ")}
              </div>

              <div class="issue-badges">

                <span class="badge">
                  severity: ${i.severity || "unknown"}
                </span>

                <span class="badge">
                  confidence: ${
                    typeof i.confidence === "number"
                      ? (i.confidence * 100).toFixed(0)
                      : 0
                  }%
                </span>

              </div>

              <div class="issue-explain">
                ${i.explanation || ""}
              </div>

            </div>

          </div>

        `).join("")

      : `
          <div class="no-issues">
            ✓ No significant issues detected
          </div>
        `;


  modalCard.innerHTML = `

    <button
      class="modal-close"
      id="modalCloseBtn"
      type="button"
    >
      ✕
    </button>

    <img
      src="${r.thumbnail || ""}"
      style="
        width:100%;
        max-height:280px;
        object-fit:contain;
        border-radius:8px;
        margin-bottom:16px;
        background:#0c1113;
      "
      alt="${r.filename || "Image"}"
    >

    <div class="label-badge ${r.quality_label || ""}">
      ${r.quality_label || "UNKNOWN"}
    </div>

    <h3
      style="
        margin:10px 0 2px 0;
        font-family:var(--mono);
        font-size:20px;
      "
    >
      ${r.quality_score}/100
    </h3>

    <div class="meta-line">
      ${r.filename || "Unknown file"}
      ·
      ${r.width || 0}×${r.height || 0}px
      ·
      ${new Date(r.created_at).toLocaleString()}
    </div>

    <h3 class="section-title">
      Detected Issues
    </h3>

    <div class="issues-list">
      ${issuesHtml}
    </div>
  `;


  /* -----------------------------------------
     OPEN MODAL
     ----------------------------------------- */

  modal.hidden = false;

  modal.style.display = "flex";
  modal.style.pointerEvents = "auto";


  if (modalBackdrop) {

    modalBackdrop.style.display = "block";
    modalBackdrop.style.pointerEvents = "auto";
  }


  modalCard.style.display = "block";
  modalCard.style.pointerEvents = "auto";


  const closeButton =
    document.getElementById(
      "modalCloseBtn"
    );


  if (closeButton) {

    closeButton.addEventListener(
      "click",
      closeModal
    );
  }
}


/* =========================================================
   CLOSE MODAL
   ========================================================= */

function closeModal() {

  forceCloseModal();
}


/* =========================================================
   BACKDROP CLICK
   ========================================================= */

if (modalBackdrop) {

  modalBackdrop.addEventListener(
    "click",
    closeModal
  );
}


/* =========================================================
   ESC KEY CLOSES MODAL
   ========================================================= */

document.addEventListener(
  "keydown",
  e => {

    if (
      e.key === "Escape" &&
      modal &&
      !modal.hidden
    ) {

      closeModal();
    }
  }
);


/* =========================================================
   FINAL STARTUP SAFETY
   ========================================================= */

/*
   Make absolutely sure the modal cannot block the
   application when the page first loads.
*/

setTimeout(() => {

  if (modal && modal.hidden) {
    forceCloseModal();
  }

}, 100);