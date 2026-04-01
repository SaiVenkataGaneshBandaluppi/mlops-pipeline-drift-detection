/**
 * MLOps Pipeline Monitor — Dashboard logic
 * Polls the API every 30 seconds and updates all UI elements.
 */

const API_BASE = "";
const REFRESH_INTERVAL_MS = 30_000;

// Chart instances (kept to allow data updates without re-rendering)
let driftHistoryChart = null;
let featureDriftChart = null;

// ---------------------------------------------------------------------------
// Utility helpers
// ---------------------------------------------------------------------------

function formatTimestamp(iso) {
  if (!iso) return "—";
  try {
    return new Date(iso + "Z").toLocaleString(undefined, {
      dateStyle: "short",
      timeStyle: "medium",
    });
  } catch {
    return iso;
  }
}

function formatPercent(value) {
  if (value === null || value === undefined) return "—";
  return (value * 100).toFixed(1) + "%";
}

function formatFloat(value, decimals = 4) {
  if (value === null || value === undefined) return "—";
  return Number(value).toFixed(decimals);
}

function safeGet(url) {
  return fetch(url, { credentials: "omit" })
    .then((res) => {
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      return res.json();
    })
    .catch((err) => {
      console.error(`Failed to fetch ${url}:`, err);
      return null;
    });
}

// ---------------------------------------------------------------------------
// Chart builders
// ---------------------------------------------------------------------------

const CHART_DEFAULTS = {
  responsive: true,
  maintainAspectRatio: true,
  plugins: {
    legend: { labels: { color: "#94a3b8", font: { size: 11 } } },
    tooltip: { backgroundColor: "#1a1d27", titleColor: "#e2e8f0", bodyColor: "#94a3b8" },
  },
  scales: {
    x: {
      ticks: { color: "#64748b", font: { size: 11 } },
      grid: { color: "rgba(42,45,58,0.6)" },
    },
    y: {
      ticks: { color: "#64748b", font: { size: 11 } },
      grid: { color: "rgba(42,45,58,0.6)" },
    },
  },
};

function buildDriftHistoryChart(data) {
  const ctx = document.getElementById("drift-history-chart").getContext("2d");
  const labels = data.map((d) => formatTimestamp(d.timestamp));
  const scores = data.map((d) => d.drift_score);

  if (driftHistoryChart) {
    driftHistoryChart.data.labels = labels;
    driftHistoryChart.data.datasets[0].data = scores;
    driftHistoryChart.update("none");
    return;
  }

  driftHistoryChart = new Chart(ctx, {
    type: "line",
    data: {
      labels,
      datasets: [
        {
          label: "Drift Score",
          data: scores,
          borderColor: "#6c63ff",
          backgroundColor: "rgba(108,99,255,0.1)",
          pointBackgroundColor: scores.map((s) => (s > 0.1 ? "#ef4444" : "#22c55e")),
          pointRadius: 5,
          tension: 0.3,
          fill: true,
        },
        {
          label: "Threshold (0.1)",
          data: Array(labels.length).fill(0.1),
          borderColor: "#f59e0b",
          borderDash: [6, 3],
          pointRadius: 0,
          fill: false,
        },
      ],
    },
    options: {
      ...CHART_DEFAULTS,
      scales: {
        ...CHART_DEFAULTS.scales,
        y: { ...CHART_DEFAULTS.scales.y, min: 0, max: 1 },
      },
    },
  });
}

function buildFeatureDriftChart(featureScores) {
  const ctx = document.getElementById("feature-drift-chart").getContext("2d");
  const labels = Object.keys(featureScores);
  const scores = Object.values(featureScores);
  const colors = scores.map((s) => (s > 0.1 ? "#ef4444" : "#6c63ff"));

  if (featureDriftChart) {
    featureDriftChart.data.labels = labels;
    featureDriftChart.data.datasets[0].data = scores;
    featureDriftChart.data.datasets[0].backgroundColor = colors;
    featureDriftChart.update("none");
    return;
  }

  featureDriftChart = new Chart(ctx, {
    type: "bar",
    data: {
      labels,
      datasets: [
        {
          label: "Drift Score",
          data: scores,
          backgroundColor: colors,
          borderRadius: 4,
        },
      ],
    },
    options: {
      ...CHART_DEFAULTS,
      scales: {
        ...CHART_DEFAULTS.scales,
        x: { ...CHART_DEFAULTS.scales.x, ticks: { ...CHART_DEFAULTS.scales.x.ticks, maxRotation: 45 } },
        y: { ...CHART_DEFAULTS.scales.y, min: 0, max: 1 },
      },
    },
  });
}

// ---------------------------------------------------------------------------
// UI updaters
// ---------------------------------------------------------------------------

function updateKpis(summary) {
  const metrics = summary.latest_metrics;
  const drift = summary.latest_drift;

  document.getElementById("kpi-total").textContent =
    summary.total_predictions.toLocaleString();

  document.getElementById("kpi-accuracy").textContent = metrics
    ? formatPercent(metrics.accuracy)
    : "—";
  document.getElementById("kpi-auc").textContent = metrics
    ? formatFloat(metrics.auc, 3)
    : "—";
  document.getElementById("kpi-f1").textContent = metrics
    ? formatFloat(metrics.f1, 3)
    : "—";

  if (drift) {
    document.getElementById("kpi-drift-score").textContent = formatFloat(
      drift.overall_drift_score,
      4
    );
    const statusEl = document.getElementById("kpi-drift-status");
    if (drift.drift_detected) {
      statusEl.textContent = "DRIFT";
      statusEl.style.color = "#ef4444";
    } else {
      statusEl.textContent = "STABLE";
      statusEl.style.color = "#22c55e";
    }
  }
}

function updateDriftAlert(drift) {
  const alertEl = document.getElementById("drift-alert");
  const badgeEl = document.getElementById("drift-badge");

  if (!drift) return;

  if (drift.drift_detected) {
    alertEl.classList.remove("alert--hidden");
    badgeEl.textContent = "DRIFT";
    badgeEl.className = "badge badge--danger";
  } else {
    alertEl.classList.add("alert--hidden");
    badgeEl.textContent = "STABLE";
    badgeEl.className = "badge badge--ok";
  }
}

function updatePredictionsTable(predictions) {
  const tbody = document.getElementById("predictions-tbody");
  if (!predictions || predictions.length === 0) {
    tbody.innerHTML =
      '<tr><td colspan="4" class="empty-row">No predictions yet</td></tr>';
    return;
  }

  tbody.innerHTML = predictions
    .map(
      (p) => `
      <tr>
        <td>${p.id}</td>
        <td>${formatTimestamp(p.timestamp)}</td>
        <td class="${p.prediction === 1 ? "pred-positive" : "pred-negative"}">
          ${p.prediction === 1 ? "&gt;50K" : "≤50K"}
        </td>
        <td>${formatPercent(p.probability)}</td>
      </tr>`
    )
    .join("");
}

function updateLastRefresh() {
  const el = document.getElementById("last-refresh");
  el.textContent = "Updated " + new Date().toLocaleTimeString();
}

// ---------------------------------------------------------------------------
// Main data fetch cycle
// ---------------------------------------------------------------------------

async function refreshDashboard() {
  const [summary, history] = await Promise.all([
    safeGet(`${API_BASE}/monitor/summary`),
    safeGet(`${API_BASE}/monitor/history?limit=30`),
  ]);

  if (summary) {
    updateKpis(summary);
    updateDriftAlert(summary.latest_drift);
    updatePredictionsTable(summary.recent_predictions);

    if (summary.latest_drift && summary.latest_drift.feature_scores) {
      buildFeatureDriftChart(summary.latest_drift.feature_scores);
    }
  }

  if (history && history.history && history.history.length > 0) {
    buildDriftHistoryChart(history.history.slice().reverse());
  }

  updateLastRefresh();
}

// ---------------------------------------------------------------------------
// Bootstrap
// ---------------------------------------------------------------------------

document.addEventListener("DOMContentLoaded", () => {
  refreshDashboard();
  setInterval(refreshDashboard, REFRESH_INTERVAL_MS);
});
