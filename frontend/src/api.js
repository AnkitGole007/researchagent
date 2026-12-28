// Streaming client for the Research Agent backend.
//
// The backend's POST /api/search returns Server-Sent Events. EventSource only
// supports GET, so we read the response body as a stream and parse the
// `data: {...}` frames ourselves.

// Map a backend PaperOut onto the field names the UI components expect
// (the original mockup used `rel`, `tooNew`, `arxiv`).
function normalizePaper(p) {
  return {
    ...p,
    rel: p.relevance,
    tooNew: p.too_new,
    gated: p.gated,  // Phase 4/M12: cohort uninformative for this field+age -- "ranked by relevance" state
    arxiv: p.arxiv_url,
    pdf: p.pdf_url,
  };
}

// Signed pass from POST /api/pass (Turnstile, launch plan L12), sent on every
// search and summary. Null while Turnstile is off.
let humanPass = null;
// Base URL of the small summary service; "" means this server.
let summaryBase = "";
export function setSummaryBase(url) { summaryBase = url || ""; }
const guardHeaders = () => (humanPass ? { "X-Human-Pass": humanPass } : {});

// FastAPI puts the reason for a 403 or 429 in `detail`; on a 422 it is a list of {msg}.
async function errorText(resp) {
  const fallback = `Server error (HTTP ${resp.status})`;
  try {
    const { detail } = await resp.json();
    if (Array.isArray(detail)) return detail.map((d) => d?.msg).filter(Boolean).join("; ") || fallback;
    return typeof detail === "string" && detail ? detail : fallback;
  } catch { return fallback; }
}

export async function fetchConfig() {
  try { return await (await fetch("/api/config")).json(); }
  catch { return {}; }
}

export async function requestPass(token) {
  try {
    const resp = await fetch("/api/pass", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ token }),
    });
    if (!resp.ok) return false;
    humanPass = (await resp.json()).pass;
    return true;
  } catch {
    return false;
  }
}

export async function streamSearch(req, { onStage, onDone, onError }) {
  let resp;
  try {
    resp = await fetch("/api/search", {
      method: "POST",
      headers: { "Content-Type": "application/json", ...guardHeaders() },
      body: JSON.stringify(req),
      // A proxy can hold a dead connection open. Cloud Run ends every request by 300 s.
      signal: AbortSignal.timeout(300_000),
    });
  } catch (e) {
    onError?.(`Could not reach the server: ${e.message}`);
    return;
  }

  if (!resp.ok || !resp.body) {
    onError?.(await errorText(resp));
    return;
  }

  const reader = resp.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let finished = false; // a "done" or "error" event arrived

  while (true) {
    let chunk;
    try {
      chunk = await reader.read();
    } catch (e) {
      if (!finished) onError?.(`The connection was lost before the search finished (${e.message}). Please try again.`);
      return;
    }
    const { value, done } = chunk;
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    let sep;
    while ((sep = buffer.indexOf("\n\n")) >= 0) {
      const frame = buffer.slice(0, sep);
      buffer = buffer.slice(sep + 2);

      const dataLine = frame.split("\n").find((l) => l.startsWith("data:"));
      if (!dataLine) continue;

      let payload;
      try {
        payload = JSON.parse(dataLine.slice(5).trim());
      } catch {
        continue;
      }

      if (payload.type === "stage") onStage?.(payload);
      else if (payload.type === "done") {
        finished = true;
        onDone?.({
          ...payload,
          papers: (payload.papers || []).map(normalizePaper),
        });
      } else if (payload.type === "error" && !finished) {
        finished = true;
        onError?.(payload.message, payload.search_anyway);
      }
    }
  }
  if (!finished) onError?.("The search ended before it finished. Please try again.");
}

// One paper's plain-English summary, made on demand (launch plan L4).
// Returns { status, summary, model }; summary is null when none could be made.
export async function fetchSummary(arxiv_id, byok = {}) {
  try {
    const resp = await fetch(`${summaryBase}/api/summary`, {
      method: "POST",
      headers: { "Content-Type": "application/json", ...guardHeaders() },
      body: JSON.stringify({ arxiv_id, ...byok }),
    });
    const body = resp.ok ? await resp.json() : {};
    return { status: resp.status, summary: body.summary || null, model: body.model || null };
  } catch {
    return { status: 0, summary: null, model: null };
  }
}
