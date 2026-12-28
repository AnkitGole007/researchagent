import HumanGate from "./HumanGate.jsx";
import { useState, useEffect, useRef } from "react";
import { streamSearch, fetchSummary, fetchConfig, setSummaryBase } from "./api";

// Pipeline stages — labels for the loader and the "How it works" panel.
// (Detail strings are also streamed live from the backend per stage.)
// Re-derived from this repo's actual post-LanceDB pipeline (backend/runner.py
// STAGE_NAMES), not copied from the reference repo's stale 6-stage BM25/FAISS
// loader — see docs/PLAN.md's F-01..F-06 "Critical mismatch" note.
const STEPS = [
  { n:"1", name:"Fetch & Filter", d:"Whole corpus → date window", t:"0.5s" },
  { n:"2", name:"Hybrid Retrieval", d:"QIL + LanceDB FTS/vector RRF", t:"1.5s" },
  { n:"3", name:"Semantic Rerank", d:"SPECTER2 asymmetric retrieval", t:"2.0s" },
  { n:"4", name:"Precision Rerank", d:"CrossEncoder", t:"2.5s" },
  { n:"5", name:"Classify", d:"Primary / secondary / off-topic", t:"0.5s" },
  { n:"6", name:"Attention Score", d:"Moneyball cohort-percentile engine", t:"6.0s" },
];

// Chat models offered per provider (mirrors the Streamlit app). The first
// entry is the default. "basic" and "ollama_local" need no key or model.
// An empty list means "free-text model input" instead of a fixed dropdown --
// used for catalogs too large (openrouter) or too user-specific (ollama) to
// hardcode.
const MODELS = {
  openai: ["gpt-5.2", "gpt-5", "gpt-5-mini", "gpt-4.1-mini", "gpt-4o-mini", "o1"],
  gemini: ["gemini-3-pro-preview", "gemini-3-flash-preview", "gemini-2.5-flash", "gemini-2.5-pro"],
  groq: ["qwen/qwen3.8-27b", "openai/gpt-oss-120b"],
  anthropic: ["claude-sonnet-5", "claude-opus-4-8", "claude-haiku-4-5-20251001"],
  openrouter: [],
  ollama_local: [],
  ollama_cloud: [],
};
const MODEL_PLACEHOLDER = {
  openrouter: "e.g. anthropic/claude-sonnet-4.5",
  ollama_local: "e.g. llama3.2 (must be pulled locally)",
  ollama_cloud: "e.g. gpt-oss:120b",
};
const PROVIDER_LABELS = {
  openai: "OpenAI", gemini: "Gemini", groq: "Groq", free: "Local",
  anthropic: "Anthropic", openrouter: "OpenRouter",
  ollama_local: "Ollama (Local)", ollama_cloud: "Ollama (Cloud)",
};

// Relevance tag labels in user language (docs/asta-ui-comparison-design.md §4).
// The numeric score is only ever shown alongside "Relevant" — never for
// "Somewhat Relevant"/"Off-topic" — because it's only calibrated on the
// cross_encoder path (see Card's relevance_basis check).
const FOCUS_LABELS = { primary: "Relevant", secondary: "Somewhat Relevant", "off-topic": "Off-topic" };

// QIL's `source` field, for the "How your query was read" panel (§3) — not
// technical jargon, just which pass produced the query breakdown.
const QIL_SOURCE_LABELS = { llm_groq: "Groq", llm_openrouter: "OpenRouter", rules: "keyword rules" };
// Phase 1 split-pane layout (docs/asta-ui-comparison-design.md §10): results
// are paginated in flat rank order, independent of primary/secondary grouping.
const PAGE_SIZE = 10;
// Same limits as SearchRequest in backend/models.py.
const QUERY_MAX = 2000;
const EXCLUDE_MAX = 300;

// The database is updated once a week. 10 days means one weekly update was missed.
const STALE_DAYS_THRESHOLD = 10;

// Truncated page-number list for the pagination footer, e.g. [1,'…',4,5,6,'…',12].
// Always keeps the first/last page and a small window around the current one so
// the footer stays a fixed height regardless of how many pages there are.
function pageNumbers(total, current) {
  const nums = [];
  for (let i = 1; i <= total; i++) {
    if (i === 1 || i === total || Math.abs(i - current) <= 1) nums.push(i);
  }
  const out = [];
  let prev = 0;
  for (const n of nums) {
    if (prev && n - prev > 1) out.push("…");
    out.push(n);
    prev = n;
  }
  return out;
}

const KEY_HELP = {
  openai: "Get a key from platform.openai.com. Kept in memory for this session only.",
  gemini: "Get a key from Google AI Studio. Kept in memory for this session only.",
  groq: "Free at console.groq.com. Kept in memory for this session only.",
  anthropic: "Get a key from console.anthropic.com. Kept in memory for this session only.",
  openrouter: "Get a key from openrouter.ai/keys. Proxies most model providers through one API. Kept in memory for this session only.",
  ollama_cloud: "Get a key from ollama.com. Kept in memory for this session only.",
};

const Chev = ({open,s=14}) => <svg width={s} height={s} viewBox="0 0 16 16" fill="none" style={{transform:open?"rotate(180deg)":"none",transition:"transform 0.2s"}}><path d="M4 6L8 10L12 6" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round"/></svg>;
const XIcon = () => <svg width="18" height="18" viewBox="0 0 20 20" fill="none"><path d="M5 5L15 15M15 5L5 15" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round"/></svg>;
const SunIcon = () => <svg width="17" height="17" viewBox="0 0 20 20" fill="none"><circle cx="10" cy="10" r="4" stroke="currentColor" strokeWidth="1.5"/><path d="M10 1.5V3.5M10 16.5V18.5M18.5 10H16.5M3.5 10H1.5M15.9 4.1L14.5 5.5M5.5 14.5L4.1 15.9M15.9 15.9L14.5 14.5M5.5 5.5L4.1 4.1" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round"/></svg>;
const MoonIcon = () => <svg width="17" height="17" viewBox="0 0 20 20" fill="none"><path d="M17 12.5A7.5 7.5 0 1 1 7.5 3a6 6 0 0 0 9.5 9.5Z" stroke="currentColor" strokeWidth="1.5" strokeLinejoin="round"/></svg>;
const MenuIcon = () => <svg width="20" height="20" viewBox="0 0 20 20" fill="none"><path d="M3 6H17M3 10H17M3 14H17" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round"/></svg>;
const Ext = () => <svg width="10" height="10" viewBox="0 0 12 12" fill="none" style={{marginLeft:3,opacity:0.4}}><path d="M4.5 1.5H2C1.72 1.5 1.5 1.72 1.5 2V10C1.5 10.28 1.72 10.5 2 10.5H10C10.28 10.5 10.5 10.28 10.5 10V7.5M7 1.5H10.5V5M10.5 1.5L5.5 6.5" stroke="currentColor" strokeWidth="1" strokeLinecap="round" strokeLinejoin="round"/></svg>;

// Shown only when a field is full, so a cut paste is never silent.
function LimitNote({ value, max, pad }) {
  if (value.length < max) return null;
  return <div role="status" style={{ fontSize:11, color:"var(--dim)", padding:pad, lineHeight:1.4 }}>Limit reached: {max} characters. Longer text is cut.</div>;
}

function Card({ p, i, byok, onSummary, byRules }) {
  const [open, setOpen] = useState(false);
  const [showAbstract, setShowAbstract] = useState(false);
  // Summaries are made on demand when a card opens (launch plan L4).
  // "idle" | "loading" | "failed" | "limited"; a loaded summary lives on p.summary.
  const [summaryState, setSummaryState] = useState("idle");
  useEffect(() => {
    if (!open || p.summary || summaryState !== "idle") return;
    setSummaryState("loading");
    fetchSummary(p.arxiv_id, byok).then((r) => {
      if (r.summary) onSummary(p.arxiv_id, r.summary, r.model);
      else setSummaryState(r.status === 429 ? "limited" : "failed");
    });
  }, [open]);
  return (
    <div className="result-card" style={{
      padding:"18px 20px", marginBottom:10,
      background:"var(--card)", borderRadius:14, border:"1px solid var(--line)",
      opacity:0, animation:`up 0.35s ease ${i*0.06}s forwards`,
    }}>
      <div style={{ display:"flex", gap:14, alignItems:"flex-start" }}>
        <div style={{
          width:32, height:32, borderRadius:8,
          background: (p.tooNew || p.gated) ? "var(--warm)" : "var(--teal)",
          color:"#fff", display:"flex", alignItems:"center", justifyContent:"center",
          fontFamily:"var(--mono)", fontSize:13, fontWeight:600, flexShrink:0, marginTop:1,
        }}>{p.rank}</div>
        <div style={{ flex:1, minWidth:0 }}>
          <div style={{ display:"flex", gap:8, marginBottom:4, flexWrap:"wrap", alignItems:"center" }}>
            {/* relevance_basis: only "cross_encoder" carries a calibrated score
                (absolute threshold); "embedding" is a rank-percentile fallback with
                a different meaning for the same field — no number shown for that
                path. See docs/asta-ui-comparison-design.md §4. */}
            <span
              className="rel-tag"
              tabIndex={p.relevance_basis === "cross_encoder" ? 0 : -1}
              style={{
                fontSize:9, fontWeight:700, textTransform:"uppercase", letterSpacing:"0.08em",
                color: p.focus==="primary" ? "var(--teal)" : "var(--dim)",
                background: p.focus==="primary" ? "var(--teal-soft)" : "var(--line)",
                padding:"2px 7px", borderRadius:4,
                cursor: p.relevance_basis === "cross_encoder" ? "help" : "default",
              }}
            >
              {FOCUS_LABELS[p.focus] || p.focus}
              {p.relevance_basis === "cross_encoder" && (
                <span className="rel-score">{Math.round(p.rel*100)}% relevant</span>
              )}
            </span>
            {p.venue && <span style={{ fontSize:10, color:"var(--dim)", fontWeight:500 }}>{p.venue}</span>}
          </div>
          <a href={p.arxiv} target="_blank" rel="noopener noreferrer" style={{
            fontSize:14, fontWeight:600, color:"var(--teal)", textDecoration:"none",
            margin:"2px 0 5px", lineHeight:1.4, fontFamily:"var(--serif)",
            display:"inline-flex", alignItems:"baseline", gap:2,
          }}>{p.title}<Ext/></a>
          <div style={{ fontSize:11, color:"var(--dim)" }}>{p.authors.slice(0,3).join(", ")}{p.authors.length>3?" et al.":""}</div>
          {/* Collapsed-only triage snippet — no clamp, so the full matched
              sentence is readable without needing to expand (docs/asta-ui-comparison-design.md §5). */}
          {!open && p.evidence && p.evidence[0] && (
            <p style={{
              fontSize:11.5, color:"var(--dim)", fontStyle:"italic", fontFamily:"var(--serif)",
              margin:"6px 0 0", lineHeight:1.5, opacity:0.8,
            }}>
              "{p.evidence[0]}"
            </p>
          )}
        </div>
        <div style={{ textAlign:"right", flexShrink:0 }}>
          {/* Rules ranking has no attention score, only relevance (byRules). */}
          <div style={{ fontSize:20, fontWeight:700, fontFamily:"var(--mono)", color:(p.tooNew||p.gated)?"var(--warm)":"var(--teal)" }}>{byRules ? (p.relevance_basis === "cross_encoder" ? `${Math.round(p.rel*100)}%` : "—") : (p.tooNew||p.gated)?"—":p.score}</div>
          <div style={{ fontSize:8, color:"var(--dim)", textTransform:"uppercase", letterSpacing:"0.06em", marginTop:2 }}>{byRules?"relevance":p.tooNew?"new":p.gated?"n/a":"attention"}</div>
        </div>
      </div>

      {open && (
        <div style={{ marginTop:14, paddingTop:14, borderTop:"1px solid var(--line)", animation:"up 0.2s ease" }}>
          {p.summary ? (
            <>
              <p style={{ fontSize:13, lineHeight:1.7, color:"var(--fg)", margin:"0 0 4px", fontWeight:500, whiteSpace:"pre-line" }}>{p.summary}</p>
              <div style={{ fontSize:10, color:"var(--dim)", marginBottom:12 }}>Summary by {p.summary_model}, from the title and abstract only</div>
            </>
          ) : summaryState !== "idle" && (
            <p style={{ fontSize:12, color:"var(--dim)", margin:"0 0 12px" }}>
              {summaryState === "loading" ? "Writing a plain-English summary…"
                : summaryState === "limited" ? "Summary limit reached for now. Try again later."
                : "No summary available for this paper right now."}
            </p>
          )}
          {p.evidence && p.evidence.length > 0 && (
            <div style={{ marginBottom:12 }}>
              {p.evidence.map((e,j) => (
                <p key={j} style={{
                  fontSize:12.5, color:"var(--fg)", fontStyle:"italic", fontFamily:"var(--serif)",
                  lineHeight:1.6, opacity:0.85, margin:j===0?"0 0 8px":"8px 0 0",
                }}>"{e}"</p>
              ))}
            </div>
          )}
          <div style={{ marginBottom:12 }}>
            {p.why.map((w,j) => <div key={j} style={{ fontSize:11, color:"var(--fg)", marginBottom:3, paddingLeft:10, borderLeft:"2px solid var(--teal-soft)", opacity:0.75, lineHeight:1.5 }}>{w}</div>)}
          </div>
          <button onClick={() => setShowAbstract(!showAbstract)} style={{
            width:"100%", background:"var(--cream)", border:"1px solid var(--line)", borderRadius:8,
            padding:"9px 12px", cursor:"pointer", fontFamily:"var(--sans)", fontSize:12, fontWeight:600,
            color:"var(--fg)", display:"flex", alignItems:"center", justifyContent:"space-between",
          }}>
            Abstract <Chev open={showAbstract} s={12}/>
          </button>
          {showAbstract && (
            <>
              <p style={{ fontSize:13, lineHeight:1.7, color:"var(--fg)", margin:"10px 0 0", opacity:0.85, animation:"up 0.2s ease" }}>{p.abstract}</p>
              {p.source && (
                <div style={{ fontSize:10, color:"var(--dim)", marginTop:6 }}>
                  Abstract from {p.source}. <a href={p.arxiv} target="_blank" rel="noopener noreferrer" style={{ color:"var(--teal)" }}>View source page</a>
                </div>
              )}
            </>
          )}
        </div>
      )}

      <div style={{ display:"flex", justifyContent:"flex-end" }}>
        <button onClick={() => setOpen(!open)} style={{
          background:"none", border:"none", cursor:"pointer", fontFamily:"var(--sans)",
          fontSize:11, fontWeight:600, color:"var(--teal)", padding:"10px 0 0",
          display:"flex", alignItems:"center", gap:4,
        }}>
          {open ? "Collapse" : "Show Evidence"} <Chev open={open} s={11}/>
        </button>
      </div>
    </div>
  );
}

function Drawer({ open, onClose, title, children, width=300 }) {
  if (!open) return null;
  return <>
    <div onClick={onClose} style={{ position:"fixed", inset:0, background:"rgba(28,48,65,0.18)", zIndex:90, animation:"fadeIn 0.2s ease" }}/>
    <div style={{ position:"fixed", top:0, right:0, bottom:0, width, background:"var(--cream)", zIndex:100, borderLeft:"1px solid var(--line)", animation:"slideIn 0.25s ease", display:"flex", flexDirection:"column", overflowY:"auto" }}>
      <div style={{ display:"flex", justifyContent:"space-between", alignItems:"center", padding:"18px 22px", borderBottom:"1px solid var(--line)" }}>
        <span style={{ fontFamily:"var(--serif)", fontSize:17, fontWeight:600, color:"var(--fg)" }}>{title}</span>
        <button onClick={onClose} style={{ background:"none", border:"none", cursor:"pointer", color:"var(--dim)", padding:2 }}><XIcon/></button>
      </div>
      <div style={{ padding:"20px 22px", flex:1 }}>{children}</div>
    </div>
  </>;
}

// "Thinking process" rail (docs/asta-ui-comparison-design.md §10) — during an
// active search it shows live stage progress; once results land it collapses
// to a thin strip (click to re-expand) and, when open, doubles as the
// search-again panel + the "How your query was read" QIL summary that used
// to live inline in the results column.
function Rail({
  mode, open, onToggle,
  q, setQ, range, setRange, provider, changeProvider, apiKey, setApiKey, model, setModel,
  needsKey, exclude, setExclude, showExclude, setShowExclude, canSearch, onSearch, error,
  step, stageDetails, meta, maxResults, setMaxResults,
}) {
  if (!open) {
    return (
      <button onClick={onToggle} className="rail-collapsed" style={{
        flexShrink:0, background:"var(--card)", border:"none", borderLeft:"1px solid var(--line)",
        cursor:"pointer", display:"flex", alignItems:"center", justifyContent:"center", padding:"20px 0",
      }}>
        <span className="rail-collapsed-label" style={{
          fontSize:11, fontWeight:600, color:"var(--dim)", letterSpacing:"0.06em", textTransform:"uppercase",
        }}>Thinking process</span>
      </button>
    );
  }
  return (
    <div className="rail" style={{
      flexShrink:0, background:"var(--card)", borderLeft:"1px solid var(--line)",
      padding:"20px 18px 40px", animation:"up 0.25s ease",
    }}>
      <div style={{ display:"flex", justifyContent:"space-between", alignItems:"center", marginBottom:16 }}>
        <span style={{ fontFamily:"var(--serif)", fontSize:14, fontWeight:600 }}>Thinking process</span>
        {mode === "results" && (
          <button onClick={onToggle} style={{ background:"none", border:"none", cursor:"pointer", color:"var(--dim)", padding:2 }}><XIcon/></button>
        )}
      </div>

      {mode === "loading" && (
        <>
          <div style={{ fontSize:12, color:"var(--dim)", marginBottom:16, lineHeight:1.5 }}>{q}</div>

          {/* Real animated progress bar (docs/asta-ui-comparison-design.md Phase 2) — driven
              by the same live `step` index as the checklist below, not a fake timer. The
              per-stage checklist stays too: it carries real live detail text (stageDetails)
              that a bar alone can't show, so this is additive, not a literal replacement. */}
          <div style={{ marginBottom:18 }}>
            <div style={{ display:"flex", justifyContent:"space-between", fontSize:10.5, color:"var(--dim)", marginBottom:6 }}>
              <span>Step {Math.min(step, STEPS.length)} of {STEPS.length}</span>
              <span>{Math.round((Math.min(step, STEPS.length) / STEPS.length) * 100)}%</span>
            </div>
            <div style={{ height:6, borderRadius:3, background:"var(--line)", overflow:"hidden" }}>
              <div
                className={step < STEPS.length ? "progress-fill" : ""}
                style={{
                  width:`${Math.min(100, (step / STEPS.length) * 100)}%`, height:"100%", borderRadius:3,
                  background:"linear-gradient(90deg, var(--teal), var(--teal-grad-3))",
                  transition:"width 0.5s cubic-bezier(0.4,0,0.2,1)",
                }}
              />
            </div>
          </div>

          {STEPS.map((s,i) => (
            <div key={i} style={{ display:"flex", alignItems:"center", gap:9, padding:"7px 0", opacity:i<step?1:i===step?0.5:0.15, transition:"opacity 0.3s" }}>
              <div style={{
                width:22, height:22, borderRadius:"50%", flexShrink:0,
                background:i<step?"var(--teal)":"var(--line)", color:i<step?"#fff":"var(--dim)",
                display:"flex", alignItems:"center", justifyContent:"center",
                fontSize:10, fontFamily:"var(--mono)", fontWeight:600, transition:"all 0.3s",
              }}>{i<step?"✓":s.n}</div>
              <div style={{ flex:1, minWidth:0 }}>
                <div style={{ fontSize:12, fontWeight:600 }}>{s.name}</div>
                <div style={{ fontSize:10.5, color:"var(--dim)" }}>{stageDetails[i] || s.d}</div>
              </div>
              {i===step && <div style={{ width:5, height:5, borderRadius:"50%", background:"var(--teal)", animation:"pulse 1s infinite", flexShrink:0 }}/>}
            </div>
          ))}
        </>
      )}

      {mode === "results" && (
        <>
          <textarea value={q} onChange={e=>setQ(e.target.value)} rows={3} maxLength={QUERY_MAX}
            onKeyDown={e => { if(e.key==="Enter" && !e.shiftKey){e.preventDefault(); onSearch();} }}
            style={{ width:"100%", padding:"10px 12px", borderRadius:8, border:"1px solid var(--line)", fontSize:13, fontFamily:"var(--sans)", background:"var(--cream)", color:"var(--fg)", resize:"none", lineHeight:1.5, marginBottom:8 }}
          />
          <LimitNote value={q} max={QUERY_MAX} pad="0 0 8px" />
          <div style={{ display:"flex", gap:6, flexWrap:"wrap", marginBottom:8 }}>
            <select value={range} onChange={e=>setRange(e.target.value)} style={{ padding:"6px 8px", borderRadius:7, border:"1px solid var(--line)", fontSize:11, fontFamily:"var(--sans)", background:"var(--cream)", color:"var(--fg)", cursor:"pointer" }}>
              <option>Last 3 Days</option><option>Last Week</option><option>Last Month</option><option>Last 3 Months</option><option>Last 2 Years</option>
            </select>
            <select value={provider} onChange={e=>changeProvider(e.target.value)} style={{ padding:"6px 8px", borderRadius:7, border:"1px solid var(--line)", fontSize:11, fontFamily:"var(--sans)", background:"var(--cream)", color:"var(--fg)", cursor:"pointer" }}>
              <option value="basic">Free (no key)</option><option value="openai">OpenAI</option><option value="gemini">Gemini 3</option><option value="groq">Groq</option><option value="anthropic">Anthropic</option><option value="openrouter">OpenRouter</option><option value="ollama_local">Ollama (Local)</option><option value="ollama_cloud">Ollama (Cloud)</option>
            </select>
            <label style={{ display:"flex", alignItems:"center", gap:6, padding:"6px 8px", borderRadius:7, border:"1px solid var(--line)", fontSize:11, fontFamily:"var(--sans)", color:"var(--dim)" }}>
              Results
              <input type="range" className="results-slider" min={1} max={20} step={1}
                value={maxResults} onChange={e=>setMaxResults(Number(e.target.value))} />
              <span style={{ color:"var(--fg)", fontFamily:"var(--mono)", fontWeight:600, minWidth:16, textAlign:"right" }}>{maxResults}</span>
            </label>
          </div>
          {provider !== "basic" && (
            <div style={{ display:"flex", flexDirection:"column", gap:6, marginBottom:8 }}>
              {needsKey && (
                <input value={apiKey} onChange={e=>setApiKey(e.target.value)} type="password" placeholder={`${PROVIDER_LABELS[provider]} API key`}
                  style={{ padding:"7px 9px", borderRadius:7, border:"1px solid var(--line)", fontSize:11, fontFamily:"var(--sans)", background:"var(--cream)", color:"var(--fg)" }}
                />
              )}
              {MODELS[provider].length > 0 ? (
                <select value={model} onChange={e=>setModel(e.target.value)} style={{ padding:"7px 9px", borderRadius:7, border:"1px solid var(--line)", fontSize:11, fontFamily:"var(--sans)", background:"var(--cream)", color:"var(--fg)", cursor:"pointer" }}>
                  {MODELS[provider].map(m => <option key={m} value={m}>{m}</option>)}
                </select>
              ) : (
                <input value={model} onChange={e=>setModel(e.target.value)} type="text" placeholder={MODEL_PLACEHOLDER[provider] || "model name"}
                  style={{ padding:"7px 9px", borderRadius:7, border:"1px solid var(--line)", fontSize:11, fontFamily:"var(--sans)", background:"var(--cream)", color:"var(--fg)" }}
                />
              )}
            </div>
          )}
          <button onClick={() => setShowExclude(!showExclude)} style={{ background:"none", border:"none", cursor:"pointer", fontSize:11, color:"var(--dim)", fontFamily:"var(--sans)", padding:"2px 0 8px", display:"flex", alignItems:"center", gap:3 }}>
            Exclude topics <Chev open={showExclude} s={10}/>
          </button>
          {showExclude && (
            <>
              <input value={exclude} onChange={e=>setExclude(e.target.value)} placeholder="e.g. math reasoning, scaling laws..." maxLength={EXCLUDE_MAX}
                style={{ width:"100%", padding:"7px 9px", borderRadius:7, border:"1px solid var(--line)", fontSize:11, fontFamily:"var(--sans)", background:"var(--cream)", color:"var(--fg)", marginBottom:8 }}
              />
              <LimitNote value={exclude} max={EXCLUDE_MAX} pad="0 0 8px" />
            </>
          )}
          {error && <div style={{ padding:"8px 10px", borderRadius:8, background:"var(--error-bg)", border:"1px solid var(--error-border)", color:"var(--error-fg)", fontSize:11, lineHeight:1.4, marginBottom:8 }}>{error}</div>}
          <button onClick={onSearch} disabled={!canSearch} style={{
            width:"100%", background:canSearch?"var(--teal)":"var(--line)", color:canSearch?"#fff":"var(--dim)",
            border:"none", borderRadius:8, padding:"9px 0", fontSize:12.5, fontWeight:600, cursor:canSearch?"pointer":"default",
            fontFamily:"var(--sans)", marginBottom:18,
          }}>Search again</button>

          {meta?.query_understanding && (
            <div style={{ paddingTop:14, borderTop:"1px solid var(--line)" }}>
              <div style={{ fontSize:11, fontWeight:700, color:"var(--dim)", textTransform:"uppercase", letterSpacing:"0.06em", marginBottom:10 }}>How your query was read</div>
              <div style={{ fontSize:12 }}>
                <div style={{ display:"flex", gap:8, padding:"3px 0" }}>
                  <span style={{ fontWeight:600, color:"var(--fg)", width:70, flexShrink:0 }}>Intent</span>
                  <span style={{ color:"var(--dim)" }}>{meta.query_understanding.intent}</span>
                </div>
                <div style={{ display:"flex", gap:8, padding:"3px 0" }}>
                  <span style={{ fontWeight:600, color:"var(--fg)", width:70, flexShrink:0 }}>Terms</span>
                  <span style={{ color:"var(--dim)" }}>{meta.query_understanding.search_terms.join(", ") || "—"}</span>
                </div>
                {meta.query_understanding.excluded_terms.length > 0 && (
                  <div style={{ display:"flex", gap:8, padding:"3px 0" }}>
                    <span style={{ fontWeight:600, color:"var(--fg)", width:70, flexShrink:0 }}>Excluded</span>
                    <span style={{ color:"var(--dim)" }}>{meta.query_understanding.excluded_terms.join(", ")}</span>
                  </div>
                )}
                {meta.query_understanding.quality_modifier !== "any" && (
                  <div style={{ display:"flex", gap:8, padding:"3px 0" }}>
                    <span style={{ fontWeight:600, color:"var(--fg)", width:70, flexShrink:0 }}>Quality</span>
                    <span style={{ color:"var(--dim)" }}>{meta.query_understanding.quality_modifier}</span>
                  </div>
                )}
                {meta.query_understanding.date_window && (
                  <div style={{ display:"flex", gap:8, padding:"3px 0" }}>
                    <span style={{ fontWeight:600, color:"var(--fg)", width:70, flexShrink:0 }}>Years</span>
                    <span style={{ color:"var(--dim)" }}>{meta.query_understanding.date_window}</span>
                  </div>
                )}
                {meta.query_understanding.authors?.length > 0 && (
                  <div style={{ display:"flex", gap:8, padding:"3px 0" }}>
                    <span style={{ fontWeight:600, color:"var(--fg)", width:70, flexShrink:0 }}>Authors</span>
                    <span style={{ color:"var(--dim)" }}>{meta.query_understanding.authors.join(", ")}</span>
                  </div>
                )}
                {meta.query_understanding.venues?.length > 0 && (
                  <div style={{ display:"flex", gap:8, padding:"3px 0" }}>
                    <span style={{ fontWeight:600, color:"var(--fg)", width:70, flexShrink:0 }}>Venues</span>
                    <span style={{ color:"var(--dim)" }}>{meta.query_understanding.venues.join(", ")}</span>
                  </div>
                )}
                {meta.query_understanding.criteria?.length > 0 && (
                  <div style={{ marginTop:8 }}>
                    <div style={{ fontWeight:600, color:"var(--fg)", padding:"3px 0" }}>Criteria</div>
                    {meta.query_understanding.criteria.map((c, i) => (
                      <div key={i} style={{ display:"flex", gap:6, padding:"3px 0", alignItems:"baseline" }}>
                        <span style={{
                          fontSize:9, fontWeight:700, textTransform:"uppercase", letterSpacing:"0.04em",
                          padding:"1px 5px", borderRadius:4, flexShrink:0,
                          color: c.strength === "must" ? "#fff" : "var(--dim)",
                          background: c.strength === "must" ? "var(--teal)" : "transparent",
                          border: c.strength === "must" ? "none" : "1px solid var(--line)",
                        }}>{c.strength}</span>
                        <span style={{ color:"var(--dim)" }}>
                          <strong style={{ color:"var(--fg)", fontWeight:600 }}>{c.name}:</strong> {c.definition}
                        </span>
                      </div>
                    ))}
                  </div>
                )}
                <div style={{ marginTop:8, fontSize:10, color:"var(--dim)" }}>
                  Parsed via {QIL_SOURCE_LABELS[meta.query_understanding.source] || meta.query_understanding.source}
                </div>
              </div>
            </div>
          )}
        </>
      )}
    </div>
  );
}

// Runtime settings of this server, fetched once and before any other call.
const settings = fetchConfig();
settings.then((cfg) => setSummaryBase(cfg?.summary_url));

export default function App() {
  const [view, setView] = useState("home");
  const [q, setQ] = useState("");
  const [menu, setMenu] = useState(false);
  const [about, setAbout] = useState(false);
  const [showExclude, setShowExclude] = useState(false);
  const [step, setStep] = useState(0);
  const [stageDetails, setStageDetails] = useState({}); // stage index -> latest live detail string from the backend
  const [provider, setProvider] = useState("basic");
  const [apiKey, setApiKey] = useState("");
  const [model, setModel] = useState("");
  const [range, setRange] = useState("Last Month");
  const [exclude, setExclude] = useState("");
  const [maxResults, setMaxResults] = useState(20);
  const [papers, setPapers] = useState([]);
  const [meta, setMeta] = useState(null);
  const [error, setError] = useState(null);
  const [page, setPage] = useState(0);
  const [railOpen, setRailOpen] = useState(true);
  const [theme, setTheme] = useState(() =>
    localStorage.getItem("theme") ||
    (window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light")
  );
  const [health, setHealth] = useState(null);
  const [waking, setWaking] = useState(false);
  const [offerAnyway, setOfferAnyway] = useState(false);
  const [queued, setQueued] = useState(false);
  const corpusSize = health?.corpus_size ? health.corpus_size.toLocaleString("en-US") : "Hundreds of thousands of";
  const ref = useRef(null);

  useEffect(() => { localStorage.setItem("theme", theme); }, [theme]);
  // The human check covers the page until it passes (HumanGate.jsx).
  const [gateUp, setGateUp] = useState(true);
  const [turnstile, setTurnstile] = useState(false);
  useEffect(() => { settings.then((cfg) => setTurnstile(!!cfg?.turnstile_site_key)); }, []);
  const warmed = useRef(false);
  useEffect(() => {
    // After the check, not before: a server answers one call at a time, and a warm-up
    // would hold the check back for up to a minute.
    if (gateUp || warmed.current) return;
    warmed.current = true;
    // After a quiet period the server still has to load its models. The open
    // /api/warm request keeps its CPU running, and the note shows only if it takes a while.
    const slow = setTimeout(() => setWaking(true), 2000);
    fetch("/api/health").then(r => r.json()).then(setHealth).catch(() => {})
      .then(() => fetch("/api/warm")).catch(() => {})
      .finally(() => { clearTimeout(slow); setWaking(false); });
  }, [gateUp]);
  const wakingNote = waking && (
    <p role="status" style={{ textAlign:"center", margin:"12px 0 0", fontSize:12, color:"var(--dim)" }}>
      Starting the search engine. Your first search may take up to a minute longer.
    </p>
  );

  const needsKey = provider !== "basic" && provider !== "ollama_local";
  const canSearch = q.trim() && !gateUp && (!needsKey || apiKey.trim());
  // BYOK fields for on-demand summaries; empty for the free path.
  const byok = provider === "basic" ? {} : {
    provider, api_key: needsKey ? apiKey : null, model: model || MODELS[provider][0] || "",
  };
  const addSummary = (id, summary, summaryModel) =>
    setPapers(ps => ps.map(x => x.arxiv_id === id ? { ...x, summary, summary_model: summaryModel } : x));

  const changeProvider = (next) => {
    setProvider(next);
    setApiKey(""); // or the old provider's key would go to the new one
    setModel(next === "basic" ? "" : (MODELS[next][0] || ""));
  };

  // `anyway`: the user chose to search although the query did not look like a research topic.
  const search = (anyway = false) => {
    if (!canSearch) return;
    setError(null);
    setOfferAnyway(false);
    setView("loading");
    setStep(0);
    setStageDetails({});
    setPage(0);
    setRailOpen(true);
    // Each server runs one search at a time. A search that has a server reports its first
    // step at once, so silence means it is still waiting for one.
    const wait = setTimeout(() => setQueued(true), 5000);
    const started = () => { clearTimeout(wait); setQueued(false); };
    streamSearch(
      {
        query: q, exclude, date_range: range, provider, max_results: maxResults, search_anyway: anyway,
        api_key: needsKey ? apiKey : null,
        model: provider !== "basic" ? (model || MODELS[provider][0] || "") : null,
      },
      {
        onStage: (ev) => {
          started();
          if (ev.detail) setStageDetails(prev => ({ ...prev, [ev.index]: ev.detail }));
          if (ev.status === "done") setStep(ev.index + 1);
        },
        onDone: (res) => {
          started();
          setPapers(res.papers);
          setMeta({ ...res, asked: { q, range, provider } }); // the form can change after the search
          setTimeout(() => { setView("results"); setRailOpen(false); }, 400);
        },
        onError: (msg, canSearchAnyway) => { started(); setError(msg); setOfferAnyway(!!canSearchAnyway); setView("home"); },
      }
    );
  };
  const reset = () => { setView("home"); setQ(""); setStep(0); setStageDetails({}); setError(null); setPage(0); setRailOpen(true); };

  const primaryCount = meta ? meta.primary_count : papers.filter(p=>p.focus==="primary").length;
  const secondaryCount = meta ? meta.secondary_count : papers.filter(p=>p.focus==="secondary").length;

  // Flat rank-order pagination (docs/asta-ui-comparison-design.md §10/§11 #1) —
  // page boundaries ignore primary/secondary grouping, matching the list's
  // existing sort (rank, not group).
  const totalPages = Math.max(1, Math.ceil(papers.length / PAGE_SIZE));
  const pagedPapers = papers.slice(page * PAGE_SIZE, page * PAGE_SIZE + PAGE_SIZE);

  const asked = meta?.asked || { q, range, provider };
  const byRules = meta?.ranked_by === "rules";
  const exportResults = () => {
    let md = `# Research Agent — Results\n\n`;
    md += `**Query:** ${asked.q}\n**Date range:** ${asked.range}\n**Provider:** ${PROVIDER_LABELS[asked.provider] || asked.provider}\n\n`;
    (meta?.notices || []).forEach(n => { md += `> ${n}\n\n`; });
    md += `---\n\n`;
    papers.forEach(p => {
      md += `## #${p.rank}: ${p.title}\n\n`;
      md += `- **Authors:** ${p.authors.join(", ")}\n`;
      md += `- **Venue:** ${p.venue || "N/A"}\n`;
      if (!byRules) md += `- **Attention score:** ${p.tooNew ? "Too new to rate" : p.gated ? "Ranked by relevance (not enough citation signal yet)" : p.score}\n`;
      md += `- **Focus:** ${p.focus}\n`;
      md += `- **Relevance:** ${(p.rel*100).toFixed(0)}%\n`;
      md += `- **Link:** ${p.arxiv}\n\n`;
      if (p.summary) md += `**Summary:** ${p.summary}\n\n`;
      md += `**Abstract:** ${p.abstract}\n\n`;
      md += `**Why this ranking:**\n`;
      p.why.forEach(w => { md += `- ${w}\n`; });
      md += `\n---\n\n`;
    });
    const blob = new Blob([md], { type:"text/markdown" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `research_agent_results.md`;
    a.click();
    URL.revokeObjectURL(url);
  };

  useEffect(() => { if (view==="home" && !gateUp && ref.current) ref.current.focus(); }, [view, gateUp]);

  return (
    <>
    <div data-theme={theme}><HumanGate settings={settings} theme={theme} onChange={setGateUp}/></div>
    <div className="app-root" inert={gateUp} data-theme={theme} style={{ minHeight:"100vh", background:"var(--cream)", color:"var(--fg)", fontFamily:"var(--sans)" }}>
      <style>{`
        :root {
          --cream: #FAF7F2;
          --card: #FFFFFF;
          --fg: #1C3041;
          --dim: #7A8A95;
          --line: #E8E4DD;
          --teal: #2B6B60;
          --teal-dark: #1E4F47;
          --teal-soft: #E2EEEC;
          --teal-grad-1: #1C3041;
          --teal-grad-2: #2B6B60;
          --teal-grad-3: #4A9B8E;
          --warm: #B8860B;
          --nav-bg: rgba(250,247,242,0.92);
          --card-shadow: 0 6px 20px rgba(28,48,65,0.10);
          --error-bg: #FBEAEA;
          --error-border: #E9C4C4;
          --error-fg: #8A2B2B;
          --serif: 'Source Serif 4 Variable', Georgia, serif;
          --sans: 'DM Sans Variable', system-ui, sans-serif;
          --mono: 'JetBrains Mono Variable', monospace;
          --max: 620px;
        }
        [data-theme="dark"] {
          --cream: #12181D;
          --card: #1B232B;
          --fg: #E7ECEE;
          --dim: #8C99A3;
          --line: #2B343C;
          --teal: #4FB3A0;
          --teal-dark: #6BC7B6;
          --teal-soft: #1E3630;
          --teal-grad-1: #0B1620;
          --teal-grad-2: #1B332F;
          --teal-grad-3: #3E8B7D;
          --warm: #E0AC4B;
          --nav-bg: rgba(18,24,29,0.85);
          --card-shadow: 0 6px 20px rgba(0,0,0,0.45);
          --error-bg: #3A2020;
          --error-border: #5C3232;
          --error-fg: #E8A5A5;
        }
        @keyframes up { from{opacity:0;transform:translateY(10px)} to{opacity:1;transform:translateY(0)} }
        @keyframes fadeIn { from{opacity:0} to{opacity:1} }
        @keyframes slideIn { from{transform:translateX(100%)} to{transform:translateX(0)} }
        @keyframes pulse { 0%,100%{opacity:.3} 50%{opacity:1} }
        *{box-sizing:border-box;margin:0;padding:0}
        input:focus,textarea:focus,select:focus{outline:none}
        ::selection{background:var(--teal-soft);color:var(--teal-dark)}
        textarea{font-family:var(--sans)}
        .rel-tag{position:relative}
        .rel-score{
          position:absolute; bottom:calc(100% + 6px); left:0;
          /* --fg/--cream are always an opposite-luminance pair in both themes (dark
             navy fg / near-white cream in light mode; near-white fg / near-black cream
             in dark mode) — pairing them here keeps the chip readable in both instead
             of the old hardcoded white text, which went near-invisible against --fg's
             light dark-mode value. */
          background:var(--fg); color:var(--cream); font-family:var(--mono); font-size:10px; font-weight:600;
          padding:3px 7px; border-radius:5px; white-space:nowrap; box-shadow:0 4px 12px rgba(0,0,0,0.25);
          opacity:0; pointer-events:none; transform:translateY(3px);
          transition:opacity 0.15s ease, transform 0.15s ease;
        }
        .rel-tag:hover .rel-score, .rel-tag:focus-visible .rel-score{ opacity:1; transform:translateY(0); }
        .split-shell{ height:calc(100vh - 54px); overflow:hidden; }
        .rail{ width:360px; height:100%; overflow-y:auto; }
        .rail-collapsed{ width:44px; height:100%; }
        .rail-collapsed-label{ writing-mode:vertical-rl; text-orientation:mixed; }
        .results-scroll{ scrollbar-gutter:stable; }
        .progress-fill{ position:relative; overflow:hidden; }
        .progress-fill::after{
          content:""; position:absolute; inset:0;
          background:linear-gradient(90deg, transparent, rgba(255,255,255,0.45), transparent);
          background-size:200% 100%; animation:shimmer 1.4s linear infinite;
        }
        @keyframes shimmer{ 0%{background-position:200% 0} 100%{background-position:-200% 0} }
        .app-root{ transition:background-color 0.2s ease, color 0.2s ease; }
        .result-card{ transition:transform 0.15s ease, box-shadow 0.15s ease; }
        .result-card:hover{ transform:translateY(-2px); box-shadow:var(--card-shadow); }
        .results-slider{
          -webkit-appearance:none; appearance:none;
          width:90px; height:4px; border-radius:2px;
          background:var(--line); outline:none; cursor:pointer; vertical-align:middle;
        }
        .results-slider::-webkit-slider-thumb{
          -webkit-appearance:none; appearance:none;
          width:14px; height:14px; border-radius:50%;
          background:var(--teal); cursor:pointer;
          border:2px solid var(--card); box-shadow:0 1px 3px rgba(0,0,0,0.25);
        }
        .results-slider::-moz-range-thumb{
          width:14px; height:14px; border-radius:50%; border:2px solid var(--card);
          background:var(--teal); cursor:pointer; box-shadow:0 1px 3px rgba(0,0,0,0.25);
        }
        .results-slider::-moz-range-track{ height:4px; border-radius:2px; background:var(--line); }
        button:not(:disabled){ transition:transform 0.08s ease; }
        button:not(:disabled):active{ transform:scale(0.96); }
        @media (max-width:860px){
          .split-shell{ flex-direction:column; height:auto; overflow:visible; }
          .rail, .rail-collapsed{ width:100%; height:auto; overflow-y:visible; }
          .rail-collapsed{ padding:10px 0 !important; }
          .rail-collapsed-label{ writing-mode:horizontal-tb; text-orientation:initial; }
        }
      `}</style>

      {/* ── NAV ── */}
      <nav style={{
        position:"sticky", top:0, zIndex:50, height:54,
        display:"flex", alignItems:"center", justifyContent:"space-between",
        padding:"0 22px", background:"var(--nav-bg)", backdropFilter:"blur(10px)",
        borderBottom:"1px solid var(--line)",
      }}>
        <div onClick={reset} style={{ cursor:"pointer", display:"flex", alignItems:"center", gap:9 }}>
          <div style={{
            width:26, height:26, borderRadius:6,
            background:"var(--teal)", color:"#fff",
            display:"flex", alignItems:"center", justifyContent:"center",
            fontFamily:"var(--serif)", fontSize:12, fontWeight:700,
          }}>b²</div>
          <span style={{ fontFamily:"var(--serif)", fontSize:16, fontWeight:600, color:"var(--fg)" }}>Research Agent</span>
        </div>
        <div style={{ display:"flex", alignItems:"center", gap:6 }}>
          <button onClick={() => setTheme(t => t==="dark" ? "light" : "dark")} title="Toggle dark mode" style={{ background:"none", border:"none", cursor:"pointer", color:"var(--fg)", padding:4, display:"flex" }}>
            {theme==="dark" ? <SunIcon/> : <MoonIcon/>}
          </button>
          <button onClick={() => setMenu(true)} style={{ background:"none", border:"none", cursor:"pointer", color:"var(--fg)", padding:4 }}><MenuIcon/></button>
        </div>
      </nav>

      {/* ── STALE CORPUS BANNER (F12) ── */}
      {health && health.days_stale != null && health.days_stale >= STALE_DAYS_THRESHOLD && (
        <div style={{
          padding:"8px 22px", background:"var(--error-bg)", borderBottom:"1px solid var(--error-border)",
          fontSize:12, color:"var(--error-fg)", fontFamily:"var(--sans)", textAlign:"center",
        }}>
          Corpus data is {Math.floor(health.days_stale)} days old (last updated {health.built_at?.slice(0,10)}) — recent-date searches may return few or no results.
        </div>
      )}

      {/* ── MENU DRAWER ── */}
      <Drawer open={menu} onClose={() => setMenu(false)} title="Menu">
        <div style={{ display:"flex", flexDirection:"column", gap:0 }}>
          {[
            { label:"About this project", action:() => { setMenu(false); setAbout(true); } },
          ].map((item,i) => (
            <button key={i} onClick={item.action} style={{
              background:"none", border:"none", padding:"14px 0", fontSize:14, color:"var(--fg)",
              cursor:"pointer", textAlign:"left", fontFamily:"var(--sans)", fontWeight:500,
              borderBottom:"1px solid var(--line)",
            }}>{item.label}</button>
          ))}
          <a href="https://github.com/benevolentbandwidth" target="_blank" rel="noopener noreferrer" style={{
            padding:"14px 0", fontSize:14, color:"var(--fg)", textDecoration:"none", fontWeight:500,
            borderBottom:"1px solid var(--line)", display:"flex", alignItems:"center",
          }}>GitHub <Ext/></a>
          <a href="https://benevolentbandwidth.org" target="_blank" rel="noopener noreferrer" style={{
            padding:"14px 0", fontSize:14, color:"var(--fg)", textDecoration:"none", fontWeight:500,
            borderBottom:"1px solid var(--line)", display:"flex", alignItems:"center",
          }}>Foundation website <Ext/></a>
        </div>
        <div style={{ position:"absolute", bottom:22, left:22, right:22, fontSize:11, color:"var(--dim)", lineHeight:1.6 }}>
          The Benevolent Bandwidth Foundation<br/>AI for Humanity · Open Source · MIT License
        </div>
      </Drawer>

      {/* ── ABOUT DRAWER ── */}
      <Drawer open={about} onClose={() => setAbout(false)} title="About" width={340}>
        <p style={{ fontSize:14, lineHeight:1.7, color:"var(--fg)", marginBottom:20 }}>
          Research Agent searches a pre-built corpus (<strong>{corpusSize} papers</strong>) using a hybrid LanceDB retrieval pipeline, then ranks them by early attention and explains each one in plain English.
        </p>

        <div style={{ background:"var(--teal-soft)", borderRadius:12, padding:16, marginBottom:22 }}>
          <div style={{ fontSize:10, fontWeight:700, color:"var(--teal)", textTransform:"uppercase", letterSpacing:"0.08em", marginBottom:8 }}>How ranking works</div>
          <p style={{ fontSize:12, lineHeight:1.6, color:"var(--fg)", marginBottom:0, opacity:0.85 }}>
            The Moneyball engine blends two signals: the paper's own citations so far, measured as a percentile against similar papers so no single field is favored just for having more citations, and an LLM's read of the abstract against your brief. A 2-year window is below the literature's minimum for true citation impact, so this measures <strong>early attention</strong>, not long-run impact — and when a paper's peer group has too little signal to compare against yet, it's ranked by relevance instead of showing a misleading number.
          </p>
        </div>

        <div style={{ fontSize:10, fontWeight:700, color:"var(--dim)", textTransform:"uppercase", letterSpacing:"0.08em", marginBottom:10 }}>Search pipeline</div>
        <div style={{ marginBottom:22 }}>
          {STEPS.map((s,i) => (
            <div key={i} style={{ display:"flex", gap:8, padding:"5px 0", fontSize:11, alignItems:"baseline" }}>
              <span style={{ fontFamily:"var(--mono)", fontWeight:600, color:"var(--teal)", width:12 }}>{s.n}</span>
              <span style={{ fontWeight:600, width:88, flexShrink:0, color:"var(--fg)" }}>{s.name}</span>
              <span style={{ color:"var(--dim)" }}>{s.d}</span>
            </div>
          ))}
        </div>

        <div style={{ fontSize:10, fontWeight:700, color:"var(--dim)", textTransform:"uppercase", letterSpacing:"0.08em", marginBottom:10 }}>Where your search goes</div>
        <p style={{ fontSize:12, color:"var(--fg)", lineHeight:1.7, marginBottom:20, opacity:0.85 }}>
          We have no accounts, no ads and no visitor profiles. To read and rank a search, we send your text to an AI service: Groq, or OpenRouter when Groq is busy. If you use your own API key, your text and key also go to the provider you pick. We do not store your key. A search without a key stays on our server for up to 24 hours, with its text and results, so the same search loads fast. A search with your own key is not kept.{turnstile && " Cloudflare checks that you are a person."} The app runs on Google Cloud, which logs each request with its IP address for 30 days. Please do not type personal or secret information.
        </p>

        <div style={{ fontSize:10, fontWeight:700, color:"var(--dim)", textTransform:"uppercase", letterSpacing:"0.08em", marginBottom:10 }}>Team</div>
        <p style={{ fontSize:12, color:"var(--fg)", lineHeight:1.7, marginBottom:20, opacity:0.85 }}>
          Aaron Eldring · Ankit Gole · Elena (Wenya Wei) · Ismail Ozberk · Janet Wang · Menelaos · Pavithra Kumar · Shagun Saboo · Shan Ali Shah Sayed · Zulfa Mohamed
        </p>

        <div style={{ fontSize:10, fontWeight:700, color:"var(--dim)", textTransform:"uppercase", letterSpacing:"0.08em", marginBottom:10 }}>Our principles</div>
        <p style={{ fontSize:12, color:"var(--fg)", lineHeight:1.7, opacity:0.85 }}>
          Useful tools · Public benefit · Open by default · Privacy first · Humility
        </p>
      </Drawer>

      {/* ═══════ HOME ═══════ */}
      {view === "home" && (
        <div style={{ animation:"fadeIn 0.5s ease" }}>
          {/* Hero gradient banner */}
          <div style={{
            background:`linear-gradient(135deg, var(--teal-grad-1) 0%, var(--teal-grad-2) 55%, var(--teal-grad-3) 100%)`,
            padding:"64px 24px 56px", textAlign:"center",
          }}>
            <h1 style={{
              fontFamily:"var(--serif)", fontSize:"clamp(28px, 5vw, 42px)",
              fontWeight:700, lineHeight:1.2, color:"#FFFFFF", marginBottom:10,
            }}>
              Find the research that matters
            </h1>
            <p style={{ fontSize:15, color:"rgba(255,255,255,0.75)", maxWidth:480, margin:"0 auto", lineHeight:1.5 }}>
              {corpusSize} AI papers, ranked by early attention.
            </p>
          </div>

          {/* Search area */}
          <div style={{ maxWidth:"var(--max)", margin:"-28px auto 0", padding:"0 20px", position:"relative", zIndex:2 }}>
            <div style={{
              background:"var(--card)", borderRadius:16, border:"1px solid var(--line)",
              overflow:"hidden", boxShadow:"0 4px 24px rgba(28,48,65,0.06)",
            }}>
              <textarea
                ref={ref} value={q} onChange={e => setQ(e.target.value)}
                placeholder="Describe what you're looking for..."
                rows={3} maxLength={QUERY_MAX}
                onKeyDown={e => { if(e.key==="Enter" && !e.shiftKey){e.preventDefault();search();} }}
                style={{
                  width:"100%", border:"none", background:"transparent",
                  padding:"18px 18px 6px", fontSize:15, color:"var(--fg)",
                  fontFamily:"var(--sans)", resize:"none", lineHeight:1.5,
                }}
              />
              <LimitNote value={q} max={QUERY_MAX} pad="0 18px 8px" />
              {/* Inline settings row */}
              <div style={{ padding:"8px 14px", display:"flex", gap:8, flexWrap:"wrap", alignItems:"center", borderTop:"1px solid var(--line)" }}>
                <select value={range} onChange={e=>setRange(e.target.value)} style={{
                  padding:"6px 10px", borderRadius:8, border:"1px solid var(--line)",
                  fontSize:12, fontFamily:"var(--sans)", background:"var(--cream)", color:"var(--fg)", cursor:"pointer",
                }}><option>Last 3 Days</option><option>Last Week</option><option>Last Month</option><option>Last 3 Months</option><option>Last 2 Years</option></select>
                <select value={provider} onChange={e=>changeProvider(e.target.value)} style={{
                  padding:"6px 10px", borderRadius:8, border:"1px solid var(--line)",
                  fontSize:12, fontFamily:"var(--sans)", background:"var(--cream)", color:"var(--fg)", cursor:"pointer",
                }}><option value="basic">Free (no key)</option><option value="openai">OpenAI</option><option value="gemini">Gemini 3</option><option value="groq">Groq</option><option value="anthropic">Anthropic</option><option value="openrouter">OpenRouter</option><option value="ollama_local">Ollama (Local)</option><option value="ollama_cloud">Ollama (Cloud)</option></select>
                <label style={{
                  display:"flex", alignItems:"center", gap:7, padding:"6px 10px", borderRadius:8,
                  border:"1px solid var(--line)", fontSize:12, fontFamily:"var(--sans)", color:"var(--dim)",
                }}>
                  Results
                  <input type="range" className="results-slider" min={1} max={20} step={1}
                    value={maxResults} onChange={e=>setMaxResults(Number(e.target.value))} />
                  <span style={{ color:"var(--fg)", fontFamily:"var(--mono)", fontWeight:600, minWidth:16, textAlign:"right" }}>{maxResults}</span>
                </label>
                <button onClick={() => setShowExclude(!showExclude)} style={{
                  background:"none", border:"none", cursor:"pointer",
                  fontSize:11, color:"var(--dim)", fontFamily:"var(--sans)", padding:"6px 2px",
                  display:"flex", alignItems:"center", gap:3,
                }}>Exclude topics <Chev open={showExclude} s={10}/></button>
                <button onClick={() => search()} disabled={!canSearch} style={{
                  marginLeft:"auto",
                  background:canSearch?"var(--teal)":"var(--line)",
                  color:canSearch?"#fff":"var(--dim)",
                  border:"none", borderRadius:8, padding:"8px 20px",
                  fontSize:13, fontWeight:600, cursor:canSearch?"pointer":"default",
                  fontFamily:"var(--sans)", transition:"all 0.2s",
                }}
                onMouseEnter={e => { if(canSearch) e.currentTarget.style.background="var(--teal-dark)"; }}
                onMouseLeave={e => { if(canSearch) e.currentTarget.style.background="var(--teal)"; }}>
                  Search
                </button>
              </div>
              {provider !== "basic" && (
                <div style={{ padding:"0 14px 12px", display:"flex", flexDirection:"column", gap:7, animation:"up 0.2s ease" }}>
                  <div style={{ display:"flex", gap:8 }}>
                    {needsKey && (
                      <input value={apiKey} onChange={e=>setApiKey(e.target.value)} type="password"
                        placeholder={`${PROVIDER_LABELS[provider]} API key`}
                        style={{ flex:1, padding:"8px 10px", borderRadius:8, border:"1px solid var(--line)", fontSize:12, fontFamily:"var(--sans)", background:"var(--cream)", color:"var(--fg)" }}
                      />
                    )}
                    {MODELS[provider].length > 0 ? (
                      <select value={model} onChange={e=>setModel(e.target.value)} style={{
                        padding:"8px 10px", borderRadius:8, border:"1px solid var(--line)",
                        fontSize:12, fontFamily:"var(--sans)", background:"var(--cream)", color:"var(--fg)", cursor:"pointer",
                      }}>
                        {MODELS[provider].map(m => <option key={m} value={m}>{m}</option>)}
                      </select>
                    ) : (
                      <input value={model} onChange={e=>setModel(e.target.value)} type="text"
                        placeholder={MODEL_PLACEHOLDER[provider] || "model name"}
                        style={{ flex: needsKey ? "0 0 220px" : 1, padding:"8px 10px", borderRadius:8, border:"1px solid var(--line)", fontSize:12, fontFamily:"var(--sans)", background:"var(--cream)", color:"var(--fg)" }}
                      />
                    )}
                  </div>
                  {needsKey && <div style={{ fontSize:10.5, color:"var(--dim)", lineHeight:1.45 }}>🔒 {KEY_HELP[provider]}</div>}
                </div>
              )}
              {showExclude && (
                <div style={{ padding:"0 14px 12px", animation:"up 0.2s ease" }}>
                  <input value={exclude} onChange={e=>setExclude(e.target.value)} maxLength={EXCLUDE_MAX}
                    placeholder="e.g. math reasoning, scaling laws, generic LLM papers..."
                    style={{ width:"100%", padding:"8px 10px", borderRadius:8, border:"1px solid var(--line)", fontSize:12, fontFamily:"var(--sans)", background:"var(--cream)", color:"var(--fg)" }}
                  />
                  <LimitNote value={exclude} max={EXCLUDE_MAX} pad="6px 0 0" />
                </div>
              )}
            </div>

            {wakingNote}
            {error && (
              <div style={{ marginTop:16, padding:"10px 14px", borderRadius:10, background:"var(--error-bg)", border:"1px solid var(--error-border)", color:"var(--error-fg)", fontSize:12.5, lineHeight:1.5 }}>
                {error}
                {offerAnyway && (
                  <button onClick={() => search(true)} style={{ display:"block", margin:"8px 0 0", padding:"6px 14px", borderRadius:8, border:"1px solid var(--error-border)", background:"none", color:"var(--error-fg)", fontSize:12, fontWeight:600, fontFamily:"var(--sans)", cursor:"pointer" }}>Search anyway</button>
                )}
              </div>
            )}

            <div style={{ textAlign:"center", marginTop:36, paddingBottom:48 }}>
              <p style={{ fontSize:12, color:"var(--dim)", marginBottom:10 }}>
                Free · Open source · No sign-up · <button onClick={() => setAbout(true)} style={{ background:"none", border:"none", padding:0, font:"inherit", color:"var(--teal)", textDecoration:"underline", cursor:"pointer" }}>Where your search goes</button>
              </p>
              <div style={{ display:"inline-flex", gap:6, flexWrap:"wrap", justifyContent:"center" }}>
                {["arXiv","OpenAlex","Semantic Scholar","Moneyball Engine"].map((t,i) => (
                  <span key={i} style={{ fontSize:10, color:"var(--teal)", background:"var(--teal-soft)", padding:"3px 10px", borderRadius:20, fontWeight:500 }}>{t}</span>
                ))}
              </div>
            </div>
          </div>
        </div>
      )}

      {/* ═══════ LOADING + RESULTS (split-pane, docs/asta-ui-comparison-design.md §10) ═══════ */}
      {(view === "loading" || view === "results") && (
        <div className="split-shell" style={{ display:"flex", alignItems:"stretch", animation:"fadeIn 0.3s ease" }}>
          <div style={{ flex:1, minWidth:0, display:"flex", flexDirection:"column", height:"100%", minHeight:0 }}>
            {view === "loading" && (
              <div style={{ textAlign:"center", padding:"96px 20px", color:"var(--dim)", fontSize:13 }}>
                Results will appear on the left once the search finishes — track progress in the rail.
                {wakingNote || (queued && (
                  <p role="status" style={{ margin:"12px 0 0", fontSize:12 }}>
                    All servers are busy. Your search starts as soon as one is free, usually within a minute or two.
                  </p>
                ))}
              </div>
            )}

            {view === "results" && (
              <>
                {/* Fixed header — stays in place while the list below scrolls. */}
                <div style={{ padding:"20px 20px 14px", borderBottom:"1px solid var(--line)", flexShrink:0 }}>
                  <div style={{ fontSize:12, color:"var(--dim)", marginBottom:4, textTransform:"uppercase", letterSpacing:"0.06em", fontWeight:600 }}>Results for</div>
                  <div style={{ fontSize:17, fontFamily:"var(--serif)", fontWeight:600, lineHeight:1.3, marginBottom:8 }}>{asked.q}</div>
                  <div style={{ fontSize:11, color:"var(--dim)", display:"flex", gap:8, flexWrap:"wrap", alignItems:"center" }}>
                    <span>{asked.range}</span>
                    <span style={{opacity:0.3}}>·</span>
                    <span>{primaryCount} primary, {secondaryCount} secondary</span>
                    <span style={{opacity:0.3}}>·</span>
                    <span>ranked by {byRules ? "relevance" : "early attention"}</span>
                    {meta?.from_cache && (<><span style={{opacity:0.3}}>·</span><span>saved result from the last 24 hours</span></>)}
                    {meta?.ranked_by && (
                      <>
                        <span style={{opacity:0.3}}>·</span>
                        <span title="Which model scored how well each paper fits your brief">
                          {meta.ranked_by === "rules" ? "fit scored by rules (no LLM)" : `fit scored by ${meta.ranked_by}`}
                        </span>
                      </>
                    )}
                    <span style={{ marginLeft:"auto" }}>
                      <button onClick={exportResults} style={{
                        background:"none", border:"1px solid var(--line)", borderRadius:8,
                        padding:"5px 12px", fontSize:10, color:"var(--dim)", cursor:"pointer",
                        fontFamily:"var(--sans)", fontWeight:600,
                      }}>↓ Export</button>
                    </span>
                  </div>
                </div>

                {/* Scrollable list — the only part of the shell that scrolls; rail and header/footer stay put. */}
                <div className="results-scroll" style={{ flex:1, minHeight:0, overflowY:"auto", padding:"16px 20px" }}>
                  {(meta?.notices || []).map((n) => (
                    <div key={n} role="status" style={{ padding:"10px 14px", marginBottom:14, borderRadius:10, border:"1px solid var(--line)", fontSize:12.5, lineHeight:1.5, color:"var(--dim)" }}>{n}</div>
                  ))}
                  {meta?.weak_match && (
                    <div role="status" style={{ padding:"10px 14px", marginBottom:14, borderRadius:10, border:"1px solid var(--line)", fontSize:12.5, lineHeight:1.5, color:"var(--dim)" }}>
                      No strong matches in our database for this query and time range. These are the closest papers we found.
                    </div>
                  )}
                  {pagedPapers.map((p,i) => <Card key={p.arxiv_id} p={p} i={i} byok={byok} onSummary={addSummary} byRules={byRules}/>)}

                  {/*
                  T-65: "How these results were found" panel removed 2026-07-25
                  (docs/asta-ui-comparison-design.md §6) — its per-stage timings (STEPS[].t)
                  were hardcoded fiction, not measured. Real per-stage instrumentation for
                  stages 1-3 was judged not worth building (they're inferred by
                  substring-matching internal log messages in runner.py, not real
                  boundaries — see the design doc). Left commented, not deleted, in case
                  real timing instrumentation is added later (it needs a `pipeline` open/closed state).

                  <div style={{ marginTop:16 }}>
                    <button onClick={() => setPipeline(!pipeline)} style={{
                      background:"none", border:"none", cursor:"pointer", fontFamily:"var(--sans)",
                      fontSize:12, color:"var(--dim)", display:"flex", alignItems:"center", gap:5, padding:"8px 0", fontWeight:500,
                    }}>
                      How these results were found <Chev open={pipeline} s={12}/>
                    </button>
                    {pipeline && (
                      <div style={{ padding:"12px 0", animation:"up 0.2s ease" }}>
                        {STEPS.map((s,i) => (
                          <div key={i} style={{ display:"flex", gap:8, padding:"4px 0", fontSize:11, color:"var(--dim)" }}>
                            <span style={{ fontFamily:"var(--mono)", fontWeight:600, color:"var(--teal)", width:12 }}>{s.n}</span>
                            <span style={{ fontWeight:600, color:"var(--fg)", width:88 }}>{s.name}</span>
                            <span>{s.d}</span>
                            <span style={{ marginLeft:"auto", fontFamily:"var(--mono)" }}>{s.t}</span>
                          </div>
                        ))}
                        <div style={{ marginTop:8, fontSize:11, color:"var(--teal)", background:"var(--teal-soft)", padding:"8px 12px", borderRadius:8, fontWeight:500 }}>
                          Total: {meta ? meta.total_seconds : "—"}s · {PROVIDER_LABELS[provider] || "Local"}
                        </div>
                      </div>
                    )}
                  </div>
                  */}
                </div>

                {/* Fixed footer — Prev/Next arrows + numbered pages, doesn't scroll with the list. */}
                {totalPages > 1 && (
                  <div style={{ flexShrink:0, borderTop:"1px solid var(--line)", padding:"10px 20px", display:"flex", justifyContent:"center", alignItems:"center", gap:5 }}>
                    <button onClick={() => setPage(p => p-1)} disabled={page===0} style={{
                      background:"none", border:"none", borderRadius:7, width:28, height:28,
                      fontSize:13, fontWeight:600, fontFamily:"var(--sans)", cursor: page===0 ? "default" : "pointer",
                      color: page===0 ? "var(--dim)" : "var(--fg)", opacity: page===0?0.4:1,
                    }}>←</button>
                    {pageNumbers(totalPages, page+1).map((n, i) => n === "…" ? (
                      <span key={`e${i}`} style={{ fontSize:12, color:"var(--dim)", padding:"0 2px" }}>…</span>
                    ) : (
                      <button key={n} onClick={() => setPage(n-1)} style={{
                        background: n===page+1 ? "var(--teal)" : "none",
                        color: n===page+1 ? "#fff" : "var(--fg)",
                        border: n===page+1 ? "none" : "1px solid var(--line)",
                        borderRadius:7, width:28, height:28, fontSize:12, fontWeight:600,
                        fontFamily:"var(--sans)", cursor:"pointer",
                      }}>{n}</button>
                    ))}
                    <button onClick={() => setPage(p => p+1)} disabled={page>=totalPages-1} style={{
                      background:"none", border:"none", borderRadius:7, width:28, height:28,
                      fontSize:13, fontWeight:600, fontFamily:"var(--sans)", cursor: page>=totalPages-1 ? "default" : "pointer",
                      color: page>=totalPages-1 ? "var(--dim)" : "var(--fg)", opacity: page>=totalPages-1?0.4:1,
                    }}>→</button>
                  </div>
                )}
              </>
            )}
          </div>

          <Rail
            mode={view} open={railOpen} onToggle={() => setRailOpen(o => !o)}
            q={q} setQ={setQ} range={range} setRange={setRange}
            provider={provider} changeProvider={changeProvider}
            apiKey={apiKey} setApiKey={setApiKey} model={model} setModel={setModel}
            needsKey={needsKey} exclude={exclude} setExclude={setExclude}
            showExclude={showExclude} setShowExclude={setShowExclude}
            canSearch={canSearch} onSearch={() => search()} error={error}
            step={step} stageDetails={stageDetails} meta={meta}
            maxResults={maxResults} setMaxResults={setMaxResults}
          />
        </div>
      )}
    </div>
    </>
  );
}
