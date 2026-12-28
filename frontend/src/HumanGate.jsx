import { useEffect, useRef, useState } from "react";
import { onPassRefused, requestPass } from "./api.js";

// Full-screen human check (Cloudflare Turnstile). Nothing behind it can be used until the
// server has accepted the check. The screen only guides honest visitors: the server itself
// refuses every search and summary without a pass (backend/limits.py).
// A server that says it has no site key has no check, and the screen goes away at once.
// No answer from the server is a failed check, not an open door.
const RENEW_MS = 50 * 60 * 1000; // the server's pass lasts an hour
const GIVE_UP_MS = 60 * 1000; // no box and no answer from Cloudflare for this long

export default function HumanGate({ settings, theme, onChange }) {
  const [state, setState] = useState("loading"); // loading | checking | asking | failed | open
  const widget = useRef(null);
  const renewal = useRef(null);

  const restart = () => {
    if (widget.current === null) { window.location.reload(); return; } // no settings or no script yet
    setState("checking");
    window.turnstile.reset(widget.current);
  };

  useEffect(() => {
    onPassRefused(() => { widget.current !== null ? restart() : setState("failed"); });
    settings.then((cfg) => {
      if (!cfg) { setState("failed"); return; }
      if (!cfg.turnstile_site_key) { setState("open"); return; }
      setState("checking");
      const s = document.createElement("script");
      s.src = "https://challenges.cloudflare.com/turnstile/v0/api.js?render=explicit";
      s.onerror = () => setState("failed");
      s.onload = () => { try {
        widget.current = window.turnstile.render("#turnstile-box", {
          sitekey: cfg.turnstile_site_key,
          theme,
          retry: "never", // the visitor gets a message and a button instead of an endless loop
          "refresh-expired": "never", // the token is traded for a pass at once
          callback: async (token) => {
            const ok = await requestPass(token);
            setState(ok ? "open" : "failed");
            clearTimeout(renewal.current);
            // Renewed out of sight. The screen comes back only if Cloudflare wants a click or refuses.
            if (ok) renewal.current = setTimeout(() => window.turnstile.reset(widget.current), RENEW_MS);
          },
          "before-interactive-callback": () => setState("asking"),
          "after-interactive-callback": () => setState("checking"),
          "error-callback": () => { setState("failed"); return true; },
          "unsupported-callback": () => setState("failed"),
        });
      } catch { setState("failed"); } }; // something other than Cloudflare's script answered
      document.head.appendChild(s);
    });
  }, []);
  useEffect(() => onChange(state !== "open"), [state]);
  useEffect(() => {
    if (state !== "checking") return;
    const t = setTimeout(() => setState("failed"), GIVE_UP_MS);
    return () => clearTimeout(t);
  }, [state]);

  const open = state === "open";
  const failed = state === "failed";
  return (
    <div role="dialog" aria-modal="true" aria-labelledby="gate-title" style={{
      position:"fixed", inset:0, zIndex:200, padding:20, background:"var(--cream)", color:"var(--fg)", fontFamily:"var(--sans)",
      display:"flex", alignItems:"center", justifyContent:"center", textAlign:"center",
      opacity: open ? 0 : 1, visibility: open ? "hidden" : "visible",
      transition: open ? "opacity .25s, visibility 0s .25s" : "none",
    }}>
      {/* The text waits 1.5 s while the settings load, so a server without the check does not flash it. */}
      <div style={{ maxWidth:380, visibility: open ? "hidden" : "inherit", animation: state === "loading" ? "fadeIn .3s 1.5s both" : "none" }}>
        <div style={{ fontFamily:"var(--serif)", fontSize:16, fontWeight:600, color:"var(--teal)", marginBottom:18 }}>Research Agent</div>
        <h2 id="gate-title" style={{ fontFamily:"var(--serif)", fontSize:22, fontWeight:600, marginBottom:8 }}>
          {failed ? "We could not verify you" : "Checking that you are a person"}
        </h2>
        <div role={failed ? "alert" : "status"} style={{ fontSize:13, lineHeight:1.6, marginBottom:18, ...(failed
          ? { padding:"10px 14px", borderRadius:10, background:"var(--error-bg)", border:"1px solid var(--error-border)", color:"var(--error-fg)" }
          : { color:"var(--dim)" }) }}>
          {failed
            ? "The human check did not pass, so the app stays locked. Try again. If it fails again, turn off your ad blocker or VPN for this page, or use another browser."
            : state === "asking" ? "Please tick the box below." : "This takes a moment."}
        </div>
        <div id="turnstile-box" style={{ minHeight:65, display: failed ? "none" : "flex", justifyContent:"center" }}/>
        {failed && (
          <button onClick={restart} style={{ padding:"10px 22px", borderRadius:10, border:"none", background:"var(--teal)", color:"#fff", fontSize:14, fontWeight:600, fontFamily:"var(--sans)", cursor:"pointer" }}>Try again</button>
        )}
      </div>
    </div>
  );
}
