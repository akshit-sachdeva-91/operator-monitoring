import { useEffect, useState } from "react";
import { Modal } from "./Modal";
import { checkText, clock, errorText, levelText, post, type AlertEvent } from "@/lib/api";

export function EventDetail({ event: e, onClose }: { event: AlertEvent; onClose: () => void }) {
  const [attempt, setAttempt] = useState(0);
  const [clip, setClip] = useState<"loading" | "ready" | "missing">("loading");
  const [error, setError] = useState("");

  // The clip ends 5 s after the alert, so right after an alert it does not exist yet.
  const recent = Date.now() / 1000 - e.created_at < 30;
  useEffect(() => {
    if (clip !== "missing" || !recent) return;
    const timer = setTimeout(() => { setClip("loading"); setAttempt((n) => n + 1); }, 2000);
    return () => clearTimeout(timer);
  }, [clip, recent]);

  async function setStatus(action: "acknowledge" | "resolve") {
    try {
      await post(`/events/${e.id}/${action}`);
      setError("");
    } catch (err) {
      setError(errorText(err));
    }
  }

  const rows: [string, string][] = [
    ["Type", checkText(e.type).name],
    ["Level", levelText(e.level)],
    ["Status", e.status + (e.acknowledged_at ? ` at ${clock(e.acknowledged_at)}` : "")],
    ["Camera", e.camera],
    ["Track ID", e.track_id === null ? "None (nobody at the seat)" : `#${e.track_id}`],
    ["Confidence", e.confidence.toFixed(2)],
    ["Started", clock(e.start_time)],
    ["Alert raised", clock(e.created_at)],
    ["Ended", e.end_time === null ? "Ongoing" : clock(e.end_time)],
    ["Event ID", e.id],
  ];

  return (
    <Modal title={checkText(e.type).title} onClose={onClose}>
      <video
        key={attempt}
        src={`/api/events/${e.id}/clip${attempt ? `?try=${attempt}` : ""}`}
        poster={`/api/events/${e.id}/snapshot`}
        controls
        autoPlay
        muted
        onLoadedData={() => setClip("ready")}
        onError={() => setClip("missing")}
      />
      {clip !== "ready" && (
        <p className="muted">{recent ? "Saving the clip… it finishes 5 s after the alert." : clip === "missing" && "No clip was saved for this event."}</p>
      )}
      {e.snapshot && (
        <p className="muted">
          10-second clip, 5 s before and after the alert. <a href={`/api/events/${e.id}/snapshot`} target="_blank" rel="noreferrer">Open the snapshot</a>
        </p>
      )}
      <p className="advice"><strong>What to do:</strong> {checkText(e.type).advice}</p>
      <dl>{rows.map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}</dl>
      <div className="actions">
        <button className="primary" disabled={e.status !== "open"} onClick={() => setStatus("acknowledge")}>Acknowledge (I have seen it)</button>
        <button disabled={e.status === "resolved"} onClick={() => setStatus("resolve")}>Resolve (it is solved)</button>
      </div>
      {error && <p className="error" role="alert">{error}</p>}
    </Modal>
  );
}
