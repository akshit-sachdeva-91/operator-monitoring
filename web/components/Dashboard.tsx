import { useCallback, useEffect, useRef, useState, type DragEvent } from "react";
import { AddSource, SOURCES, type Kind } from "./AddSource";
import { Checks } from "./Checks";
import { EventDetail } from "./EventDetail";
import { EventList } from "./EventList";
import { Icon } from "./Icon";
import { LiveView } from "./LiveView";
import { Toasts } from "./Toasts";
import { api, checkText, errorText, isLive, levelText, post, SignedOutError, uploadFile, type AlertEvent, type LiveState, type Rules, type Source } from "@/lib/api";
import { useAlerts } from "@/lib/useAlerts";
import { useWebcam } from "@/lib/useWebcam";

export function Dashboard({ onSignedOut }: { onSignedOut: () => void }) {
  const [sources, setSources] = useState<Source[]>([]);
  const [sourceId, setSourceId] = useState<number | null>(null);
  const [selected, setSelected] = useState<string | null>(null);
  const [adding, setAdding] = useState<Kind | null>(null);
  const [error, setError] = useState(""); // stays until closed
  const [offline, setOffline] = useState(false);
  const [dropping, setDropping] = useState(false);
  const [desktop, setDesktop] = useState("default");
  const [type, setType] = useState("");
  const [state, setState] = useState<LiveState | null>(null);
  const [rules, setRules] = useState<Record<string, Rules>>({});
  const chosen = useRef(false);
  const alerts = useAlerts();
  const webcam = useWebcam(setError);
  const { events } = alerts;

  const refresh = useCallback(async () => {
    try {
      const list = await api<Source[]>("/sources");
      setSources(list);
      setOffline(false);
      if (!chosen.current && list.length) {
        chosen.current = true;
        setSourceId((list.find((s) => s.status === "running") ?? list[0]).id);
      }
    } catch (e) {
      if (e instanceof SignedOutError) onSignedOut();
      else setOffline(true);
    }
  }, [onSignedOut]);

  useEffect(() => {
    refresh();
    const timer = setInterval(refresh, 2000);
    return () => clearInterval(timer);
  }, [refresh]);

  useEffect(() => setDesktop("Notification" in window ? Notification.permission : "denied"), []);

  const open = events.filter((e) => e.status === "open").sort((a, b) => b.level.localeCompare(a.level) || b.created_at - a.created_at);
  const ongoing = open.filter((e) => e.end_time === null); // the page turns green again when these are over
  const worst = ongoing[0];
  useEffect(() => {
    document.title = ongoing.length ? `(${ongoing.length}) Operator Monitoring` : "Operator Monitoring";
  }, [ongoing.length]);

  function added(s: Source) {
    chosen.current = true;
    setAdding(null);
    setSources((list) => [s, ...list.filter((x) => x.id !== s.id)]);
    setSourceId(s.id);
    refresh();
  }

  async function run(action: Promise<unknown>) {
    try {
      await action;
      await refresh();
    } catch (e) {
      setError(errorText(e));
    }
  }

  const acknowledge = (...ids: string[]) => run(Promise.all(ids.map((id) => post(`/events/${id}/acknowledge`))));

  function stopSource(s: Source) {
    if (s.id === webcam.sourceId) webcam.stop();
    run(post(`/sources/${s.id}/stop`));
  }

  function drop(e: DragEvent) {
    e.preventDefault();
    setDropping(false);
    const file = e.dataTransfer.files[0];
    if (file && !adding) run(uploadFile(file, "default").then(added));
  }

  const source = sources.find((s) => s.id === sourceId) ?? null;
  const liveId = source && isLive(source) ? source.id : null;
  const ruleOf = (e: AlertEvent) => rules[sources.find((s) => s.id === e.source_id)?.config ?? "default"]?.[e.type];

  useEffect(() => { api<Record<string, Rules>>("/rules").then(setRules, () => {}); }, []);

  useEffect(() => {
    setState(null);
    if (liveId === null) return;
    const load = () => api<LiveState>(`/sources/${liveId}/state`).then(setState, () => {});
    load();
    const timer = setInterval(load, 500);
    return () => clearInterval(timer);
  }, [liveId]);

  const event = events.find((e) => e.id === selected) ?? null;

  return (
    <div
      className={dropping ? "page dropping" : "page"}
      onDragOver={(e) => { if (e.dataTransfer.types.includes("Files")) { e.preventDefault(); setDropping(true); } }}
      onDragLeave={(e) => { if (!e.currentTarget.contains(e.relatedTarget as Node | null)) setDropping(false); }}
      onDrop={drop}
    >
      <header>
        <h1>Operator Monitoring</h1>
        <span className="spacer" />
        <button aria-pressed={alerts.sound} onClick={alerts.toggleSound}>
          <Icon name={alerts.sound ? "bell" : "mute"} size={18} /> Sound {alerts.sound ? "on" : "off"}
        </button>
        {desktop === "default" && (
          <button onClick={() => Notification.requestPermission().then(setDesktop)}>Also notify me outside this page</button>
        )}
        <button onClick={() => { webcam.stop(); run(post("/auth/logout").then(onSignedOut)); }}>Sign out</button>
      </header>

      {(offline || !alerts.connected) && <p className="banner" role="alert">Connection to the server lost. Reconnecting…</p>}
      {error && <p className="banner" role="alert">{error} <button onClick={() => setError("")}>Close</button></p>}
      {alerts.blocked && <p className="banner note">The browser is keeping this page silent. Click anywhere to allow alert sounds.</p>}

      <section className={`status ${worst ? `edge-${worst.level}` : "clear"}`} aria-live="polite">
        <Icon name={worst ? worst.type : "ok"} size={30} />
        <div>
          <strong>{worst ? checkText(worst.type).title : "Everything is fine now"}</strong>
          <span>
            {worst
              ? `${levelText(worst.level)} · ${worst.camera}${ongoing.length > 1 ? ` · and ${ongoing.length - 1} more` : ""}`
              : (sources.some(isLive) ? "Watching now." : "Nothing is being watched. Choose a source below.")
                + (open.length ? ` ${open.length} earlier ${open.length === 1 ? "alert" : "alerts"} in the list.` : "")}
          </span>
        </div>
        <span className="spacer" />
        {worst && <button className="primary" onClick={() => setSelected(worst.id)}>See what happened</button>}
      </section>

      <nav className="sources" aria-label="Start checking">
        {SOURCES.map((s) => (
          <button key={s.kind} onClick={() => setAdding(s.kind)}>
            <Icon name={s.icon} size={24} />
            <span><strong>{s.name}</strong><small>{s.hint}</small></span>
          </button>
        ))}
      </nav>

      <Checks source={source} state={state} events={events} rules={rules[source?.config ?? "default"]} selected={type} onSelect={setType} />

      <main>
        <div className="stack">
          {sources.length > 1 && (
            <label className="inline">
              Showing
              <select value={sourceId ?? ""} onChange={(e) => { chosen.current = true; setSourceId(Number(e.target.value)); }}>
                {sources.map((s) => <option key={s.id} value={s.id}>{isLive(s) ? "● " : ""}{s.name}{isLive(s) ? " (live)" : ""}</option>)}
              </select>
            </label>
          )}
          {source
            ? <LiveView source={source} state={state} events={events.filter((e) => e.source_id === source.id)} onStop={() => stopSource(source)} />
            : (
              <section className="panel empty">
                <h2>Three steps</h2>
                <ol>
                  <li>Choose a webcam, a photo or video, or a camera above.</li>
                  <li>Five checks run by themselves: seat, phone, fatigue, fall and door.</li>
                  <li>If something is wrong, you hear a sound and see an alert here.</li>
                </ol>
              </section>
            )}
        </div>
        <EventList events={events} selected={selected} type={type} onType={setType} ruleOf={ruleOf} onSelect={setSelected} onAcknowledge={acknowledge} />
      </main>

      <Toasts toasts={alerts.toasts} onDismiss={alerts.dismiss} onAcknowledge={acknowledge}
        onView={(id) => { alerts.dismiss(id); setSelected(id); }} />
      {event && <EventDetail key={event.id} event={event} onClose={() => setSelected(null)} />}
      {adding && <AddSource kind={adding} startWebcam={webcam.start} onClose={() => setAdding(null)} onAdded={added} />}
    </div>
  );
}
