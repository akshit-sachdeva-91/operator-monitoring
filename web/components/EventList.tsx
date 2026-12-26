import { useEffect, useState } from "react";
import { Icon } from "./Icon";
import { CHECKS, checkText, clock, LEVEL_NAMES, levelText, nextLevel, type AlertEvent, type Level, type Rules } from "@/lib/api";

interface Props {
  events: AlertEvent[];
  selected: string | null;
  type: string;
  onType: (type: string) => void;
  ruleOf: (e: AlertEvent) => Rules[string] | undefined;
  onSelect: (id: string) => void;
  onAcknowledge: (...ids: string[]) => void;
}

const STATUS = { open: "Needs attention", acknowledged: "Seen", resolved: "Solved" };

export function EventList({ events, selected, type, onType, ruleOf, onSelect, onAcknowledge }: Props) {
  const [now, setNow] = useState(() => Date.now() / 1000);
  const [level, setLevel] = useState("");
  const [status, setStatus] = useState("");
  useEffect(() => {
    const timer = setInterval(() => setNow(Date.now() / 1000), 1000);
    return () => clearInterval(timer);
  }, []);
  const shown = events.filter((e) =>
    (!type || e.type === type) && (!level || e.level === level) && (!status || e.status === status));

  const open = shown.filter((e) => e.status === "open");

  return (
    <section className="panel events">
      <div className="events-head">
        <h2>Alerts</h2>
        {open.length > 1 && <button onClick={() => onAcknowledge(...open.map((e) => e.id))}>Acknowledge all ({open.length})</button>}
      </div>
      <div className="filters">
        <select aria-label="Type" value={type} onChange={(e) => onType(e.target.value)}>
          <option value="">All types</option>
          {Object.entries(CHECKS).map(([k, v]) => <option key={k} value={k}>{v.title}</option>)}
        </select>
        <select aria-label="Level" value={level} onChange={(e) => setLevel(e.target.value)}>
          <option value="">All levels</option>
          {(Object.keys(LEVEL_NAMES) as Level[]).map((l) => <option key={l} value={l}>{levelText(l)}</option>)}
        </select>
        <select aria-label="Status" value={status} onChange={(e) => setStatus(e.target.value)}>
          <option value="">Any status</option>
          {Object.entries(STATUS).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
        </select>
      </div>
      <ul>
        {shown.map((e) => {
          const next = nextLevel(e, ruleOf(e), now);
          return (
          <li key={e.id} className={`event edge-${e.level} ${e.status}`} aria-current={e.id === selected}>
            <button className="event-open" onClick={() => onSelect(e.id)}>
              {e.snapshot ? <img src={`/api/events/${e.id}/snapshot`} alt="" loading="lazy" /> : <span className="no-image"><Icon name={e.type} /></span>}
              <span className="event-text">
                <strong>{checkText(e.type).title}</strong>
                <small><span className={`tag ${e.level}`}>{levelText(e.level)}</span> {clock(e.created_at)}</small>
                {next && <small className="next">{next}</small>}
                <small className="cut">{e.camera}</small>
              </span>
            </button>
            {e.status === "open"
              ? <button onClick={() => onAcknowledge(e.id)}>Acknowledge</button>
              : <small className="done"><Icon name="ok" size={14} /> {STATUS[e.status]}</small>}
          </li>
          );
        })}
      </ul>
      {!shown.length && <p className="muted">{events.length ? "No alerts match these filters." : "No alerts so far. New ones appear here with a sound."}</p>}
    </section>
  );
}
