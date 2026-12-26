import { Icon } from "./Icon";
import { checkText, clock, levelText } from "@/lib/api";
import type { Toast } from "@/lib/useAlerts";

interface Props {
  toasts: Toast[];
  onView: (id: string) => void;
  onAcknowledge: (id: string) => void;
  onDismiss: (id: string) => void;
}

export function Toasts({ toasts, onView, onAcknowledge, onDismiss }: Props) {
  // Two at most, so they do not cover the page: the newest and the most serious of the others.
  const [newest, ...rest] = toasts;
  const worst = [...rest].sort((a, b) => b.event.level.localeCompare(a.event.level))[0];
  const shown = [newest, worst].filter(Boolean);
  return (
    <div className="toasts" role="alert">
      {shown.map(({ event: e, raised }) => (
        <div key={e.id} className={`toast edge-${e.level}`}>
          {e.snapshot && <img src={`/api/events/${e.id}/snapshot`} alt="" />}
          <div className="toast-body">
            <p className={`tag ${e.level}`}><Icon name={e.type} size={14} /> {raised ? "Now " : ""}{levelText(e.level)}</p>
            <strong>{checkText(e.type).title}</strong>
            <small>{e.camera} · {clock(e.created_at)}</small>
            <p>{checkText(e.type).advice}</p>
            <div className="actions">
              <button className="primary" onClick={() => onView(e.id)}>See what happened</button>
              <button onClick={() => onAcknowledge(e.id)}>Acknowledge</button>
              <button className="quiet" onClick={() => onDismiss(e.id)}>Hide</button>
            </div>
          </div>
        </div>
      ))}
      {toasts.length > 2 && <p className="more">{toasts.length - 2} more in the list</p>}
    </div>
  );
}
