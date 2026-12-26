import { Icon } from "./Icon";
import { canMark, CHECKS, isLive, levelText, ruleText, type AlertEvent, type LiveState, type Rules, type Source } from "@/lib/api";

interface Props {
  source: Source | null;
  state: LiveState | null;
  events: AlertEvent[]; // alerts of all sources
  rules: Rules | undefined;
  selected: string; // alert type the list is limited to, or ""
  onSelect: (type: string) => void;
}

interface Now {
  tone: "ok" | "warn" | "bad" | "off";
  text: string; // empty during an alert: the name of the card already says what is happening
  fill?: number; // 0..1, how close to an alert
}

const peopleText = (s: LiveState) => `${s.people.length} ${s.people.length === 1 ? "person" : "people"} in total`;

/** What this check sees at the moment. */
function describe(type: string, source: Source | null, state: LiveState | null): Now {
  if (!source || !isLive(source)) return { tone: "off", text: "Not watching now" };
  if (!state?.fps) return { tone: "off", text: "Starting…" };
  if (type === "door_entry" && !state.door_watched) {
    return { tone: "off", text: canMark(source) ? "Mark the door below" : "No door in these settings" };
  }
  if (type === "no_operator" && !state.empty_alert) return { tone: "off", text: `${peopleText(state)}, alert is off` };
  const p = state.progress[type];
  if (p?.alert) return { tone: "bad", text: "", fill: 1 };
  if (p) {
    const now = { no_operator: "Nobody there", phone_use: "Phone in use", fatigue: "Looks tired", fall: "Person is down" }[type] ?? (state.door_must_open ? "Door is open" : "Someone is there");
    const left = Math.ceil(p.limit - p.seconds);
    return { tone: "warn", text: left > 0 ? `${now}: alert in ${left} s` : now, fill: p.seconds / p.limit };
  }
  if (type === "no_operator") return { tone: "ok", text: peopleText(state) };
  if (type === "phone_use") return { tone: "ok", text: "No phone in use" };
  if (type === "fall") return { tone: "ok", text: "Nobody is down" };
  if (type === "door_entry") {
    if (!state.door_must_open) return { tone: "ok", text: "Nobody at the door" };
    return state.door_open === null ? { tone: "off", text: "Learning how the closed door looks" } : { tone: "ok", text: "Door is closed" };
  }
  return { tone: "ok", text: `Score ${Math.max(0, ...state.people.map((x) => x.fatigue))} of 100` };
}

/** One card per alert type: what it sees now, its level and rule, and how many alerts it raised. */
export function Checks({ source, state, events, rules, selected, onSelect }: Props) {
  return (
    <section className="checks" aria-label="Alert types">
      {Object.entries(CHECKS).map(([type, c]) => {
        const now = describe(type, source, state);
        const mine = events.filter((e) => e.type === type);
        const open = mine.filter((e) => e.status === "open").length;
        const rule = rules?.[type];
        return (
          <button key={type} className={`check ${now.tone}`} aria-pressed={selected === type}
            title={selected === type ? "Show all alerts again" : "Show only these alerts"} onClick={() => onSelect(selected === type ? "" : type)}>
            <span className="check-name"><Icon name={type} size={18} /> {c.title}</span>
            {rule && <span className={`tag ${rule.level}`}>{levelText(rule.level)}</span>}
            {now.text && <strong>{now.tone === "ok" ? `Now: ${now.text}` : now.text}</strong>}
            <span className="bar"><i style={{ width: `${100 * (now.fill ?? 0)}%` }} /></span>
            {rule && <small>{ruleText(type, rule)}</small>}
            <span className="counts">
              <b className={open ? "open" : ""}>{open} open</b> <span className="muted">· {mine.length} in total</span>
            </span>
          </button>
        );
      })}
    </section>
  );
}
