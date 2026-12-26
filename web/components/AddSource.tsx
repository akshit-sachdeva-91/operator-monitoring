import { useEffect, useState, type FormEvent } from "react";
import { Icon } from "./Icon";
import { Modal } from "./Modal";
import { api, configName, errorText, post, uploadFile, type Source } from "@/lib/api";

export type Kind = "webcam" | "file" | "rtsp";

export const SOURCES: { kind: Kind; icon: string; name: string; hint: string }[] = [
  { kind: "webcam", icon: "webcam", name: "Use my webcam", hint: "Watch yourself live" },
  { kind: "file", icon: "upload", name: "Upload a photo or video", hint: "Or drop a file on this page" },
  { kind: "rtsp", icon: "rtsp", name: "Connect a camera", hint: "With its RTSP address" },
];

interface Props {
  kind: Kind;
  startWebcam: (config: string) => Promise<Source>;
  onClose: () => void;
  onAdded: (s: Source) => void;
}

export function AddSource({ kind, startWebcam, onClose, onAdded }: Props) {
  const [configs, setConfigs] = useState<string[]>(["default"]);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    api<string[]>("/configs").then(setConfigs, (e) => setError(errorText(e)));
  }, []);

  async function submit(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const form = new FormData(e.currentTarget);
    const config = String(form.get("config"));
    setBusy(true);
    setError("");
    try {
      onAdded(
        kind === "webcam" ? await startWebcam(config)
        : kind === "file" ? await uploadFile(form.get("file") as File, config)
        : await post<Source>("/cameras", Object.fromEntries(form)));
    } catch (err) {
      setError(errorText(err));
      setBusy(false);
    }
  }

  return (
    <Modal title={SOURCES.find((s) => s.kind === kind)!.name} onClose={onClose}>
      <form className="stack" onSubmit={submit}>
        {kind === "webcam" && (
          <p>Sit in front of the webcam, then try holding a phone, closing your eyes, or leaving the seat for 20 seconds.
            The pictures go only to this server. The webcam stops when you press Stop or close the page.</p>
        )}
        {kind === "file" && (
          <>
            <label>Photo or video<input name="file" type="file" accept=".mp4,.avi,.mov,.mkv,.webm,.jpg,.jpeg,.png,.webp,.bmp" required /></label>
            <p className="muted">A photo is checked as if the scene stayed exactly like that for 30 seconds.</p>
          </>
        )}
        {kind === "rtsp" && (
          <>
            <label>Name<input name="name" placeholder="Control room 1" required /></label>
            <label>Address<input name="url" placeholder="rtsp://camera:554/stream" pattern="rtsps?://.+" required /></label>
          </>
        )}
        <label>
          Room settings
          <select name="config">{configs.map((c) => <option key={c} value={c}>{configName(c)}</option>)}</select>
          <small>Where the seat and the restricted door are in the picture.</small>
        </label>
        <button className="primary" disabled={busy}><Icon name={kind === "file" ? "upload" : kind} size={18} /> {busy ? "Starting…" : "Start checking"}</button>
        {error && <p className="error" role="alert">{error}</p>}
      </form>
    </Modal>
  );
}
