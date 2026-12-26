import { useCallback, useEffect, useRef, useState } from "react";
import { post, savedSettings, saveSettings, type Source } from "./api";

const FPS = 12;
const WIDTH = 960;

/** Sends the browser's webcam to the server, one picture at a time. Analysis happens in the worker. */
export function useWebcam(onError: (message: string) => void) {
  const [sourceId, setSourceId] = useState<number | null>(null);
  const cleanup = useRef<(() => void) | null>(null);

  const stop = useCallback(() => {
    cleanup.current?.();
    cleanup.current = null;
    setSourceId(null);
  }, []);

  useEffect(() => stop, [stop]);

  const start = useCallback(async (config: string): Promise<Source> => {
    stop();
    if (!navigator.mediaDevices) {
      throw new Error("The browser only allows the webcam on localhost or https. Open this page as http://localhost.");
    }
    let stream: MediaStream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false });
    } catch (e) {
      const name = (e as Error).name;
      throw new Error(
        name === "NotAllowedError" ? "The webcam is blocked. Allow it in the browser's address bar and try again."
        : name === "NotFoundError" ? "No webcam was found on this computer."
        : "The webcam could not be started. Another program may be using it.");
    }
    const release = () => stream.getTracks().forEach((t) => t.stop());
    let source: Source;
    try {
      source = await post<Source>("/webcam", { config });
      await saveSettings(source.id, savedSettings());
    } catch (e) {
      release();
      throw e;
    }

    const video = document.createElement("video");
    video.srcObject = stream;
    video.muted = true;
    video.playsInline = true;
    const canvas = document.createElement("canvas");
    // Timers of a page in the background run only once a second; those of a Web Worker do not.
    const url = URL.createObjectURL(new Blob([`setInterval(() => postMessage(0), ${1000 / FPS})`], { type: "text/javascript" }));
    const ticker = new Worker(url);
    let busy = false;
    let ended = false;
    let failures = 0;

    cleanup.current = () => {
      ended = true;
      ticker.terminate();
      URL.revokeObjectURL(url);
      release();
    };
    ticker.onmessage = async () => {
      if (busy || ended || !video.videoWidth) return;
      busy = true;
      try {
        canvas.width = Math.min(WIDTH, video.videoWidth);
        canvas.height = Math.round((canvas.width * video.videoHeight) / video.videoWidth);
        canvas.getContext("2d")!.drawImage(video, 0, 0, canvas.width, canvas.height);
        const picture = await new Promise<Blob | null>((done) => canvas.toBlob(done, "image/jpeg", 0.8));
        if (picture && !ended) {
          const res = await fetch(`/api/sources/${source.id}/frame`, { method: "POST", body: picture });
          if (!res.ok) throw new Error();
          failures = 0;
          const { status } = await res.json();
          if (!ended && status !== "running" && status !== "pending") stop();
        }
      } catch {
        if (!ended && ++failures === 40) {
          stop();
          onError("The webcam was stopped because the server could not be reached.");
        }
      } finally {
        busy = false;
      }
    };
    stream.getVideoTracks()[0].onended = () => {
      if (ended) return;
      stop();
      onError("The webcam was disconnected.");
    };
    await video.play().catch(() => {});
    setSourceId(source.id);
    return source;
  }, [stop, onError]);

  return { sourceId, start, stop };
}
