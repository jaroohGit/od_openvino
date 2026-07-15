"use client";

import { useEffect, useRef, useState } from "react";

interface Detection {
  id: number;
  label: string;
  score: number;
  box: [number, number, number, number];
}

interface DetectionData {
  detections: Detection[];
  fps: number;
}

const BACKEND = process.env.NEXT_PUBLIC_BACKEND_URL ?? "http://localhost:8000";

export default function HomePage() {
  const [data, setData] = useState<DetectionData>({ detections: [], fps: 0 });
  const [connected, setConnected] = useState(false);
  const [streamError, setStreamError] = useState(false);
  const [odEnabled, setOdEnabled] = useState(true);
  const [camEnabled, setCamEnabled] = useState(true);
  const [toggling, setToggling] = useState(false);
  const imgRef = useRef<HTMLImageElement>(null);

  const handleToggle = async () => {
    setToggling(true);
    try {
      const res = await fetch(`${BACKEND}/detection/toggle`, { method: "POST" });
      if (res.ok) {
        const json = await res.json();
        setOdEnabled(json.od_enabled);
      }
    } finally {
      setToggling(false);
    }
  };

  const handleCamToggle = async () => {
    setToggling(true);
    try {
      const res = await fetch(`${BACKEND}/camera/toggle`, { method: "POST" });
      if (res.ok) {
        const json = await res.json();
        setCamEnabled(json.cam_enabled);
      }
    } finally {
      setToggling(false);
    }
  };

  // Poll /detections every 500 ms
  useEffect(() => {
    let timer: ReturnType<typeof setInterval>;

    const poll = async () => {
      try {
        const res = await fetch(`${BACKEND}/detections`, { cache: "no-store" });
        if (!res.ok) throw new Error("non-ok");
        const json: DetectionData = await res.json();
        setData(json);
        setConnected(true);
      } catch {
        setConnected(false);
      }
    };

    poll();
    timer = setInterval(poll, 500);
    return () => clearInterval(timer);
  }, []);

  // เปิดกล้องเมื่อ frontend โหลด, ปิดกล้องเมื่อปิด tab/browser
  useEffect(() => {
    fetch(`${BACKEND}/camera/on`, { method: "POST" }).catch(() => {});

    const handleUnload = () => {
      navigator.sendBeacon(`${BACKEND}/camera/off`);
    };
    window.addEventListener("beforeunload", handleUnload);
    return () => {
      window.removeEventListener("beforeunload", handleUnload);
      fetch(`${BACKEND}/camera/off`, { method: "POST" }).catch(() => {});
    };
  }, []);

  return (
    <div className="page">
      {/* Header */}
      <div className="header">
        <h1>YOLO + OpenVINO Detection</h1>
        <span className={`badge ${connected ? "badge-green" : "badge-red"}`}>
          {connected ? "Connected" : "Disconnected"}
        </span>
        <button
          className={`toggle-btn ${odEnabled ? "toggle-btn-on" : "toggle-btn-off"}`}
          onClick={handleToggle}
          disabled={toggling || !connected}
        >
          {toggling ? "..." : odEnabled ? "⏹ Stop Detection" : "▶ Start Detection"}
        </button>
        <button
          className={`toggle-btn ${camEnabled ? "toggle-btn-on" : "toggle-btn-off"}`}
          onClick={handleCamToggle}
          disabled={toggling || !connected}
        >
          {camEnabled ? "📷 Camera OFF" : "📷 Camera ON"}
        </button>
      </div>

      <div className="layout">
        {/* Left: video stream */}
        <div className="stream-panel">
          {streamError ? (
            <div className="stream-placeholder">
              <span>⚠️ Stream unavailable</span>
              <span style={{ fontSize: "0.8rem" }}>
                Start the backend: <code>python src/server.py</code>
              </span>
            </div>
          ) : (
            // eslint-disable-next-line @next/next/no-img-element
            <img
              ref={imgRef}
              src={`${BACKEND}/video_feed`}
              alt="Live detection stream"
              onError={() => setStreamError(true)}
              onLoad={() => setStreamError(false)}
            />
          )}
        </div>

        {/* Right: stats + detection table */}
        <div className="info-panel">
          {/* FPS card */}
          <div className="card">
            <div className="card-title">Inference FPS</div>
            <div className="fps-value">{data.fps.toFixed(1)}</div>
            <div className="fps-unit">frames / second</div>
          </div>

          {/* Object count card */}
          <div className="card">
            <div className="card-title">Objects detected</div>
            <div className="count-value">{data.detections.length}</div>
          </div>

          {/* Detections table */}
          <div className="card">
            <div className="card-title">Detections</div>
            <table className="det-table">
              <thead>
                <tr>
                  <th>Label</th>
                  <th>ID</th>
                  <th>Score</th>
                </tr>
              </thead>
              <tbody>
                {data.detections.length === 0 ? (
                  <tr className="empty-row">
                    <td colSpan={3}>No objects detected</td>
                  </tr>
                ) : (
                  data.detections.map((d, i) => (
                    <tr key={i}>
                      <td className="label-cell">{d.label}</td>
                      <td className="id-cell">#{d.id}</td>
                      <td>
                        <div className="score-bar-wrap">
                          <div className="score-bar">
                            <div
                              className="score-bar-fill"
                              style={{ width: `${(d.score * 100).toFixed(0)}%` }}
                            />
                          </div>
                          <span className="score-text">
                            {(d.score * 100).toFixed(1)}%
                          </span>
                        </div>
                      </td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  );
}
