/*!
 * handlab-ui.js ― 3つのアプリ（collect / annotate / recognize）で共通に使う部品
 *   ・MediaPipe Hand Landmarker の読み込み（GPU がだめなら CPU）
 *   ・カメラの開始・切りかえ
 *   ・ラベルの設定（キー・名前・色）
 *   ・手の骨格の描画、ファイルの保存 など
 */
(function () {
  "use strict";

  // MediaPipe（手の21点を推定するライブラリ）の場所。インターネット接続が必要です。
  const MP_VERSION = "0.10.21";
  const MP_BASE = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MP_VERSION}`;
  const MP_MODEL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";

  // ---------------------------------------------------------------------------
  // ラベル
  // ---------------------------------------------------------------------------
  // バージョン2：F・G・H の3つは、A・C・E と取り違えやすい動作としてわざと足したもの
  const DEFAULT_LABELS = [
    { key: "a", id: "wave", name: "手を振る" },
    { key: "b", id: "beckon_above", name: "手招き（上から）" },
    { key: "c", id: "beckon_below", name: "手招き（下から・手の甲）" },
    { key: "d", id: "guts_pose", name: "ガッツポーズ" },
    { key: "e", id: "still", name: "静止" },
    { key: "f", id: "no_wave", name: "いえいえ（横向きで振る）" },
    { key: "g", id: "shoo", name: "シッシッ（手の甲で払う）" },
    { key: "h", id: "push", name: "押す（手のひらを前後に）" },
  ];
  const NONE_ID = "none";
  const KNOWN_COLORS = {
    wave: "#D55E00", beckon_above: "#009E73", beckon_below: "#0072B2",
    guts_pose: "#E69F00", still: "#CC79A7",
    no_wave: "#56B4E9", shoo: "#8C564B", push: "#B59F00", none: "#9AA0A6",
  };
  const EXTRA_COLORS = ["#3D3D3D", "#E377C2", "#17BECF", "#7F7F7F"];
  const STORAGE_KEY = "handlab.labels.v2";   // バージョン1のラベル設定とは別に保存する

  function cloneLabels(list) {
    return list.map((l) => ({ key: l.key, id: l.id, name: l.name }));
  }

  function loadLabels() {
    try {
      const s = localStorage.getItem(STORAGE_KEY);
      if (s) {
        const v = JSON.parse(s);
        if (Array.isArray(v) && v.length > 0 && v.every((l) => l && typeof l.id === "string")) return cloneLabels(v);
      }
    } catch (e) { /* 保存できない環境では初期設定を使う */ }
    return cloneLabels(DEFAULT_LABELS);
  }

  function saveLabels(list) {
    try { localStorage.setItem(STORAGE_KEY, JSON.stringify(list)); } catch (e) { /* 無視 */ }
  }

  function labelColor(id) {
    if (KNOWN_COLORS[id]) return KNOWN_COLORS[id];
    let h = 0;
    for (const ch of String(id)) h = (h * 31 + ch.charCodeAt(0)) >>> 0;
    return EXTRA_COLORS[h % EXTRA_COLORS.length];
  }

  function labelName(id, list) {
    if (id === NONE_ID) return "なし";
    const l = (list || []).find((x) => x.id === id) || DEFAULT_LABELS.find((x) => x.id === id);
    return l ? l.name : id;
  }

  // キーボードのキー → "a" のような文字（日本語入力がオンでも物理キーで判定する）
  function keyOf(e) {
    if (e.code && /^Key[A-Z]$/.test(e.code)) return e.code.slice(3).toLowerCase();
    if (e.code && /^Digit[0-9]$/.test(e.code)) return e.code.slice(5);
    return (e.key || "").length === 1 ? e.key.toLowerCase() : "";
  }

  function isTyping(el) {
    if (!el) return false;
    const tag = (el.tagName || "").toLowerCase();
    return tag === "input" || tag === "textarea" || tag === "select" || el.isContentEditable;
  }

  // ---------------------------------------------------------------------------
  // MediaPipe Hand Landmarker
  // ---------------------------------------------------------------------------
  async function createHandLandmarker(onStatus, preferCPU) {
    const say = onStatus || (() => {});
    say("MediaPipe を読み込み中…（初回は数十秒かかることがあります）");
    const vision = await import(`${MP_BASE}/vision_bundle.mjs`);
    const fileset = await vision.FilesetResolver.forVisionTasks(`${MP_BASE}/wasm`);
    const make = (delegate) => vision.HandLandmarker.createFromOptions(fileset, {
      baseOptions: { modelAssetPath: MP_MODEL, delegate: delegate },
      runningMode: "VIDEO",
      numHands: 2,
      minHandDetectionConfidence: 0.5,
      minHandPresenceConfidence: 0.5,
      minTrackingConfidence: 0.5,
    });
    if (!preferCPU) {
      try {
        say("手のモデルを準備中（GPU）…");
        return { landmarker: await make("GPU"), delegate: "GPU" };
      } catch (e) {
        console.warn("GPU では動かなかったので CPU に切りかえます", e);
      }
    }
    say("手のモデルを準備中（CPU）…");
    return { landmarker: await make("CPU"), delegate: "CPU" };
  }

  // MediaPipe は「左右反転した（自撮りの）画像」を前提に左右の手を判定する。
  // カメラの映像はそのまま渡しているので、Left/Right を入れかえると、本人から見た左右になる。
  function correctedHandedness(cat) {
    if (!cat) return "";
    const n = cat.categoryName || cat.displayName || "";
    return n === "Left" ? "Right" : n === "Right" ? "Left" : n;
  }

  // 見つかった手のうち、いちばん大きく写っている手を選ぶ（キーボードを押す手が写り込んでも、ジェスチャの手を選ぶため）
  function pickHand(result, width, height) {
    if (!result || !result.landmarks || result.landmarks.length === 0) return null;
    const hd = result.handedness || result.handednesses || [];
    let best = -1, bestArea = -1;
    result.landmarks.forEach((lm, i) => {
      let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
      for (const p of lm) {
        x0 = Math.min(x0, p.x); x1 = Math.max(x1, p.x);
        y0 = Math.min(y0, p.y); y1 = Math.max(y1, p.y);
      }
      const area = (x1 - x0) * width * (y1 - y0) * height;
      if (area > bestArea) { bestArea = area; best = i; }
    });
    const cat = hd[best] && hd[best][0];
    return {
      index: best,
      landmarks: result.landmarks[best],
      handedness: correctedHandedness(cat),
      score: cat ? cat.score : 0,
    };
  }

  // ---------------------------------------------------------------------------
  // カメラ
  // ---------------------------------------------------------------------------
  async function listCameras() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) return [];
    const devs = await navigator.mediaDevices.enumerateDevices();
    return devs.filter((d) => d.kind === "videoinput");
  }

  function stopStream(stream) {
    if (stream) stream.getTracks().forEach((t) => t.stop());
  }

  async function openCamera(video, deviceId) {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      throw new Error("このブラウザではカメラを使えません。Chrome か Edge で開いてください。");
    }
    const video_c = { width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 30 } };
    if (deviceId) video_c.deviceId = { exact: deviceId };
    else video_c.facingMode = "user";
    const stream = await navigator.mediaDevices.getUserMedia({ video: video_c, audio: false });
    video.srcObject = stream;
    video.muted = true;
    video.playsInline = true;
    await video.play();
    for (let i = 0; i < 100 && !(video.videoWidth > 0); i++) await new Promise((r) => setTimeout(r, 30));
    return stream;
  }

  function cameraErrorMessage(e) {
    const n = e && e.name;
    if (n === "NotAllowedError" || n === "SecurityError") {
      return "カメラの使用が許可されていません。アドレスバーのカメラのアイコンから「許可」にして、ページを再読み込みしてください。" +
        "（Mac の場合は「システム設定 → プライバシーとセキュリティ → カメラ」でブラウザを許可）";
    }
    if (n === "NotFoundError" || n === "OverconstrainedError") return "カメラが見つかりません。カメラがつながっているか確認してください。";
    if (n === "NotReadableError") return "カメラを使えません。Zoom や Teams など、カメラを使っている他のアプリを閉じてください。";
    return "カメラを開始できませんでした：" + (e && e.message ? e.message : e);
  }

  // ---------------------------------------------------------------------------
  // 描画
  // ---------------------------------------------------------------------------
  const CONNECTIONS = [
    [0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8],
    [5, 9], [9, 10], [10, 11], [11, 12], [9, 13], [13, 14], [14, 15], [15, 16],
    [13, 17], [17, 18], [18, 19], [19, 20], [0, 17],
  ];
  const THUMB = new Set([1, 2, 3, 4]);

  // pts: [[x, y], ...]（キャンバスの画素の座標）21点
  function drawHand(ctx, pts, opts) {
    const o = Object.assign({ color: "#00e0a0", alpha: 1, size: 1 }, opts || {});
    const lw = Math.max(2, 3 * o.size);
    ctx.save();
    ctx.globalAlpha = o.alpha;
    ctx.lineCap = "round";
    for (const [a, b] of CONNECTIONS) {
      ctx.strokeStyle = "rgba(0,0,0,0.55)";
      ctx.lineWidth = lw + 3;
      ctx.beginPath(); ctx.moveTo(pts[a][0], pts[a][1]); ctx.lineTo(pts[b][0], pts[b][1]); ctx.stroke();
      ctx.strokeStyle = THUMB.has(b) ? "#ffd400" : o.color;   // 親指は黄色（手のひら／手の甲の見分けの手がかり）
      ctx.lineWidth = lw;
      ctx.beginPath(); ctx.moveTo(pts[a][0], pts[a][1]); ctx.lineTo(pts[b][0], pts[b][1]); ctx.stroke();
    }
    for (let i = 0; i < 21; i++) {
      const r = ([4, 8, 12, 16, 20].includes(i) ? 4.5 : 3) * o.size;
      ctx.fillStyle = i === 0 ? "#ff4d4d" : "#ffffff";
      ctx.strokeStyle = "rgba(0,0,0,0.7)";
      ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.arc(pts[i][0], pts[i][1], r, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
    }
    ctx.restore();
  }

  // MediaPipe の正規化座標（0〜1）→ キャンバスの画素
  function toPixels(landmarks, w, h) {
    return landmarks.map((p) => [p.x * w, p.y * h]);
  }

  // ---------------------------------------------------------------------------
  // ファイル
  // ---------------------------------------------------------------------------
  function download(filename, data, mime) {
    const blob = data instanceof Blob ? data : new Blob([data], { type: mime || "text/plain" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 60000);
  }

  function stamp(d) {
    const z = (n) => String(n).padStart(2, "0");
    d = d || new Date();
    return `${d.getFullYear()}${z(d.getMonth() + 1)}${z(d.getDate())}-${z(d.getHours())}${z(d.getMinutes())}${z(d.getSeconds())}`;
  }

  function fmtTime(ms) {
    const s = Math.max(0, ms) / 1000;
    const m = Math.floor(s / 60);
    return `${m}:${(s - m * 60).toFixed(1).padStart(4, "0")}`;
  }

  function safeName(s) {
    return String(s || "").trim().replace(/[^A-Za-z0-9_-]+/g, "").slice(0, 24);
  }

  window.HandLabUI = {
    MP_VERSION, DEFAULT_LABELS, NONE_ID,
    loadLabels, saveLabels, cloneLabels, labelColor, labelName, keyOf, isTyping,
    createHandLandmarker, pickHand, correctedHandedness,
    listCameras, openCamera, stopStream, cameraErrorMessage,
    drawHand, toPixels, download, stamp, fmtTime, safeName,
  };
})();
