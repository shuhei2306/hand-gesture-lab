/*!
 * handlab-core.js ― 手のジェスチャ認識（第11回）の「前処理・特徴量・モデル推論」
 *
 * ノートブック hand_gesture_training.ipynb の
 *   手順①（座標の整理・欠損の補間・等間隔化）→ 手順②（移動平均）→ 手順③（窓）→ 手順④（特徴量）
 * と「同じ計算」を、ブラウザの中でリアルタイムに行います。
 *
 * 学習のときと認識のときで前処理がずれると、モデルは正しく動きません。
 * ノートブックの特徴量の計算を変えたら、このファイルも同じように変えてください（逆も同じ）。
 * 設定（窓の長さ・移動平均の幅・特徴量のグループなど）は model.json に入っているので、
 * 設定を変えるだけならこのファイルを触る必要はありません。
 *
 * ブラウザでは window.HandLab、Node.js では require() で使えます。
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.HandLab = factory();
}(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  // ---------------------------------------------------------------------------
  // 手の21点（MediaPipe Hand Landmarker の番号）
  // ---------------------------------------------------------------------------
  const LANDMARK_NAMES = [
    "WRIST",
    "THUMB_CMC", "THUMB_MCP", "THUMB_IP", "THUMB_TIP",
    "INDEX_MCP", "INDEX_PIP", "INDEX_DIP", "INDEX_TIP",
    "MIDDLE_MCP", "MIDDLE_PIP", "MIDDLE_DIP", "MIDDLE_TIP",
    "RING_MCP", "RING_PIP", "RING_DIP", "RING_TIP",
    "PINKY_MCP", "PINKY_PIP", "PINKY_DIP", "PINKY_TIP",
  ];
  // 各点の「親」（手首から指先へ向かう骨の根元）。骨 = 親 → 子 のベクトル（20本）
  const PARENT = [-1, 0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 0, 13, 14, 15, 0, 17, 18, 19];
  const FINGER_TIPS = [["THUMB", 4], ["INDEX", 8], ["MIDDLE", 12], ["RING", 16], ["PINKY", 20]];
  const JOINTS = [1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15, 17, 18, 19];   // 曲がる関節（角度の特徴量用）
  // 描画用の線（MediaPipe の HAND_CONNECTIONS と同じ）
  const HAND_CONNECTIONS = [
    [0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8],
    [5, 9], [9, 10], [10, 11], [11, 12], [9, 13], [13, 14], [14, 15], [15, 16],
    [13, 17], [17, 18], [18, 19], [19, 20], [0, 17],
  ];

  // 特徴量のグループと統計量（並び順はノートブックと同じにすること）
  const GROUP_ORDER = ["dir", "ext", "palm", "angle", "motion", "freq"];
  const STAT_ORDER = ["mean", "std", "min", "max"];
  const FREQ_SIGNALS = ["freq_x", "freq_y", "freq_ext"];

  const DEFAULT_CONFIG = {
    fs: 30,            // 等間隔にそろえるサンプリング周波数 [Hz]
    win_sec: 1.0,      // 窓の長さ [秒]
    hop_sec: 0.5,      // 窓のずらし幅 [秒]（学習用。認識ではフレームごとに最新の窓を使う）
    max_gap_ms: 250,   // これ以下の欠損（手が見えない時間）は前後から直線で補間する [ms]
    smooth: 3,         // 移動平均の幅（奇数。1 ならフィルタなし）
    mirror_left: true, // 左手は左右反転して右手と同じ向きにそろえる
    groups: ["dir", "ext", "palm", "motion"],
    stats: ["mean", "std"],
  };

  function normalizeConfig(cfg) {
    const c = Object.assign({}, DEFAULT_CONFIG, cfg || {});
    c.fs = Number(c.fs);
    c.win_sec = Number(c.win_sec);
    c.hop_sec = Number(c.hop_sec);
    c.max_gap_ms = Number(c.max_gap_ms);
    c.smooth = Math.max(1, Math.round(Number(c.smooth)));
    if (c.smooth % 2 === 0) c.smooth += 1;
    c.groups = Array.from(c.groups);
    c.stats = Array.from(c.stats);
    return c;
  }

  function windowLength(cfg) {
    return Math.round(cfg.win_sec * cfg.fs);
  }

  // ---------------------------------------------------------------------------
  // 特徴量の名前
  // ---------------------------------------------------------------------------
  function signalNames(group) {
    switch (group) {
      case "dir": {
        const out = [];
        for (let c = 1; c < 21; c++) out.push(`dir_${LANDMARK_NAMES[c]}_x`, `dir_${LANDMARK_NAMES[c]}_y`);
        return out;
      }
      case "ext": return FINGER_TIPS.map(([f]) => `ext_${f}`);
      case "palm": return ["palm_facing"];
      case "angle": return JOINTS.map((j) => `angle_${LANDMARK_NAMES[j]}`);
      case "motion": return ["move_x", "move_y", "move_speed"];
      default: return [];
    }
  }

  function featureNames(config) {
    const cfg = normalizeConfig(config);
    const names = [];
    for (const g of GROUP_ORDER) {
      if (!cfg.groups.includes(g)) continue;
      if (g === "freq") {
        for (const s of FREQ_SIGNALS) names.push(`${s}__peak_hz`, `${s}__peak_amp`);
        continue;
      }
      for (const sig of signalNames(g)) {
        for (const st of STAT_ORDER) if (cfg.stats.includes(st)) names.push(`${sig}__${st}`);
      }
    }
    return names;
  }

  // ---------------------------------------------------------------------------
  // 手順①の一部：座標の整理
  //   MediaPipe の正規化座標（x は画像の幅、y は画像の高さを 1 とした値）を、
  //   縦横の単位をそろえた2次元座標にする（x に 幅/高さ を掛ける）。左手は左右反転。
  //   戻り値: Float64Array(42) = [x0, y0, x1, y1, ..., x20, y20]
  // ---------------------------------------------------------------------------
  function toCanonical(landmarks, width, height, mirror) {
    const aspect = width / height;
    const out = new Float64Array(42);
    for (let i = 0; i < 21; i++) {
      const p = landmarks[i];
      const x = p.x * aspect;
      out[2 * i] = mirror ? -x : x;
      out[2 * i + 1] = p.y;
    }
    return out;
  }

  // ---------------------------------------------------------------------------
  // 手順①②③（リアルタイム版）
  //   フレームを1つずつ受け取り、
  //   ・等間隔（fs Hz）の時刻に直線補間で値を作る（欠損が max_gap_ms 以下なら補間、それより長ければ欠損のまま）
  //   ・中心移動平均（幅 smooth）をかける
  //   ・直近 T サンプル（= 1つの窓）をためておく
  //   ノートブックの resample() → moving_average() と同じ結果になる。
  // ---------------------------------------------------------------------------
  class StreamPreprocessor {
    constructor(config) {
      this.cfg = normalizeConfig(config);
      this.step = 1000 / this.cfg.fs;
      this.T = windowLength(this.cfg);
      this.half = Math.floor(this.cfg.smooth / 2);
      this.reset();
    }

    reset() {
      this.t0 = null;          // 等間隔の時刻の起点（最初のフレームの時刻）
      this.k = 0;              // 次に作る等間隔サンプルの番号
      this.lastT = -Infinity;  // 最後に受け取ったフレームの時刻
      this.last = null;        // 最後に手が見えたフレーム {t, p}
      this.raw = [];           // 移動平均の前のサンプル（直近 smooth 個）
      this.nRaw = 0;
      this.win = [];           // 移動平均の後のサンプル（直近 T 個）
    }

    // t: 時刻 [ms]、p: toCanonical() の結果（手が見えなければ null）
    // 戻り値: 新しくできた（移動平均の後の）サンプル [{k, t, p}]。欠損のサンプルは p = null
    push(t, p) {
      const out = [];
      if (this.t0 === null) this.t0 = t;
      if (!(t > this.lastT)) return out;   // 時刻が同じ・戻ったフレームは使わない
      this.lastT = t;
      if (!p) return out;                 // 手が見えない：次に見えたときにまとめて処理する
      for (;;) {
        const g = this.t0 + this.k * this.step;   // 次の等間隔の時刻
        if (g > t) break;
        let v = null;
        if (g === t) {
          v = Float64Array.from(p);
        } else if (this.last !== null && t - this.last.t <= this.cfg.max_gap_ms) {
          const ta = this.last.t;
          const pa = this.last.p;
          const w = (g - ta) / (t - ta);
          v = new Float64Array(42);
          for (let i = 0; i < 42; i++) v[i] = pa[i] + w * (p[i] - pa[i]);
        }
        this._addRaw(v, out);
        this.k++;
      }
      this.last = { t: t, p: Float64Array.from(p) };
      return out;
    }

    _addRaw(v, out) {
      const w = this.cfg.smooth;
      const h = this.half;
      this.raw.push(v);
      if (this.raw.length > w) this.raw.shift();
      const n = this.nRaw++;
      if (n < h) return;                  // 移動平均の中心がまだ決まらない
      const m = n - h;                    // 移動平均の中心のサンプル番号
      let f = null;
      if (n >= 2 * h && this.raw.every((r) => r !== null)) {
        f = new Float64Array(42);
        for (let i = 0; i < 42; i++) {
          let s = 0;
          for (let j = 0; j < w; j++) s += this.raw[j][i];
          f[i] = s / w;
        }
      }
      this.win.push(f);
      if (this.win.length > this.T) this.win.shift();
      out.push({ k: m, t: this.t0 + m * this.step, p: f });
    }

    // 直近の窓（T 個のサンプル）。まだたまっていない、または欠損を含むときは null
    window() {
      if (this.win.length < this.T) return null;
      for (const f of this.win) if (f === null) return null;
      return this.win.slice();
    }

    // 最後に手が見えてからの時間 [ms]
    msSinceHand(now) {
      return this.last ? now - this.last.t : Infinity;
    }
  }

  // ---------------------------------------------------------------------------
  // 手順④ 特徴量抽出：1つの窓（T 個の Float64Array(42)）→ 特徴量のベクトル
  // ---------------------------------------------------------------------------
  function dist(p, i, j) {
    const dx = p[2 * j] - p[2 * i];
    const dy = p[2 * j + 1] - p[2 * i + 1];
    return Math.sqrt(dx * dx + dy * dy);
  }

  function windowSignals(win, fs) {
    const T = win.length;
    const sig = {};
    const make = (name, n) => (sig[name] = new Float64Array(n));
    const palm = new Float64Array(T);
    for (let t = 0; t < T; t++) {
      palm[t] = Math.max((dist(win[t], 0, 5) + dist(win[t], 0, 17) + dist(win[t], 5, 17)) / 3, 1e-9);
    }
    // dir：骨の向き（長さ1に正規化した2次元ベクトル）
    for (let c = 1; c < 21; c++) {
      const sx = make(`dir_${LANDMARK_NAMES[c]}_x`, T);
      const sy = make(`dir_${LANDMARK_NAMES[c]}_y`, T);
      const pr = PARENT[c];
      for (let t = 0; t < T; t++) {
        const p = win[t];
        const vx = p[2 * c] - p[2 * pr];
        const vy = p[2 * c + 1] - p[2 * pr + 1];
        const n = Math.sqrt(vx * vx + vy * vy);
        sx[t] = n > 0 ? vx / n : 0;
        sy[t] = n > 0 ? vy / n : 0;
      }
    }
    // ext：指の伸び具合（手首〜指先の距離 ÷ 手のひらの大きさ）
    for (const [f, tip] of FINGER_TIPS) {
      const s = make(`ext_${f}`, T);
      for (let t = 0; t < T; t++) s[t] = dist(win[t], 0, tip) / palm[t];
    }
    // palm：手のひら／手の甲のどちらがカメラを向いているか（外積の符号）
    {
      const s = make("palm_facing", T);
      for (let t = 0; t < T; t++) {
        const p = win[t];
        const ax = p[10] - p[0], ay = p[11] - p[1];   // 手首 → 人差し指の付け根
        const bx = p[34] - p[0], by = p[35] - p[1];   // 手首 → 小指の付け根
        const cross = ax * by - ay * bx;
        const den = Math.sqrt(ax * ax + ay * ay) * Math.sqrt(bx * bx + by * by);
        s[t] = den > 0 ? cross / den : 0;
      }
    }
    // angle：関節の曲がり角（ラジアン、符号つき）
    for (const j of JOINTS) {
      const s = make(`angle_${LANDMARK_NAMES[j]}`, T);
      const pr = PARENT[j];
      for (let t = 0; t < T; t++) {
        const p = win[t];
        const ux = p[2 * j] - p[2 * pr], uy = p[2 * j + 1] - p[2 * pr + 1];
        const vx = p[2 * (j + 1)] - p[2 * j], vy = p[2 * (j + 1) + 1] - p[2 * j + 1];
        s[t] = Math.atan2(ux * vy - uy * vx, ux * vx + uy * vy);
      }
    }
    // motion：手のひらの中心の速度（手のひらの大きさ／秒）
    const cx = new Float64Array(T);
    const cy = new Float64Array(T);
    for (let t = 0; t < T; t++) {
      const p = win[t];
      cx[t] = ((((p[0] + p[10]) + p[18]) + p[26]) + p[34]) / 5;
      cy[t] = ((((p[1] + p[11]) + p[19]) + p[27]) + p[35]) / 5;
    }
    {
      const mx = make("move_x", T - 1);
      const my = make("move_y", T - 1);
      const ms = make("move_speed", T - 1);
      for (let t = 1; t < T; t++) {
        const vx = (cx[t] - cx[t - 1]) / palm[t] * fs;
        const vy = (cy[t] - cy[t - 1]) / palm[t] * fs;
        mx[t - 1] = vx;
        my[t - 1] = vy;
        ms[t - 1] = Math.sqrt(vx * vx + vy * vy);
      }
    }
    return { sig, palm, cx, cy };
  }

  function stat(name, s) {
    const n = s.length;
    if (name === "mean") {
      let a = 0;
      for (let i = 0; i < n; i++) a += s[i];
      return a / n;
    }
    if (name === "std") {
      let a = 0;
      for (let i = 0; i < n; i++) a += s[i];
      const m = a / n;
      let v = 0;
      for (let i = 0; i < n; i++) v += (s[i] - m) * (s[i] - m);
      return Math.sqrt(v / n);
    }
    if (name === "min") {
      let a = Infinity;
      for (let i = 0; i < n; i++) if (s[i] < a) a = s[i];
      return a;
    }
    if (name === "max") {
      let a = -Infinity;
      for (let i = 0; i < n; i++) if (s[i] > a) a = s[i];
      return a;
    }
    throw new Error("unknown stat: " + name);
  }

  // くり返しの速さ：平均を引いた信号の振幅スペクトル（DFT）の山の位置と高さ
  function peakFrequency(s, fs) {
    const T = s.length;
    let m = 0;
    for (let i = 0; i < T; i++) m += s[i];
    m /= T;
    let best = -1, bestK = 0;
    for (let k = 1; k <= Math.floor(T / 2); k++) {
      let re = 0, im = 0;
      for (let t = 0; t < T; t++) {
        const z = s[t] - m;
        const a = (2 * Math.PI * k * t) / T;
        re += z * Math.cos(a);
        im -= z * Math.sin(a);
      }
      const mag = Math.sqrt(re * re + im * im);
      if (mag > best) { best = mag; bestK = k; }
    }
    if (bestK === 0 || best < 1e-9) return [0, 0];
    return [bestK * fs / T, 2 * best / T];
  }

  function extractFeatures(win, config) {
    const cfg = normalizeConfig(config);
    const { sig, palm, cx, cy } = windowSignals(win, cfg.fs);
    const out = [];
    for (const g of GROUP_ORDER) {
      if (!cfg.groups.includes(g)) continue;
      if (g === "freq") {
        const T = win.length;
        let pm = 0;
        for (let t = 0; t < T; t++) pm += palm[t];
        pm /= T;
        const fx = new Float64Array(T), fy = new Float64Array(T), fe = new Float64Array(T);
        for (let t = 0; t < T; t++) {
          fx[t] = cx[t] / pm;
          fy[t] = cy[t] / pm;
          fe[t] = ((((sig.ext_THUMB[t] + sig.ext_INDEX[t]) + sig.ext_MIDDLE[t]) + sig.ext_RING[t]) + sig.ext_PINKY[t]) / 5;
        }
        for (const s of [fx, fy, fe]) out.push(...peakFrequency(s, cfg.fs));
        continue;
      }
      for (const name of signalNames(g)) {
        for (const st of STAT_ORDER) if (cfg.stats.includes(st)) out.push(stat(st, sig[name]));
      }
    }
    return Float64Array.from(out);
  }

  // ---------------------------------------------------------------------------
  // モデル推論：ノートブックで書き出した model.json を読み込んで予測する
  //   対応：ロジスティック回帰 / 線形判別分析 / ナイーブベイズ / k近傍法 / SVM /
  //         決定木 / ランダムフォレスト / エクストラツリー / 勾配ブースティング / MLP
  // ---------------------------------------------------------------------------
  function softmax(z) {
    let m = -Infinity;
    for (const v of z) if (v > m) m = v;
    const e = z.map((v) => Math.exp(v - m));
    let s = 0;
    for (const v of e) s += v;
    return e.map((v) => v / s);
  }
  function sigmoid(z) { return 1 / (1 + Math.exp(-z)); }
  function argmax(a) {
    let bi = 0;
    for (let i = 1; i < a.length; i++) if (a[i] > a[bi]) bi = i;
    return bi;
  }
  function dot(a, b) {
    let s = 0;
    for (let i = 0; i < a.length; i++) s += a[i] * b[i];
    return s;
  }

  function treeLeaf(tree, x) {
    const L = tree.left, R = tree.right, F = tree.feature, TH = tree.threshold;
    let n = 0;
    // scikit-learn の木は入力を float32 にしてから比べるので、ここでもそうする
    while (L[n] !== -1) n = Math.fround(x[F[n]]) <= TH[n] ? L[n] : R[n];
    return n;
  }

  function applyStep(step, v) {
    switch (step.type) {
      case "select":
        return Float64Array.from(step.indices, (i) => v[i]);
      case "standard_scaler": {
        const out = new Float64Array(v.length);
        for (let i = 0; i < v.length; i++) {
          let a = v[i];
          if (step.mean) a -= step.mean[i];
          if (step.scale) a /= step.scale[i];
          out[i] = a;
        }
        return out;
      }
      case "minmax_scaler": {
        const out = new Float64Array(v.length);
        for (let i = 0; i < v.length; i++) out[i] = v[i] * step.scale[i] + step.min[i];
        return out;
      }
      case "pca": {
        const c = new Float64Array(v.length);
        for (let i = 0; i < v.length; i++) c[i] = v[i] - step.mean[i];
        const out = new Float64Array(step.components.length);
        for (let k = 0; k < step.components.length; k++) {
          out[k] = dot(c, step.components[k]);
          if (step.whiten) out[k] /= Math.sqrt(step.explained_variance[k]);
        }
        return out;
      }
      default:
        throw new Error("model.json の前処理に未対応のものがあります: " + step.type);
    }
  }

  class ModelRunner {
    constructor(json) {
      if (!json || json.format !== "handlab-model") {
        throw new Error("このファイルは、ノートブックで書き出した model.json ではないようです。");
      }
      this.json = json;
      this.classes = json.classes.map(String);
      this.config = normalizeConfig(json.config);
      this.featureNames = json.feature_names;
      this.steps = json.pipeline || [];
      this.model = json.model;
      this.type = json.model.type;
      const known = ["linear", "gaussian_nb", "knn", "svc", "trees", "gbdt", "mlp"];
      if (!known.includes(this.type)) throw new Error("未対応のモデルです: " + this.type);
      if (this.type === "svc") {
        // クラスごとのサポートベクトルの範囲
        const ns = this.model.n_support;
        this._svStart = [0];
        for (let i = 0; i < ns.length; i++) this._svStart.push(this._svStart[i] + ns[i]);
      }
    }

    // 学習時と認識時で特徴量の並びが同じか確かめる
    checkFeatureNames() {
      const mine = featureNames(this.config);
      const theirs = this.featureNames;
      if (mine.length !== theirs.length) {
        return { ok: false, message: `特徴量の数が違います（model.json: ${theirs.length}個、このアプリ: ${mine.length}個）` };
      }
      for (let i = 0; i < mine.length; i++) {
        if (mine[i] !== theirs[i]) {
          return { ok: false, message: `特徴量の並びが違います（${i + 1}番目: model.json「${theirs[i]}」、このアプリ「${mine[i]}」）` };
        }
      }
      return { ok: true, message: `特徴量 ${mine.length}個：一致` };
    }

    transform(x) {
      let v = Float64Array.from(x);
      for (const st of this.steps) v = applyStep(st, v);
      return v;
    }

    _kernel(a, b) {
      const m = this.model;
      if (m.kernel === "linear") return dot(a, b);
      if (m.kernel === "rbf") {
        let s = 0;
        for (let i = 0; i < a.length; i++) { const d = a[i] - b[i]; s += d * d; }
        return Math.exp(-m.gamma * s);
      }
      if (m.kernel === "poly") return Math.pow(m.gamma * dot(a, b) + m.coef0, m.degree);
      if (m.kernel === "sigmoid") return Math.tanh(m.gamma * dot(a, b) + m.coef0);
      throw new Error("未対応のカーネルです: " + m.kernel);
    }

    // 戻り値: { proba（各クラスの確率またはスコア）, index, label, kind: "proba"|"score", decision? }
    predict(x) {
      const v = this.transform(x);
      const m = this.model;
      const K = this.classes.length;
      let proba, index, decision = null, kind = "proba";

      switch (this.type) {
        case "linear": {
          const z = m.coef.map((w, k) => dot(w, v) + m.intercept[k]);
          if (m.mode === "binary") { const p1 = sigmoid(z[0]); proba = [1 - p1, p1]; }
          else if (m.mode === "ovr") { const s = z.map(sigmoid); const t = s.reduce((a, b) => a + b, 0); proba = s.map((a) => a / t); }
          else proba = softmax(z);
          break;
        }
        case "gaussian_nb": {
          const jll = m.theta.map((theta, k) => {
            let a = 0, b = 0;
            for (let i = 0; i < v.length; i++) {
              a += Math.log(2 * Math.PI * m.var[k][i]);
              const d = v[i] - theta[i];
              b += (d * d) / m.var[k][i];
            }
            return Math.log(m.class_prior[k]) - 0.5 * a - 0.5 * b;
          });
          proba = softmax(jll);
          break;
        }
        case "knn": {
          const d = m.X.map((row, i) => {
            let s = 0;
            for (let j = 0; j < v.length; j++) { const e = v[j] - row[j]; s += e * e; }
            return [Math.sqrt(s), i];
          });
          d.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
          const nb = d.slice(0, m.k);
          proba = new Array(K).fill(0);
          if (m.weights === "distance") {
            const zero = nb.filter((e) => e[0] === 0);
            const use = zero.length > 0 ? zero.map((e) => [1, e[1]]) : nb.map((e) => [1 / e[0], e[1]]);
            for (const [w, i] of use) proba[m.y[i]] += w;
          } else {
            for (const [, i] of nb) proba[m.y[i]] += 1;
          }
          const tot = proba.reduce((a, b) => a + b, 0);
          proba = proba.map((a) => a / tot);
          break;
        }
        case "svc": {
          // libsvm と同じ「1対1」の判定を全ペアで行う
          const kv = m.support_vectors.map((sv) => this._kernel(sv, v));
          const st = this._svStart;
          const dec = [];
          for (let i = 0; i < K; i++) {
            for (let j = i + 1; j < K; j++) {
              let s = 0;
              for (let p = st[i]; p < st[i + 1]; p++) s += m.dual_coef[j - 1][p] * kv[p];
              for (let p = st[j]; p < st[j + 1]; p++) s += m.dual_coef[i][p] * kv[p];
              dec.push(s + m.intercept[dec.length]);
            }
          }
          kind = "score";
          if (K === 2) {
            decision = [-dec[0]];                       // scikit-learn の decision_function と同じ向き
            index = dec[0] > 0 ? 0 : 1;
            proba = [sigmoid(dec[0]), sigmoid(-dec[0])];
          } else {
            // scikit-learn の _ovr_decision_function と同じ（票数 + 確信度）
            const votes = new Array(K).fill(0);
            const conf = new Array(K).fill(0);
            let p = 0;
            for (let i = 0; i < K; i++) {
              for (let j = i + 1; j < K; j++) {
                conf[i] += dec[p];
                conf[j] -= dec[p];
                if (dec[p] >= 0) votes[i] += 1; else votes[j] += 1;
                p++;
              }
            }
            decision = votes.map((vt, k) => vt + conf[k] / (3 * (Math.abs(conf[k]) + 1)));
            proba = softmax(decision);
          }
          break;
        }
        case "trees": {
          proba = new Array(K).fill(0);
          for (const tree of m.trees) {
            const val = tree.value[treeLeaf(tree, v)];
            for (let k = 0; k < K; k++) proba[k] += val[k];
          }
          proba = proba.map((a) => a / m.trees.length);
          break;
        }
        case "gbdt": {
          const raw = Float64Array.from(m.init);
          for (const stage of m.trees) {
            for (let k = 0; k < stage.length; k++) raw[k] += m.learning_rate * stage[k].value[treeLeaf(stage[k], v)];
          }
          decision = Array.from(raw);
          if (raw.length === 1) { const p1 = sigmoid(raw[0]); proba = [1 - p1, p1]; }
          else proba = softmax(Array.from(raw));
          break;
        }
        case "mlp": {
          let a = Array.from(v);
          const L = m.coefs.length;
          for (let l = 0; l < L; l++) {
            const W = m.coefs[l], b = m.intercepts[l];
            const nOut = b.length;
            const z = new Array(nOut);
            for (let o = 0; o < nOut; o++) {
              let s = 0;
              for (let i = 0; i < a.length; i++) s += a[i] * W[i][o];
              z[o] = s + b[o];
            }
            if (l < L - 1) {
              if (m.activation === "relu") a = z.map((t) => (t > 0 ? t : 0));
              else if (m.activation === "tanh") a = z.map(Math.tanh);
              else if (m.activation === "logistic") a = z.map(sigmoid);
              else a = z;
            } else a = z;
          }
          if (m.out_activation === "softmax") proba = softmax(a);
          else { const p1 = sigmoid(a[0]); proba = [1 - p1, p1]; }
          break;
        }
        default:
          throw new Error("未対応のモデルです: " + this.type);
      }
      if (index === undefined) index = argmax(proba);
      return { proba: proba, index: index, label: this.classes[index], kind: kind, decision: decision };
    }

    // model.json に入っている「答え合わせ用のデータ」で、Python と同じ結果になるか確かめる
    selfTest() {
      const st = this.json.selftest;
      if (!st || !st.X || st.X.length === 0) return { ok: true, message: "チェック用データなし" };
      let maxDiff = 0, predMismatch = 0;
      for (let r = 0; r < st.X.length; r++) {
        const res = this.predict(st.X[r]);
        if (st.proba) {
          for (let k = 0; k < res.proba.length; k++) maxDiff = Math.max(maxDiff, Math.abs(res.proba[k] - st.proba[r][k]));
        }
        if (st.decision && res.decision) {
          const ref = Array.isArray(st.decision[r]) ? st.decision[r] : [st.decision[r]];
          for (let k = 0; k < ref.length; k++) maxDiff = Math.max(maxDiff, Math.abs(res.decision[k] - ref[k]));
        }
        if (st.pred && String(st.pred[r]) !== res.label) {
          // 確率がほぼ同点のときは、どちらを選んでもよいので数えない
          const sorted = Array.from(res.proba).sort((a, b) => b - a);
          if (sorted.length < 2 || sorted[0] - sorted[1] > 1e-9) predMismatch++;
        }
      }
      const ok = maxDiff < 1e-6 && predMismatch === 0;
      return {
        ok: ok,
        maxDiff: maxDiff,
        predMismatch: predMismatch,
        message: ok
          ? `Python と同じ予測になりました（${st.X.length}件で確認）`
          : `Python と予測が一致しません（最大の差 ${maxDiff.toExponential(2)}、予測の不一致 ${predMismatch}件）`,
      };
    }
  }

  // ---------------------------------------------------------------------------
  // CSV（collect.html が書き出す形式）の読み込み
  // ---------------------------------------------------------------------------
  function parseCSV(text) {
    const lines = text.replace(/^﻿/, "").split(/\r?\n/).filter((l) => l.length > 0);
    const header = lines[0].split(",").map((h) => h.trim());
    const rows = new Array(lines.length - 1);
    for (let i = 1; i < lines.length; i++) rows[i - 1] = lines[i].split(",");
    return { header, rows };
  }

  return {
    LANDMARK_NAMES, PARENT, FINGER_TIPS, JOINTS, HAND_CONNECTIONS,
    GROUP_ORDER, STAT_ORDER, DEFAULT_CONFIG,
    normalizeConfig, windowLength, signalNames, featureNames,
    toCanonical, StreamPreprocessor, extractFeatures, windowSignals, peakFrequency,
    ModelRunner, parseCSV, softmax,
  };
}));
