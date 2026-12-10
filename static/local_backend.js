// Browser version of the FastAPI backend (main.py + ai_engine.py) for GitHub Pages.
// Same endpoints, same rules and the same trained models (exported by export_models.py).
// Data is saved in the browser (localStorage). When the app runs on the FastAPI server
// (localhost / 127.0.0.1) this file does nothing and the real API is used.
(function () {
  const ON_SERVER = ["localhost", "127.0.0.1"].includes(location.hostname);
  if (ON_SERVER) return;

  const M = window.DT_MODELS;
  const KEY = "dt_demo_db_v1";
  const clip = (x, lo, hi) => Math.max(lo, Math.min(hi, x));
  const round1 = (x) => Math.round(x * 10) / 10;
  const round2 = (x) => Math.round(x * 100) / 100;
  // like Python's f"{x:.1f}": an exact binary half goes to the even digit
  const fix1 = (x) => {
    const m = Math.abs(x).toPrecision(21).match(/\.(\d)(\d*)/);
    if (m && /^50*$/.test(m[2])) {
      const f = Math.floor(Math.abs(x) * 10);
      return (Math.sign(x) * (f % 2 === 0 ? f : f + 1) / 10).toFixed(1);
    }
    return x.toFixed(1);
  };
  const pad = (n) => String(n).padStart(2, "0");
  const fmt = (d) => `${d.getUTCFullYear()}-${pad(d.getUTCMonth() + 1)}-${pad(d.getUTCDate())} ${pad(d.getUTCHours())}:${pad(d.getUTCMinutes())}`;

  // ---------- storage ----------
  function seed() {
    const now = new Date().toISOString();
    return {
      next: { c: 3, w: 2, k: 1 },
      candidates: [
        { id: 1, pseudonym_id: "DT-A104", display_name: "Mariam", consent_granted: true, reaction_score: 74, motor_precision_score: 88, memory_score: 82, focus_score: 91, noise_tolerance_score: 52, light_tolerance_score: 78, created_at: now },
        { id: 2, pseudonym_id: "DT-B209", display_name: "Youssef", consent_granted: true, reaction_score: 81, motor_precision_score: 72, memory_score: 65, focus_score: 79, noise_tolerance_score: 84, light_tolerance_score: 80, created_at: now },
      ],
      workplaces: [
        { id: 1, company_name: "Cairo Fresh Market", role_type: "Shelf Stocking", noise_db: 76, light_lux: 550, physical_effort: "Medium", task_pace: "Moderate", instruction_mode: "Verbal", created_at: now },
      ],
      checkins: [],
    };
  }
  function load() {
    try { const d = JSON.parse(localStorage.getItem(KEY)); if (d && d.candidates) return d; } catch (e) {}
    const d = seed(); save(d); return d;
  }
  function save(d) { try { localStorage.setItem(KEY, JSON.stringify(d)); } catch (e) {} }

  // ---------- models ----------
  function gbrPredict(x) {
    let s = M.gbr.init;
    for (const t of M.gbr.trees) {
      let n = 0;
      while (t.l[n] !== -1) n = Math.fround(x[t.f[n]]) <= t.t[n] ? t.l[n] : t.r[n];
      s += M.gbr.lr * t.v[n];
    }
    return s;
  }

  function featureVector(c, w, adapted) {
    let noiseGap = Math.max(0, w.noise_db - (52.0 + c.noise_tolerance_score * 0.28));
    let lightGap = Math.max(0, w.light_lux - (420.0 + c.light_tolerance_score * 3.5));
    let pace = w.task_pace === "Fast" && c.reaction_score < 72 ? 1 : 0;
    let verbal = w.instruction_mode === "Verbal" && c.memory_score < 75 ? 1 : 0;
    if (adapted) { noiseGap *= 0.15; lightGap *= 0.2; pace = 0; verbal = 0; }
    return [c.motor_precision_score, c.focus_score, c.memory_score, c.reaction_score, noiseGap, lightGap, pace, verbal];
  }

  function predictMatchWithShap(c, w) {
    const xRaw = featureVector(c, w, false);
    const xAd = featureVector(c, w, true);
    const rawPred = gbrPredict(xRaw);
    const rawScore = clip(rawPred, 32, 99);
    const adapted = clip(gbrPredict(xAd), rawScore, 99);

    const labels = {
      motor_precision: "Fine-Motor Precision", focus: "Sustained Attention & Focus", memory: "Working Sequence Memory",
      reaction: "Response Speed", noise_gap: `Workspace Noise (${Math.round(w.noise_db)} dB vs Comfort)`,
      light_gap: `Lighting Glare (${Math.round(w.light_lux)} lx)`, pace_pressure: `Task Pace (${w.task_pace})`,
      verbal_load: `Instructions (${w.instruction_mode})`,
    };
    const breakdown = [], explanations = [];
    M.features.forEach((f, i) => {
      const x = xRaw.slice(); x[i] = M.baseline[i];
      const impact = round2(rawPred - gbrPredict(x));
      breakdown.push({ feature: labels[f], shap_impact: impact });
      if (impact >= 1.5) explanations.push(`+ [SHAP +${fix1(impact)}] ${labels[f]} boosts role compatibility.`);
      else if (impact <= -1.2) explanations.push(`- [SHAP ${fix1(impact)}] ${labels[f]} creates workplace friction.`);
    });
    breakdown.sort((a, b) => Math.abs(b.shap_impact) - Math.abs(a.shap_impact));
    if (!explanations.length) explanations.push("+ [SHAP Balanced] Candidate capabilities align steadily with role demands.");
    return [round1(rawScore), round1(adapted), explanations, breakdown.slice(0, 5)];
  }

  function retentionRisk(logs) {
    if (!logs.length) return [12.0, "Low Risk (New Placement)"];
    const emp = logs.map((l) => l.employee_emoji), mgr = logs.map((l) => l.manager_emoji);
    const mean = (a) => a.reduce((s, v) => s + v, 0) / a.length;
    let dip = 0;
    for (let i = logs.length - 1; i >= 0; i--) { if (Math.min(logs[i].employee_emoji, logs[i].manager_emoji) <= 2) dip++; else break; }
    const trend = emp.length >= 2 ? emp[emp.length - 1] - emp[0] : 0;
    const friction = logs.slice(-5).filter((l) => l.friction_tag && l.friction_tag !== "None").length;
    const x = [mean(emp.slice(-5)), mean(mgr.slice(-5)), dip, trend, friction];
    const z = M.retention.intercept + x.reduce((s, v, i) => s + v * M.retention.coef[i], 0);
    const pct = round1((1 / (1 + Math.exp(-z))) * 100);
    const label = pct >= 65 ? "High Resignation Risk" : pct >= 35 ? "Moderate Friction Risk" : "Stable Retention";
    return [pct, label];
  }

  // ---------- endpoints (same as main.py) ----------
  function playbookFor(c, w) {
    const p = [];
    if (w.noise_db > 68 && c.noise_tolerance_score < 70) p.push({ category: "Acoustic Adaptation", action: "Provide comfortable noise-canceling headphones or assign station away from high-traffic machinery." });
    if (w.light_lux > 650 && c.light_tolerance_score < 65) p.push({ category: "Lighting Adaptation", action: "Use warm/anti-glare task lighting or position workstation away from direct fluorescent glare." });
    if (w.task_pace === "Fast" && c.reaction_score < 72) p.push({ category: "Workflow Pacing", action: "Start with self-paced batch bins (10 items/batch) and 5-minute sensory reset breaks every 90 minutes." });
    if (w.instruction_mode === "Verbal" || c.memory_score < 75) p.push({ category: "Visual Micro-Steps", action: "Replace multi-step verbal instructions with laminated color-coded visual task cards (3 micro-steps per card)." });
    if (c.motor_precision_score < 68 && ["Packaging", "Sorting"].includes(w.role_type)) p.push({ category: "Ergonomic Jig / Guide", action: "Add physical alignment trays/guides on the packing table to reduce fine-motor strain." });
    if (!p.length) p.push({ category: "Standard Inclusive Onboarding", action: "Assign a consistent peer buddy for Week 1 and enable Daily 3-Emoji Check-ins." });
    return p;
  }

  function evaluate(c, w) {
    const [raw, adapted, explanations, shap] = predictMatchWithShap(c, w);
    return {
      candidate_id: c.id, pseudonym_id: c.pseudonym_id, candidate_label: `${c.display_name} (${c.pseudonym_id})`,
      workplace_id: w.id, company_name: w.company_name, role_type: w.role_type,
      model_used: "GradientBoostingRegressor + SHAP Attribution",
      compatibility_score: raw, projected_score_with_playbook: adapted,
      fit_summary: adapted >= 80 ? "High Durable Fit" : "Moderate Fit (Requires Playbook)",
      explanations, shap_features: shap, adaptation_playbook: playbookFor(c, w),
    };
  }

  function retentionStatus(db, cid, wid) {
    const logs = db.checkins.filter((l) => l.candidate_id === cid && l.workplace_id === wid).sort((a, b) => a.day_number - b.day_number);
    const [risk, label] = retentionRisk(logs);
    let dipAlert = false, action = null;
    if (logs.length >= 3) {
      const last = logs.slice(-3);
      if (last.every((l) => Math.min(l.employee_emoji, l.manager_emoji) <= 2)) {
        dipAlert = true;
        const tags = last.map((l) => l.friction_tag).filter((t) => t && t !== "None");
        const primary = tags.length ? tags[tags.length - 1] : "General Sensory/Task Friction";
        const fixes = {
          Noise: "Immediate Action: Issue noise-canceling headset & shift workstation 3m away from loud zone.",
          "Task Speed": "Immediate Action: Switch from timed quota to 10-unit visual batch tray & add 5-min reset break.",
          "Unclear Steps": "Immediate Action: Print 3-step visual photo guide at station & do 5-min buddy walkthrough.",
          Fatigue: "Immediate Action: Add anti-fatigue mat / seated stool option & rotate heavy lifting tasks.",
        };
        action = fixes[primary] || "Immediate Action: Hold 10-minute supportive check-in using visual cards & adjust shift micro-breaks.";
      }
    }
    return {
      total_days_logged: logs.length, retention_risk_pct: risk, retention_risk_label: label,
      model_used: "LogisticRegression + 3-Day Rule", three_day_dip_alert: dipAlert, recommended_intervention: action,
      history: logs.map((l) => ({ day: l.day_number, employee_emoji: l.employee_emoji, manager_emoji: l.manager_emoji, friction_tag: l.friction_tag })),
    };
  }

  function handle(method, url, body) {
    const db = load();
    const path = url.split("?")[0];
    let m;

    if (method === "POST" && path === "/api/assess") {
      if (!body.consent_granted) throw { status: 400, data: { detail: "Accessible audio-visual consent is required under Law No. 151 of 2020." } };
      const c = {
        id: db.next.c++,
        pseudonym_id: "DT-" + Math.random().toString(16).slice(2, 8).toUpperCase().padEnd(6, "0"),
        display_name: (body.display_name || "").trim() || "Candidate",
        consent_granted: true,
        reaction_score: round1(clip(115 - body.avg_reaction_ms / 14, 30, 100)),
        motor_precision_score: round1(clip((100 - body.avg_drag_offset_px * 1.1) * 0.6 + body.motor_completion_pct * 0.4, 30, 100)),
        memory_score: round1(clip(body.memory_sequence_pct, 30, 100)),
        focus_score: round1(clip(body.focus_accuracy_pct, 30, 100)),
        noise_tolerance_score: round1(clip(body.distraction_performance_ratio * 100, 25, 100)),
        light_tolerance_score: round1(clip(body.bright_visual_comfort * 100, 30, 100)),
        created_at: new Date().toISOString(),
      };
      db.candidates.push(c); save(db);
      const badges = [["Visual Focus", c.focus_score], ["Steady Precision", c.motor_precision_score], ["Sequence Memory", c.memory_score], ["Quick Response", c.reaction_score]]
        .filter(([, v]) => v >= 70).map(([b]) => b);
      return { message: "Capability Digital Twin created securely.", candidate_id: c.id, pseudonym_id: c.pseudonym_id, display_name: c.display_name, strengths_badges: badges.length ? badges : ["Dedicated Learner"] };
    }
    if (method === "GET" && path === "/api/candidates") {
      return db.candidates.slice().sort((a, b) => b.id - a.id).map((c) => ({ id: c.id, pseudonym_id: c.pseudonym_id, display_name: c.display_name, created_at: fmt(new Date(c.created_at)) }));
    }
    if (method === "POST" && path === "/api/workplaces") {
      const w = { id: db.next.w++, company_name: body.company_name, role_type: body.role_type, noise_db: +body.noise_db, light_lux: +body.light_lux, physical_effort: body.physical_effort, task_pace: body.task_pace, instruction_mode: body.instruction_mode, created_at: new Date().toISOString() };
      db.workplaces.push(w); save(db); return w;
    }
    if (method === "GET" && path === "/api/workplaces") return db.workplaces.slice().sort((a, b) => b.id - a.id);
    if (method === "GET" && (m = path.match(/^\/api\/match\/(\d+)$/))) {
      const w = db.workplaces.find((x) => x.id === +m[1]);
      if (!w) throw { status: 404, data: { detail: "Workplace not found" } };
      return db.candidates.map((c) => evaluate(c, w)).sort((a, b) => b.projected_score_with_playbook - a.projected_score_with_playbook);
    }
    if (method === "POST" && path === "/api/checkins") {
      const cid = +body.candidate_id, wid = +body.workplace_id;
      const prev = db.checkins.filter((l) => l.candidate_id === cid && l.workplace_id === wid);
      const day = prev.length ? Math.max(...prev.map((l) => l.day_number)) + 1 : 1;
      db.checkins.push({ id: db.next.k++, candidate_id: cid, workplace_id: wid, day_number: day, employee_emoji: +body.employee_emoji, manager_emoji: +body.manager_emoji, friction_tag: body.friction_tag ?? "None", created_at: new Date().toISOString() });
      save(db); return retentionStatus(db, cid, wid);
    }
    if (method === "GET" && (m = path.match(/^\/api\/checkins\/(\d+)\/(\d+)$/))) return retentionStatus(db, +m[1], +m[2]);
    throw { status: 404, data: { detail: "Not Found" } };
  }

  // expose for testing
  window.DT_LOCAL = { handle, predictMatchWithShap, retentionRisk, reset: () => save(seed()) };

  // route the app's $http calls to /api/* through this file
  if (window.angular) {
    angular.module("DigitalTwinApp").config(["$provide", function ($provide) {
      $provide.decorator("$http", ["$delegate", "$q", function ($delegate, $q) {
        function local(method, url, data) {
          try { return $q.resolve({ data: JSON.parse(JSON.stringify(handle(method, url, data || {}))), status: 200 }); }
          catch (e) { return $q.reject(e && e.status ? e : { status: 500, data: { detail: String(e) } }); }
        }
        const wrapped = function (cfg) {
          return cfg && typeof cfg.url === "string" && cfg.url.startsWith("/api/") ? local((cfg.method || "GET").toUpperCase(), cfg.url, cfg.data) : $delegate(cfg);
        };
        Object.keys($delegate).forEach((k) => (wrapped[k] = $delegate[k]));
        wrapped.get = (url, cfg) => (url.startsWith("/api/") ? local("GET", url) : $delegate.get(url, cfg));
        wrapped.post = (url, data, cfg) => (url.startsWith("/api/") ? local("POST", url, data) : $delegate.post(url, data, cfg));
        return wrapped;
      }]);
    }]);
  }
})();
