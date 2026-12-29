// The recording page. Everything stays on this laptop: it only talks to the small server that opened it.
"use strict";
const $ = (id) => document.getElementById(id);
const CLICK = [1760, 2637]; // the same tones as CLICK_HZ in hearing.py
const DISTANCE = { close: "Close, about 15 cm", medium: "Medium, about 40 cm", far: "Far, about 1 m" };
const KIND = { practice: "2-minute test (not used for anything)", training: "Training", choosing: "Choosing between models (a different day)", test: "Test" };
const STEPS = [["player", "Player"], ["setup", "Set up"], ["sound", "Sound check"], ["timing", "Timing check"], ["record", "Record"]];
const LABEL = { maj: "major", m: "minor", slash: "slash" };
const S = { step: "player", state: null, player: null, kind: null, details: null, mic: "", soundOk: false, delay: null, plan: null, take: null, again: 0, busy: false, done: 0, note: "" };

// --- small helpers ---
function el(tag, attrs = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === false || v == null) continue;
    if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else if (k === "class") e.className = v;
    else if (k in e && k !== "list") e[k] = v;
    else e.setAttribute(k, v);
  }
  e.append(...kids.flat().filter((k) => k != null && k !== false));
  return e;
}
async function ask(name, data = {}) {
  let r;
  try {
    r = await fetch(`/api/${name}`, { method: "POST", headers: { "X-Recorder": "1" }, body: data instanceof Uint8Array ? data : JSON.stringify(data) });
  } catch {
    throw new Error("The recorder has stopped. Open start.bat again, then reload this page.");
  }
  const out = await r.json();
  if (!r.ok) throw new Error(out.problem || "The recorder refused that. Reload the page.");
  return out;
}
const say = (text, how = "") => el("p", { class: `say ${how}`, role: how ? "alert" : "status" }, text);
const field = (text, input, help) => el("label", {}, el("span", {}, text), input, help && el("small", {}, help));
const me = () => S.state.players.find((p) => p.id === S.player);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
/** Runs an action from a button: one at a time, and shows what went wrong. */
async function act(fn) {
  if (S.busy) return;
  S.busy = true;
  document.querySelector("#problem")?.remove();
  try { await fn(); } catch (e) {
    const box = say(e.message, "bad");
    box.id = "problem";
    $("main").prepend(box);
    box.scrollIntoView({ block: "nearest" });
  } finally { S.busy = false; }
}
const button = (text, fn, cls = "") => el("button", { type: "button", class: cls, onclick: () => act(fn) }, text);

// --- microphone and click: both on the same clock ---
const A = { ctx: null, stream: null, node: null, got: null, settings: null };
function closeMic() {
  A.stream?.getTracks().forEach((t) => t.stop());
  A.ctx?.close();
  A.ctx = A.stream = A.node = null;
  S.soundOk = false;
  S.delay = null;
}
async function openMic() {
  if (A.ctx && A.stream?.active) return A.ctx.resume();
  closeMic();
  try {
    A.stream = await navigator.mediaDevices.getUserMedia({ audio: { ...(S.mic ? { deviceId: { exact: S.mic } } : {}), echoCancellation: false, noiseSuppression: false, autoGainControl: false, channelCount: { ideal: 1 } } });
  } catch (e) {
    throw new Error(e.name === "NotAllowedError" ? "The browser may not use the mic. Click the icon left of the address, allow the microphone and try again." : "No mic was found. Plug it in and try again.");
  }
  const track = A.stream.getAudioTracks()[0], s = track.getSettings();
  A.settings = { mic: track.label, echoCancellation: s.echoCancellation ?? null, noiseSuppression: s.noiseSuppression ?? null, autoGainControl: s.autoGainControl ?? null };
  track.onended = () => { closeMic(); if (S.step !== "player" && S.step !== "setup") { S.note = "The mic was unplugged. Plug it in and check the sound again."; go("sound"); } };
  A.ctx = new AudioContext({ latencyHint: "interactive" });
  await A.ctx.audioWorklet.addModule("/worklet.js");
  A.node = new AudioWorkletNode(A.ctx, "tap", { numberOfInputs: 1, numberOfOutputs: 1 });
  A.node.port.onmessage = ({ data }) => {
    A.got?.push(data);
    const bar = document.querySelector(".meter i");
    if (bar) { let m = 0; for (const v of data.data) m = Math.max(m, Math.abs(v)); bar.style.width = `${Math.max(0, 100 + (20 * Math.log10(m + 1e-6) * 100) / 60)}%`; bar.style.background = m > 0.98 ? "var(--rec)" : ""; }
  };
  const mute = A.ctx.createGain();
  mute.gain.value = 0;
  A.ctx.createMediaStreamSource(A.stream).connect(A.node).connect(mute).connect(A.ctx.destination);
  // After 30 seconds without any sound to play, Chrome puts the sound clock on a rough timer that loses up to a third of the recording.
  // A constant far too small to hear or to move a speaker (-100 dB) keeps the real clock running.
  const awake = A.ctx.createConstantSource();
  awake.offset.value = 1e-5;
  awake.connect(A.ctx.destination);
  awake.start();
  await A.ctx.resume();
}
/** What the browser still does to the sound although it was told not to. */
function touched() {
  const names = { echoCancellation: "echo cancelling", noiseSuppression: "noise reduction", autoGainControl: "auto volume" };
  const on = Object.keys(names).filter((k) => A.settings?.[k] === true), unknown = Object.keys(names).filter((k) => A.settings?.[k] == null);
  if (on.length) return `The browser did not turn off ${on.map((k) => names[k]).join(" and ")}. Use Chrome or Edge, or another mic.`;
  if (unknown.length) return `The browser doesn't say whether ${unknown.map((k) => names[k]).join(" and ")} is off. Use Chrome or Edge.`;
  return "";
}
function click(ctx, t, hz) {
  const n = Math.round(ctx.sampleRate * 0.03), b = ctx.createBuffer(1, n, ctx.sampleRate), d = b.getChannelData(0);
  for (let i = 0; i < n; i++) d[i] = 0.6 * Math.sin((2 * Math.PI * hz * i) / ctx.sampleRate) * (0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (n - 1)));
  const s = ctx.createBufferSource();
  s.buffer = b;
  s.connect(ctx.destination);
  s.start(t);
  return s;
}
let stopNow = null;
/** Plays clicks [seconds, tone, beat] and records until `seconds`. Returns null when it was stopped. */
async function run(clicks, seconds, onTime) {
  await openMic();
  const ctx = A.ctx, sr = ctx.sampleRate, begin = Math.ceil((ctx.currentTime + 0.25) * sr);
  A.got = [];
  const sounds = clicks.map(([t, hz]) => click(ctx, begin / sr + t, hz));
  let stopped = false, lost = 0;
  const wall = performance.now() / 1000 - ctx.currentTime;
  stopNow = () => { stopped = true; };
  await new Promise((done) => {
    const frame = () => {
      const heard = ctx.currentTime - (ctx.outputLatency || 0) - begin / sr;
      onTime?.(heard);
    };
    const timer = setInterval(() => {
      frame();
      lost = Math.max(lost, performance.now() / 1000 - ctx.currentTime - wall); // the sound clock stood still while time went on
      if (stopped || ctx.state === "closed" || ctx.currentTime - begin / sr > seconds + 0.15) { clearInterval(timer); done(); }
    }, 16);
  });
  stopNow = null;
  const blocks = A.got;
  A.got = null;
  sounds.forEach((s) => { try { s.stop(); } catch { /* already over */ } });
  if (stopped || ctx.state === "closed") return null;
  const y = new Int16Array(Math.floor(seconds * sr));
  let expect = null;
  for (const { frame, data } of blocks) {
    if (expect !== null) lost += Math.max(0, frame - expect) / sr;
    expect = frame + data.length;
    for (let i = Math.max(0, begin - frame); i < data.length; i++) {
      const at = frame + i - begin;
      if (at >= y.length) break;
      y[at] = Math.round(Math.max(-1, Math.min(1, data[i])) * 32767);
    }
  }
  return { y, rate: sr, clicks, lost };
}
function pack(info, y) {
  const head = new TextEncoder().encode(JSON.stringify(info)), out = new Uint8Array(4 + head.length + y.byteLength);
  new DataView(out.buffer).setUint32(0, head.length, true);
  out.set(head, 4);
  out.set(new Uint8Array(y.buffer), 4 + head.length);
  return out;
}

// --- drawing ---
function fingers(chord) {
  const f = chord.frets, down = f.filter((v) => v), top = Math.max(...down) <= 4 ? 1 : Math.min(...down), rows = Math.max(4, Math.max(...down) - top + 1);
  const x = (i) => 30 + i * 20, y = (fret) => 24 + (fret - top + 0.5) * 24;
  const low = Math.min(...down), on = f.flatMap((v, i) => (v === low ? [i] : [])), barre = on.length > 1 && on.at(-1) - on[0] >= 3 && !f.slice(on[0], on.at(-1) + 1).includes(0);
  let out = "";
  for (let r = 0; r <= rows; r++) out += `<path d="M30 ${24 + r * 24}H130" stroke="var(--wire)" stroke-width="${r === 0 && top === 1 ? 5 : 1.5}"/>`;
  for (let i = 0; i < 6; i++) out += `<path d="M${x(i)} 24V${24 + rows * 24}" stroke="#d8c9ba" stroke-width="${2.2 - i * 0.25}"/>`;
  if (top > 1) out += `<text x="20" y="${y(top) + 5}" text-anchor="end" font-size="14" fill="currentColor">${top}</text>`;
  if (barre) out += `<path d="M${x(on[0])} ${y(low)}H${x(on.at(-1))}" stroke="var(--pearl)" stroke-width="15" stroke-linecap="round" opacity=".55"/>`;
  f.forEach((v, i) => {
    const key = chord.names_it.includes(i);
    if (v) out += `<circle cx="${x(i)}" cy="${y(v)}" r="8" fill="${key ? "var(--brass)" : "var(--pearl)"}"/>`;
    else out += v === 0 ? `<circle cx="${x(i)}" cy="12" r="5" fill="${key ? "var(--brass)" : "none"}" stroke="${key ? "var(--brass)" : "currentColor"}" stroke-width="1.5"/>` : `<path d="M${x(i) - 4} 8l8 8m0-8l-8 8" stroke="currentColor" stroke-width="1.5"/>`;
  });
  const words = f.map((v) => (v == null ? "x" : v)).join(" ");
  return `<svg viewBox="0 0 160 ${30 + rows * 24}" role="img" aria-label="Frets from the lowest string: ${words}">${out}</svg>`;
}
const drawing = (chord) => { const d = el("div"); d.innerHTML = fingers(chord); return d; };
const eighths = (rhythm, cls) => el("div", { class: cls, role: "img", "aria-label": `Play on ${rhythm.map((r) => (r % 1 ? `${Math.floor(r) + 1} and` : r + 1)).join(", ")}` },
  Array.from({ length: 8 }, (_, i) => el("span", { class: rhythm.includes(i / 2) ? "hit" : "" }, i % 2 ? "and" : String(i / 2 + 1))));

// --- steps ---
const ready = { player: () => true, setup: () => S.player, sound: () => S.details, timing: () => S.details && S.soundOk, record: () => S.details && S.soundOk && S.delay !== null };
function go(step) {
  S.step = step;
  draw();
  $("main").focus({ preventScroll: true });
  scrollTo(0, 0);
}
function draw() {
  $("nav").replaceChildren(...STEPS.map(([id, name]) => el("button", { type: "button", disabled: !ready[id](), ...(S.step === id ? { "aria-current": "step" } : {}), onclick: () => !S.busy && go(id) }, name)));
  $("layout").classList.remove("stage");
  const note = S.note ? [say(S.note, "warn")] : [];
  S.note = "";
  $("main").replaceChildren(...note, ...SCREENS[S.step]().flat().filter(Boolean));
  drawAside();
}
async function refresh() { S.state = await ask("state"); }

const SCREENS = {
  player() {
    const open = S.state.players.filter((p) => !p.withdrawn);
    return [
      el("h2", {}, "Who is playing?"),
      open.length ? open.map((p) => el("div", { class: "row" }, button(p.name, async () => { choose(p.id); go("setup"); }, S.player === p.id ? "main" : ""),
        el("span", { class: "soft" }, p.role === "test" ? `Testing only: ${p.minutes.test} of ${S.state.goal.test} minutes` : `Training: ${p.minutes.training} of ${S.state.goal.training} minutes. Choosing: ${p.minutes.choosing} of ${S.state.goal.choosing}.`))) : el("p", {}, "Each player fills in a permission form once, before the first recording."),
      el("div", { class: "row" }, button(open.length ? "Add a player" : "Fill in the form", async () => { S.step = "consent"; $("main").replaceChildren(...consent()); }, open.length ? "" : "main")),
      open.length ? el("p", { class: "soft" }, `Recordings: ${S.state.folder}`) : null,
    ];
  },
  setup() {
    const p = me(), d = S.details || JSON.parse(localStorage.getItem(`details-${S.player}`) || "{}"), used = p.details;
    const kind = el("select", { id: "kind" }, p.kinds.map((k) => el("option", { value: k, selected: k === (S.kind || "practice") }, KIND[k])));
    const guitar = el("input", { type: "text", id: "guitar", value: d.guitar || "", maxLength: 60, placeholder: "Yamaha F310" });
    const strings = el("input", { type: "text", id: "strings", value: d.strings || "", maxLength: 40, placeholder: "Steel, two months old" });
    const room = el("input", { type: "text", id: "room", value: d.room || "", maxLength: 60, placeholder: "Bedroom, fan off" });
    const distance = el("select", { id: "distance" }, Object.entries(DISTANCE).map(([k, v]) => el("option", { value: k, selected: k === d.distance }, `${v}${used.distance[k] ? ` (${Math.round(used.distance[k] / 60)} min so far)` : ""}`)));
    const mics = el("select", { id: "mic" }, el("option", { value: "" }, "The usual mic"));
    navigator.mediaDevices?.enumerateDevices().then((all) => all.filter((m) => m.kind === "audioinput" && m.deviceId && m.label && !["default", "communications"].includes(m.deviceId)).forEach((m) => mics.append(el("option", { value: m.deviceId, selected: m.deviceId === S.mic }, m.label))));
    const tuned = el("input", { type: "checkbox", id: "tuned" });
    const days = Object.keys(used.date).length;
    return [
      el("h2", {}, `Set up for ${p.name}`),
      days ? el("p", {}, `Recorded on ${days} ${days === 1 ? "day" : "different days"} so far. Change something each time: another distance, another guitar, another day.`) : null,
      field("What is this recording for?", kind), field("Guitar", guitar), field("Strings", strings, "You can leave this empty."), field("Mic", mics, "Names appear once the browser may use the mic."), field("How far is the mic from the guitar?", distance), field("Room", room, "You can leave this empty."),
      el("label", { class: "tick" }, tuned, "Tuned to standard tuning just now, no capo"),
      el("p", { class: "soft" }, "Use wired headphones. In Windows sound settings, open your mic and turn “Audio enhancements” off: the browser can't switch those off for you."),
      button("Save and check the sound", async () => {
        const details = { guitar: guitar.value, strings: strings.value, room: room.value, distance: distance.value, tuned: tuned.checked };
        S.details = (await ask("setup", { player: S.player, kind: kind.value, details })).details;
        localStorage.setItem(`details-${S.player}`, JSON.stringify({ ...S.details, tuned: false }));
        if (S.kind !== kind.value) S.done = 0;
        if (S.mic !== mics.value) closeMic();
        S.kind = kind.value; S.mic = mics.value; S.plan = S.take = null; S.soundOk = false;
        go("sound");
      }, "main"),
    ];
  },
  sound() {
    const out = el("div", { id: "result" }), what = el("p", { class: "big", id: "what", style: "font-size:26px;min-height:32px", role: "status" });
    return [el("h2", {}, "Is the sound good?"), el("p", {}, "Two seconds of silence, then strum as loud as you will play, for five seconds."), what, el("div", { class: "meter" }, el("i")), out,
      el("div", { class: "row" }, button("Check the sound", async () => {
        out.replaceChildren();
        const r = await run([], 7, (t) => { what.textContent = t < 0 ? "" : t < 2 ? "Stay quiet" : t < 7 ? "Strum now" : ""; });
        what.textContent = "";
        if (!r) return;
        const level = await ask("level", pack({ rate: r.rate, quiet: 2 }, r.y)), browser = touched(), bad = [...level.warnings, ...(browser ? [browser] : [])];
        S.soundOk = true;
        out.replaceChildren(...(bad.length ? bad.map((w) => say(w, "warn")) : [say("The sound is good. Echo cancelling, noise reduction and auto volume are off.")]), el("p", { class: "soft" }, `Mic: ${A.settings.mic || "unknown"}. Playing ${level.loud_db} dB, room ${level.noise_db} dB.`),
          el("div", { class: "row" }, button(bad.length ? "Go on anyway" : "Go to the timing check", async () => go("timing"), bad.length ? "" : "main")));
        $("nav").children[3].disabled = false;
      }, "main"))];
  },
  timing() {
    const out = el("div", { id: "result" });
    return [el("h2", {}, "How late does the click arrive?"), el("p", {}, "Sound takes a moment to go out to the headphones and come back in through the mic. This measures it, so that your strums are compared with the click you heard."),
      el("p", {}, "Hold one side of the headphones right against the mic and press the button. Eight clicks follow."), out,
      el("div", { class: "row" }, button("Play the clicks", async () => {
        out.replaceChildren(say("Listening. Keep the headphones on the mic."));
        const r = await run(Array.from({ length: 8 }, (_, i) => [0.5 + i * 0.7, CLICK[0], i]), 6.6);
        if (!r) return;
        const d = await ask("timing", pack({ rate: r.rate, clicks: r.clicks }, r.y));
        if (!d.ok) return out.replaceChildren(say(d.why, "bad"));
        S.delay = d.delay_ms;
        $("nav").children[4].disabled = false;
        out.replaceChildren(d.warning ? say(d.warning, "warn") : say(`Measured: ${Math.round(d.delay_ms)} ms. Put the headphones on now.`), el("div", { class: "row" }, button("Start recording chords", async () => { await load(); go("record"); }, d.warning ? "" : "main")));
      }, "main"))];
  },
  record() {
    if (S.take) return review();
    if (S.delay === null) { S.step = "timing"; return [say("Do the timing check again: a sound device changed.", "warn"), ...SCREENS.timing()]; }
    if (!S.plan) return [el("h2", {}, "Record"), button("Show a pattern", async () => { await load(); draw(); }, "main")];
    const p = S.plan, half = p.chords.slice(0, p.chords.length / 2), shapes = [...new Map(half.map((c) => [c.id, c])).values()];
    const finger = p.style === "fingerstyle";
    return [
      el("h2", {}, "Get these chords ready"),
      el("div", { class: "facts" }, ...[["How", p.style_text], ["Tempo", `${p.bpm} beats a minute`], ["Where on the neck", { open: "Open chords", low: "Low, around frets 1 to 8", high: "High, around frets 5 to 14" }[p.position]], ["Length", `${Math.round((p.chords.length * 240) / p.bpm)} seconds`]].map(([a, b]) => el("div", {}, el("small", {}, a), el("strong", {}, b)))),
      el("p", { class: "order" }, `One bar each, twice through: ${half.map((c) => c.label).join(",  ")}`),
      eighths(p.rhythm, "rhythm"),
      el("p", {}, finger ? "Start each bar with the lowest string on beat 1, then the others in any order. Let every gold note ring in every bar: it is what makes the chord's name." : "Let the gold notes ring: they make the chord's name. Without them it is a different chord."),
      el("p", { class: "soft" }, "In the drawings the thickest string is on the left."),
      el("div", { class: "shapes" }, shapes.map((c) => el("div", { class: "shape" }, el("div", { class: "chordname" }, c.label), drawing(c), button("Can't play it", async () => { await ask("skip", { player: S.player, chord: c }); await load(); await refresh(); draw(); }, "link")))),
      el("div", { class: "row" }, button("Record", () => perform(true), "rec"), button("Try it first, no recording", () => perform(false)), button("Another pattern", async () => { S.again++; await load(); draw(); })),
      el("small", {}, "Space starts the recording. Esc stops it."),
    ];
  },
};
function choose(id) {
  if (S.player !== id) { S.kind = S.details = S.plan = S.take = null; S.done = 0; closeMic(); }
  S.player = id;
}
async function load() { S.take = null; S.plan = await ask("next", { player: S.player, kind: S.kind, again: S.again }); }

function consent() {
  const v = { role: el("fieldset", {}, el("legend", {}, "What are this player's recordings for?"), ["training", "test"].map((r) => el("label", { class: "choice" }, el("input", { type: "radio", name: "role", value: r }), r === "test" ? "Testing only. They will never be used for training." : "Training Wavo"))) };
  const box = (id, value = "") => el("input", { type: "text", id, value, maxLength: 120, autocomplete: "off" });
  const name = box("name"), contact = box("contact"), project = box("project", S.state.project_contact), parent = box("parent"), parentContact = box("parentContact");
  const tick = (id, text) => el("label", { class: "tick" }, el("input", { type: "checkbox", id }), text);
  const child = el("div", { hidden: true }, field("Parent or guardian's name", parent), field("Parent's phone or email", parentContact), tick("parentAgrees", "I am the parent or guardian. I have read this and I agree."));
  const age = el("fieldset", {}, el("legend", {}, "Is the player 18 or older?"), ["Yes", "No"].map((a) => el("label", { class: "choice" }, el("input", { type: "radio", name: "adult", value: a, onchange: () => { child.hidden = a === "Yes"; } }), a)));
  return [el("h2", {}, "Permission to record"), el("p", { class: "soft" }, "This wording is a draft and not legal advice. Have it checked before the recordings go into a paid app."), v.role,
    field("Player's full name", name), field("Player's phone or email", contact), field("Who to contact to have recordings deleted", project, "Name and phone or email of the person in charge of the recordings."), age, child,
    el("div", { class: "agree" }, el("ul", {}, S.state.consent.map((t) => el("li", {}, t)))), el("p", {}, `Date: ${S.state.today}`),
    tick("agrees", "I have read this and I agree that my playing is recorded for this."), tick("paid", "Wilsify AI may use my recordings in an app that people pay for."),
    el("div", { class: "row" }, button("Save the form", async () => {
      const pick = (n) => document.querySelector(`input[name=${n}]:checked`)?.value, on = (i) => $(i).checked;
      const r = await ask("consent", { role: pick("role"), name: name.value, player_contact: contact.value, project_contact: project.value, adult: { Yes: true, No: false }[pick("adult")], parent: parent.value, parent_contact: parentContact.value, parent_agrees: on("parentAgrees"), agrees: on("agrees"), paid_app: on("paid") });
      await refresh();
      choose(r.player);
      go("setup");
    }, "main"), button("Cancel", async () => go("player")))];
}

async function perform(keep) {
  const p = S.plan, beat = 60 / p.bpm, lead = 0.5, clicks = [];
  for (let b = -p.beats; b < p.chords.length * p.beats; b++) clicks.push([lead + (b + p.beats) * beat, b % p.beats === 0 ? CLICK[0] : CLICK[1], b]);
  const start = lead + p.beats * beat, length = p.chords.length * p.beats * beat;
  $("layout").classList.add("stage");
  const now = el("div"), next = el("div", { class: "next" }), beats = eighths(p.rhythm, "beats"), line = el("i");
  $("main").replaceChildren(el("div", { class: "live", id: "live" }, now, next, beats, el("div", { class: "bar" }, line)), el("div", { class: "row" }, el("button", { type: "button", onclick: () => stopNow?.() }, "Stop (Esc)"), el("span", { class: "soft" }, keep ? `Recording. ${p.style_text}. Let the last chord ring.` : "Not recording.")));
  let bar = null, wake = null;
  try { wake = await navigator.wakeLock?.request("screen"); } catch { /* the screen may dim */ }
  const show = (i, count) => {
    const c = p.chords[Math.max(0, i)], n = p.chords[i + 1];
    now.replaceChildren(el("div", { class: "cap" }, i < 0 ? `Starts in ${count}` : "Now"), el("div", { class: "chordname", id: "now" }, c.label), drawing(c));
    next.replaceChildren(...(n && i >= 0 ? [el("div", { class: "cap" }, "Next"), el("div", { class: "chordname" }, n.label), drawing(n)] : i < 0 && p.chords[1] ? [el("div", { class: "cap" }, "Then"), el("div", { class: "chordname" }, p.chords[1].label), drawing(p.chords[1])] : [el("div", { class: "cap" }, "Last chord")]));
  };
  show(-1, p.beats);
  let r;
  try {
    r = await run(clicks, start + length + 1.0, (t) => {
      const b = (t - start) / beat, i = Math.min(p.chords.length - 1, Math.floor(b / p.beats)), key = b < 0 ? `c${Math.ceil(-b)}` : i;
      if (key !== bar) { bar = key; b < 0 ? show(-1, Math.min(p.beats, Math.ceil(-b))) : show(i); }
      const e = Math.floor((((b % p.beats) + p.beats) % p.beats) * 2);
      [...beats.children].forEach((s, k) => s.classList.toggle("now", k === e && b > -p.beats && b < p.chords.length * p.beats));
      line.style.width = `${Math.max(0, Math.min(1, (t - start) / length)) * 100}%`;
    });
  } finally { wake?.release(); $("layout").classList.remove("stage"); }
  if (!r || !keep) { if (keep) S.note = "Stopped. Nothing was saved."; return draw(); }
  $("main").replaceChildren(el("h2", {}, "Saving and listening"));
  const info = { rate: r.rate, player: S.player, kind: S.kind, plan: p, clicks: r.clicks, lost: r.lost, delay_ms: S.delay, details: S.details, browser_sound: A.settings, browser: navigator.userAgent };
  const body = pack(info, r.y);
  await deliver(body);
}
/** A take is never lost because saving failed: it can be sent again. */
async function deliver(body) {
  try {
    S.take = await ask("take", body);
    if (S.take.used) S.done += S.take.seconds - S.take.count_in_end;
    await refresh();
    draw();
  } catch (e) {
    $("main").replaceChildren(el("h2", {}, "Not saved yet"), say(e.message, "bad"), el("div", { class: "row" }, button("Try to save it again", () => deliver(body), "main"), button("Throw it away", async () => draw())));
  }
}

function review() {
  const t = S.take, off = t.chords.filter((c) => c.flag), others = t.chords.flatMap((c) => c.strums.slice(1)).filter((s) => s.flag);
  const player = el("audio", { controls: true, src: `/audio/${t.id}`, preload: "auto" });
  const tiles = t.chords.map((c, i) => {
    const note = c.flag === "no strum found" ? "no strum" : c.flag ? `${Math.abs(c.off_ms)} ms ${c.flag}` : "";
    const b = el("button", { type: "button", onclick: () => act(async () => {
      const wrong = new Set(t.chords.flatMap((x, k) => (x.wrong ? [k] : [])));
      wrong.has(i) ? wrong.delete(i) : wrong.add(i);
      S.take = await ask("change", { id: t.id, wrong: [...wrong] });
      t.chords = S.take.chords;
      paint();
      await refresh();
      drawAside();
    }) }, el("b", {}, c.label), el("small", {}));
    b.note = note;
    return b;
  });
  const paint = () => tiles.forEach((b, i) => { const c = t.chords[i]; b.className = c.wrong ? "wrong" : c.flag ? "flag" : ""; b.setAttribute("aria-pressed", c.wrong); b.lastChild.textContent = c.wrong ? "played wrong" : b.note || "on time"; });
  paint();
  player.ontimeupdate = () => t.chords.forEach((c, i) => tiles[i].classList.toggle("now", !player.paused && player.currentTime >= c.start && player.currentTime < c.end));
  const finished = S.kind === "practice" && S.done >= 110;
  return [
    el("h2", {}, finished ? "Your 2-minute test is done" : t.used ? "Saved. How was it?" : "This take doesn't count"),
    ...t.level.warnings.map((w) => say(w, "warn")),
    off.length ? say(`${off.length} of ${t.chords.length} chords started more than 150 ms off the click, or were not found. Listen to the yellow ones.`, "warn") : say(`All ${t.chords.length} chords started close to the click.`),
    others.length ? el("p", { class: "soft" }, `${others.length} later strums inside the chords were off too. That is fine: only the start of a chord sets its time.`) : null,
    player, el("p", {}, "Tap a chord that you played wrong. Tap it again to undo."), el("div", { class: "played" }, tiles),
    el("div", { class: "row" },
      button(finished ? "Finish" : t.used ? "Keep it, next pattern" : "Next pattern", async () => { S.again = 0; if (finished) { S.done = 0; S.plan = S.take = null; S.note = `The test recordings are in ${S.state.folder}\\practice.`; go("setup"); } else { await load(); draw(); } }, t.used ? "main" : ""),
      button("Redo it", async () => { await ask("change", { id: t.id, used: false }); if (t.used) S.done -= t.seconds - t.count_in_end; S.take = null; await refresh(); draw(); }, t.used ? "" : "main")),
    el("small", {}, `Saved as ${t.id}.wav, with the chord times next to it.`),
  ];
}

// --- what is recorded so far ---
function drawAside() {
  const p = S.player && me(), out = [];
  if (p) {
    const total = Object.values(p.seconds).reduce((a, b) => a + b, 0), biggest = 0.3;
    out.push(el("section", {}, el("h3", {}, p.role === "test" ? `${p.minutes.test} of ${S.state.goal.test} test minutes` : `${p.minutes.training} of ${S.state.goal.training} training minutes`),
      p.role === "test" ? null : el("p", {}, `${p.minutes.choosing} of ${S.state.goal.choosing} minutes for choosing`),
      el("div", { class: "mix" }, Object.entries(S.state.share).flatMap(([k, want]) => { const have = total ? (p.seconds[k] || 0) / total : 0; const track = el("div", { title: `wanted ${Math.round(want * 1000) / 10}%` }, el("i", { style: `width:${Math.min(1, have / biggest) * 100}%` }), el("b", { style: `left:${(want / biggest) * 100}%` })); return [el("span", {}, LABEL[k] || k), track, el("span", {}, `${Math.round(have * 100)}%`)]; })),
      el("small", {}, "The dark mark is the share we want.")));
    const spread = Object.entries(p.details.style);
    if (spread.length) out.push(el("section", {}, el("h3", {}, "Variety"), el("ul", {}, [...spread.map(([k, v]) => [S.state.styles[k], v]), ...Object.entries(p.details.distance).map(([k, v]) => [`Mic ${k}`, v]), ...Object.entries(p.details.guitar)].map(([a, b]) => el("li", {}, el("span", {}, a), el("span", {}, `${(b / 60).toFixed(1)} min`))))));
    out.push(el("section", {}, el("h3", {}, "Skipped shapes"), p.skipped.length ? el("ul", {}, p.skipped.map((c) => el("li", {}, el("span", {}, `${c.label} `, el("small", {}, c.frets.map((f) => f ?? "x").join(" "))), button("Bring back", async () => { await ask("skip", { player: S.player, chord: c, back: true }); await refresh(); drawAside(); }, "link")))) : el("p", { class: "soft" }, "None. A skipped shape is made up for with the same chord type somewhere else.")));
  }
  if (S.state.players.length) {
    const list = el("select", { id: "drive", "aria-label": "Drive to copy to" }), result = el("div", { id: "backup" });
    const look = async () => { const { drives } = await ask("drives"); list.replaceChildren(...(drives.length ? drives.map((d) => el("option", { value: d.path }, `${d.path} ${d.name}, ${d.free_gb} GB free${d.usb ? "" : " (check that this is your USB drive)"}`)) : [el("option", { value: "" }, "No USB drive found")])); };
    out.push(el("section", {}, el("h3", {}, "Back up"), el("p", {}, "This folder is not in OneDrive. Copy it to a USB drive after each session."), list,
      el("div", { class: "row" }, button("Back up", async () => {
        result.replaceChildren(say("Copying and checking. Leave the drive in."));
        try {
          const b = await ask("backup", { drive: list.value });
          result.replaceChildren(b.matches ? say(`The copy matches: ${b.files} files in ${b.place}, ${b.copied} new or changed.`) : say(`The copy does not match. Try again or use another drive. Problem with: ${b.bad.join(", ")}`, "bad"), ...(b.delete_by_hand.length ? [say(`A player took back permission. Delete this from the drive yourself: ${b.delete_by_hand.join(", ")}`, "warn")] : []));
        } catch (e) { result.replaceChildren(say(e.message, "bad")); }
      }), button("Look again", look, "link")), result));
    look().catch(() => {});
  }
  if (p) out.push(el("section", {}, el("h3", {}, "Take back permission"), el("details", {}, el("summary", {}, `Delete ${p.name}'s recordings`), el("p", {}, "This deletes every recording of this player from this laptop for good. Type the full name to go on."), el("input", { type: "text", id: "gone", "aria-label": "Full name", autocomplete: "off" }),
    el("div", { class: "row" }, button("Delete the recordings", async () => { const r = await ask("withdraw", { player: S.player, name: $("gone").value }); choose(null); await refresh(); S.note = `${r.deleted} recordings were deleted. Copies on a USB drive have to be deleted there: press “Back up” to see which.`; go("player"); })))));
  $("aside").replaceChildren(...out);
}

document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && stopNow) { e.preventDefault(); return stopNow(); }
  if (e.key === " " && !S.busy && S.step === "record" && S.plan && !S.take && !e.target.closest("button, input, select, audio, summary")) { e.preventDefault(); act(() => perform(true)); }
});
addEventListener("beforeunload", (e) => { if (S.busy && stopNow) e.preventDefault(); });
navigator.mediaDevices?.addEventListener("devicechange", () => { if (S.delay !== null && !stopNow) { S.delay = null; if (S.step === "record" && !S.take) { S.note = "A sound device was plugged in or out. Do the timing check again."; go("timing"); } else $("nav").children[4].disabled = true; } });
act(async () => { await refresh(); draw(); });
