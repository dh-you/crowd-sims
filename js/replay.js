import { Cabin } from "./cabin.js?v=6";
import { buildMotion } from "./passenger-motion.js?v=6";

const canvas = document.querySelector("#simulation");
const context = canvas.getContext("2d");
const sceneSelect = document.querySelector("#scene");
const layoutControl = document.querySelector("#layout-control");
const layoutSelect = document.querySelector("#layout");
const countSelect = document.querySelector("#count");
const playButton = document.querySelector("#play");
const restartButton = document.querySelector("#restart");
const speedSelect = document.querySelector("#speed");
const timeline = document.querySelector("#timeline");
const status = document.querySelector("#status");
const details = document.querySelector("#details");
const cabinCanvas = document.querySelector("#cabin");
const labels = document.querySelector("#labels");
const views = document.querySelector("#views");
const showSpeed = document.querySelector("#show-speed");
const overlay = document.querySelector("#overlay");
const legend = document.querySelector("#legend");
const fallback = document.querySelector("#fallback");
const time = document.querySelector("#time");
const duration = document.querySelector("#duration");
const comparison = document.querySelector("#comparison");
const comparisonError = document.querySelector("#comparison-error");
const variantButtons = [...comparison.querySelectorAll("[data-variant]")];
const activity = document.querySelector("#activity");
const packing = document.querySelector("#packing");
const retrieving = document.querySelector("#retrieving");
const inAisle = document.querySelector("#in-aisle");
const aisleCaption = document.querySelector("#aisle-caption");
const nextBag = document.querySelector("#next-bag");
const params = new URLSearchParams(location.search);
const initialSeconds = Number(params.get("t"));
const requestedVariant = params.get("variant")?.toUpperCase();

let cabin = null;
let view = "aisle";
let preferredVariant = variantButtons.some(b => b.dataset.variant === requestedVariant) ? requestedVariant : "E";
let variant = preferredVariant;
let recordings = null;
let bagStops = [];
let focusId = null;
let replay = null;
let frameIndex = 0;
let playing = true;
let lastTimestamp = null;
let frameRemainder = 0;
let catalog = [];
let activeLoad = 0;

function layoutName(layout) {
  return layout.split("x").join("–");
}

function formatTime(seconds) {
  return `${Math.floor(seconds / 60)}:${String(Math.floor(seconds % 60)).padStart(2, "0")}`;
}

function setPlaying(value) {
  playing = value;
  focusId = null;
  lastTimestamp = null;
  playButton.textContent = value ? "Pause" : "Play";
  playButton.dataset.paused = String(!value);
}

function drawDiscs() {
  context.fillStyle = "#1e1e1e";
  context.fillRect(0, 0, canvas.width, canvas.height);

  if (!replay) {
    return;
  }

  context.fillStyle = "#c8c8c8";
  for (const [x, y, width, height] of replay.walls) {
    context.fillRect(x, y, width, height);
  }

  for (const [id, x, y, radius] of replay.frames[frameIndex] ?? []) {
    context.fillStyle = id === focusId ? "#7cffcc" : "#ff6400";
    context.beginPath();
    context.arc(x, y, radius, 0, Math.PI * 2);
    context.fill();
  }
}

function updateActivity() {
  // Event times are in simulation seconds, independent of the viewer rate.
  const t = (frameIndex + frameRemainder) * replay.frame_stride * replay.timestep;
  // Same centerlines as buildCabin. The middle seat block of a two-aisle
  // layout straddles the center of the screen.
  const aisleOffset = replay.layout.split("x").length === 3 ? 30 : 0;
  let preparing = 0, bags = 0, aisle = 0;
  for (const [id, x] of replay.frames[frameIndex]) {
    const { prepare, bagStart, bagEnd } = replay.events[id];
    if (t >= prepare && t < prepare + replay.profiles[id].prepTime) preparing++;
    if (bagStart != null && t >= bagStart && t < bagEnd) bags++;
    if (Math.abs(Math.abs(x - replay.width / 2) - aisleOffset) <= 6) aisle++;
  }
  packing.textContent = preparing;
  retrieving.textContent = bags;
  inAisle.textContent = aisle;
}

function drawFrame() {
  const animated = replay?.scene === "airplane" && !views.hidden && view !== "discs";
  cabinCanvas.hidden = !animated;
  canvas.hidden = animated;
  labels.hidden = legend.hidden = !animated || !showSpeed.checked;
  overlay.hidden = !animated;
  if (animated) {
    cabin.draw(replay.frames[frameIndex], frameIndex, frameRemainder, view === "aisle", showSpeed.checked, focusId);
  } else {
    drawDiscs();
  }
  if (!replay) return;

  if (!activity.hidden) updateActivity();
  timeline.value = frameIndex;
  time.textContent = formatTime(frameIndex / replay.fps);
  status.textContent =
    `${replay.scene}${replay.layout ? ` · ${layoutName(replay.layout)} seating` : ""} · ` +
    `${replay.agent_count} agents · ${(replay.frames[frameIndex] ?? []).length} remaining · ` +
    `frame ${frameIndex + 1}/${replay.frames.length}`;
}

function selectedEntry() {
  const count = Number(countSelect.value);
  return catalog.find(
    entry => entry.scene === sceneSelect.value && entry.count === count &&
      (entry.scene !== "airplane" || entry.layout === layoutSelect.value),
  );
}

function populateLayouts(scene, requestedLayout = null) {
  layoutControl.hidden = scene !== "airplane";
  const layouts = [...new Set(catalog
    .filter(entry => entry.scene === scene && entry.layout)
    .map(entry => entry.layout))]
    .sort((a, b) => a.localeCompare(b, undefined, { numeric: true }));
  layoutSelect.replaceChildren(...layouts.map(layout => {
    const option = document.createElement("option");
    option.value = layout;
    option.textContent = layoutName(layout) + (layout.split("x").length === 3 ? " (two aisles)" : "");
    return option;
  }));
  if (layouts.length) {
    layoutSelect.value = layouts.includes(requestedLayout) ? requestedLayout
      : layouts.includes("3x3") ? "3x3" : layouts[0];
  }
}

function populateCounts(scene, requestedCount = null) {
  const entries = catalog
    .filter(entry => entry.scene === scene &&
      (scene !== "airplane" || entry.layout === layoutSelect.value))
    .sort((a, b) => a.count - b.count);

  countSelect.replaceChildren(
    ...entries.map(entry => {
      const option = document.createElement("option");
      option.value = entry.count;
      option.textContent = entry.count;
      return option;
    }),
  );

  const requestedExists = entries.some(entry => entry.count === requestedCount);
  countSelect.value = requestedExists
    ? String(requestedCount)
    : String(entries.at(-1)?.count ?? "");
}

async function readRecording(entry, file) {
  const response = await fetch(`../data/replays/${file}`, { cache: "no-cache" });
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  const loaded = await response.json();
  if (!Array.isArray(loaded.frames) || loaded.frames.length === 0) {
    throw new Error("the replay contains no frames");
  }
  if (loaded.complete === false) throw new Error("the replay is incomplete");
  if (loaded.scene !== entry.scene || loaded.agent_count !== entry.count ||
      (entry.scene === "airplane" && (loaded.layout ?? "3x3") !== entry.layout)) {
    throw new Error("the replay does not match the selection");
  }
  return { ...loaded, layout: entry.layout };
}

async function readIndividual(entry, file, withBags = false) {
  if (!file) return null;
  try {
    const run = await readRecording(entry, file);
    if (![run.profiles, run.events].every(items => Array.isArray(items) && items.length === entry.count)) {
      throw new Error("missing profiles or events");
    }
    if (withBags && (!(run.frame_stride > 0 && run.timestep > 0) ||
        run.events.some(event => event?.bagStart === undefined || event.bagEnd === undefined))) {
      throw new Error("missing cabin clock or luggage events");
    }
    return run;
  } catch (error) {
    console.warn("Individual replay unavailable", file, error);
    return null;
  }
}

function displayRecording(recording, seconds, autoplay, individualized = false) {
  replay = recording;
  activity.hidden = replay.variant !== "E";
  if (!activity.hidden) aisleCaption.textContent = replay.layout.split("x").length === 3 ? "in aisles" : "in aisle";
  canvas.width = replay.width;
  canvas.height = replay.height;
  const last = replay.frames.length - 1;
  const position = Math.min(seconds * replay.fps, last);
  frameIndex = Math.floor(position);
  frameRemainder = position - frameIndex;
  timeline.max = last;
  duration.textContent = formatTime(last / replay.fps);
  views.hidden = fallback.hidden = true;
  if (replay.scene === "airplane" && replay.walls.length) {
    try {
      cabin ??= new Cabin(cabinCanvas, labels);
      cabin.load(replay, buildMotion(replay, individualized));
      views.hidden = false;
    } catch (error) {
      fallback.hidden = false;
      console.warn("3D view unavailable", error);
    }
  }
  setPlaying(autoplay && frameIndex < last);
  const preferredSpeeds = replay.preferred_speed_range;
  details.hidden = !Array.isArray(preferredSpeeds);
  details.textContent = Array.isArray(preferredSpeeds)
    ? `Preferred speeds ${preferredSpeeds.join("–")} sim units/s` : "";
  drawFrame();
}

function displayVariant(seconds, autoplay) {
  for (const button of variantButtons) {
    button.hidden = !recordings[button.dataset.variant];
    button.setAttribute("aria-pressed", String(button.dataset.variant === variant));
  }
  displayRecording(recordings[variant], seconds, autoplay, ["B", "D", "E"].includes(variant));
}

function writeUrl(url) {
  // A downloaded standalone copy cannot always update its file: query.
  if (["https:", "http:"].includes(location.protocol)) history.replaceState(null, "", url);
}

for (const button of variantButtons) {
  button.addEventListener("click", () => {
    if (!recordings?.[button.dataset.variant] || variant === button.dataset.variant) return;
    variant = button.dataset.variant;
    preferredVariant = variant;
    comparisonError.hidden = true;
    displayVariant((frameIndex + frameRemainder) / replay.fps, playing);
    const url = new URL(location.href);
    url.searchParams.set("variant", variant);
    writeUrl(url);
  });
}

async function loadReplay(entry) {
  const loadId = ++activeLoad;
  comparison.hidden = comparisonError.hidden = activity.hidden = true;
  recordings = null;
  bagStops = [];
  views.hidden = fallback.hidden = true;
  time.textContent = duration.textContent = "0:00";
  timeline.value = 0;
  replay = null;
  setPlaying(false);
  frameIndex = 0;
  frameRemainder = 0;
  playButton.disabled = restartButton.disabled = timeline.disabled = true;
  details.hidden = true;
  drawFrame();
  if (!entry) {
    status.textContent = "No replay is available for this selection.";
    return;
  }

  status.textContent = `Loading ${entry.scene}${entry.layout ? ` ${layoutName(entry.layout)}` : ""} (${entry.count} agents)…`;

  const url = new URL(window.location);
  if (loadId > 1) url.searchParams.delete("t");
  url.searchParams.set("scene", entry.scene);
  url.searchParams.set("count", entry.count);
  if (entry.layout) {
    url.searchParams.set("layout", entry.layout);
  } else {
    url.searchParams.delete("layout");
  }
  // The original 102-passenger comparison predates the cabin field in the catalog.
  const fullComparison = entry.scene === "airplane" && entry.layout === "3x3" && entry.count === 102;
  const cabinFile = entry.scene === "airplane"
    ? entry.cabin ?? (fullComparison ? "airplane-3x3-102-cabin.json" : null) : null;
  const compare = fullComparison || Boolean(cabinFile);
  // Remember B/C/D for a return to the full comparison. Other cabins can
  // compare the original against E without needing the individual recording.
  const requested = fullComparison || preferredVariant === "A" ? preferredVariant : "E";
  if (compare) url.searchParams.set("variant", requested);
  else url.searchParams.delete("variant");
  writeUrl(url);

  try {
    const [original, individual, luggage] = await Promise.all([
      readRecording(entry, entry.file),
      fullComparison ? readIndividual(entry, "airplane-3x3-102-individual.json") : null,
      readIndividual(entry, cabinFile, true),
    ]);
    if (loadId !== activeLoad) return;
    const start = loadId === 1 && initialSeconds > 0 ? initialSeconds : 0;
    if (compare) {
      recordings = { A: original };
      if (individual) {
        // B borrows D's appearance but derives stand times from A's paths.
        recordings.B = { ...original, profiles: individual.profiles };
        recordings.C = recordings.D = individual;
      }
      if (luggage) {
        recordings.E = { ...luggage, variant: "E" };
        const dt = luggage.frame_stride * luggage.timestep;
        luggage.events.forEach(({ bagStart, bagEnd }, id) => {
          if (bagStart != null && bagEnd > bagStart) {
            // Pause while the passenger is lowering the bag from the bin.
            const moment = bagStart + 0.4 * (bagEnd - bagStart);
            bagStops.push({ id, frame: Math.round(moment / dt) });
          }
        });
        bagStops.sort((a, b) => a.frame - b.frame || a.id - b.id);
        nextBag.disabled = !bagStops.length;
      }
      variant = requested;
      if (!recordings[requested]) {
        variant = individual ? "D" : "A";
        const data = requested === "E" ? "Luggage" : "Individual passenger";
        comparisonError.textContent = `${data} data unavailable. Showing version ${variant}.`;
        comparisonError.hidden = false;
        url.searchParams.set("variant", variant);
        writeUrl(url);
      }
      comparison.hidden = !individual && !luggage;
      comparison.classList.toggle("pair", !individual && Boolean(luggage));
      displayVariant(start, true);
    } else {
      displayRecording(original, start, true);
    }
  } catch (error) {
    if (loadId !== activeLoad) {
      return;
    }
    replay = null;
    setPlaying(false);
    status.textContent =
      "Could not load this replay. Please try another selection.";
    console.error(error);
  } finally {
    if (loadId === activeLoad) {
      playButton.disabled = restartButton.disabled = timeline.disabled = !replay;
    }
  }
}

async function loadCatalog() {
  try {
    const response = await fetch("../data/replays/manifest.json", { cache: "no-cache" });
    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`);
    }

    const manifest = await response.json();
    if (!Array.isArray(manifest.replays) || manifest.replays.length === 0) {
      throw new Error("the replay manifest is empty");
    }
    catalog = manifest.replays.map(entry => ({
      ...entry,
      layout: entry.scene === "airplane" ? entry.layout ?? "3x3" : null,
    }));

    const requestedScene = params.get("scene");
    const requestedCount = Number(params.get("count"));
    const requestedLayout = params.get("layout");
    const scenes = [...new Set(catalog.map(entry => entry.scene))].sort();

    sceneSelect.replaceChildren(
      ...scenes.map(scene => {
        const option = document.createElement("option");
        option.value = scene;
        option.textContent = scene[0].toUpperCase() + scene.slice(1);
        return option;
      }),
    );

    sceneSelect.value = scenes.includes(requestedScene)
      ? requestedScene
      : scenes[0];
    populateLayouts(sceneSelect.value, requestedLayout);
    populateCounts(sceneSelect.value, requestedCount);
    await loadReplay(selectedEntry());
  } catch (error) {
    setPlaying(false);
    status.textContent =
      "No replays are available yet.";
    console.error(error);
  }
}

function animate(timestamp) {
  if (playing && replay) {
    if (lastTimestamp !== null) {
      const elapsedSeconds = (timestamp - lastTimestamp) / 1000;
      const speed = Number(speedSelect.value);
      frameRemainder += elapsedSeconds * replay.fps * speed;
      const framesToAdvance = Math.floor(frameRemainder);

      if (framesToAdvance > 0) {
        frameRemainder -= framesToAdvance;
        frameIndex = Math.min(frameIndex + framesToAdvance, replay.frames.length - 1);
        if (frameIndex === replay.frames.length - 1) {
          setPlaying(false);
          frameRemainder = 0;
        }
      }
      if (framesToAdvance > 0 || !cabinCanvas.hidden) drawFrame();
    }
    lastTimestamp = timestamp;
  } else {
    lastTimestamp = null;
  }

  requestAnimationFrame(animate);
}

sceneSelect.addEventListener("change", () => {
  populateLayouts(sceneSelect.value);
  populateCounts(sceneSelect.value);
  loadReplay(selectedEntry());
});

layoutSelect.addEventListener("change", () => {
  populateCounts(sceneSelect.value, Number(countSelect.value));
  loadReplay(selectedEntry());
});

countSelect.addEventListener("change", () => loadReplay(selectedEntry()));

playButton.addEventListener("click", () => {
  if (!replay) {
    return;
  }
  if (frameIndex === replay.frames.length - 1) {
    frameIndex = 0;
    frameRemainder = 0;
  }
  setPlaying(!playing);
  drawFrame();
});

restartButton.addEventListener("click", () => {
  if (!replay) {
    return;
  }
  frameIndex = 0;
  frameRemainder = 0;
  setPlaying(true);
  drawFrame();
});

timeline.addEventListener("input", () => {
  if (!replay) {
    return;
  }
  frameIndex = Number(timeline.value);
  focusId = null;
  frameRemainder = 0;
  lastTimestamp = null;
  if (frameIndex === replay.frames.length - 1) setPlaying(false);
  drawFrame();
});

const viewButtons = views.querySelectorAll("[data-view]");
function selectView(name) {
  view = name;
  for (const item of viewButtons) item.setAttribute("aria-pressed", String(item.dataset.view === view));
}

for (const button of viewButtons) {
  button.addEventListener("click", () => {
    focusId = null;
    selectView(button.dataset.view);
    drawFrame();
  });
}
nextBag.addEventListener("click", () => {
  if (activity.hidden || !bagStops.length) return;
  const stop = bagStops.find(s => s.frame > frameIndex ||
    (s.frame === frameIndex && focusId !== null && s.id > focusId)) ?? bagStops[0];
  setPlaying(false);
  selectView("aisle");
  focusId = stop.id;
  frameIndex = stop.frame;
  frameRemainder = 0;
  drawFrame();
});
showSpeed.addEventListener("change", drawFrame);
new ResizeObserver(() => {
  if (replay && !cabinCanvas.hidden) drawFrame();
}).observe(document.querySelector("#stage"));

loadCatalog();
requestAnimationFrame(animate);
