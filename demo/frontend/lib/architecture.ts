/**
 * The system as data: the parts that are built today, how they connect, and where they sit in the wide and the narrow
 * drawing. Nothing planned goes in here. Sources: drivesplit/interfaces.py, drivesplit/policy/drivesplit_model.py,
 * docs/m2_optimization_report.md, docs/m4/design.md, docs/m5/metrics.md, results/experiment_log.csv.
 */
export type PartId =
  | "camera" | "route" | "splitter" | "policy" | "encoder" | "prompt" | "llm" | "words" | "plan"
  | "latency" | "baselines" | "probe" | "profiler" | "site";
/** ours: what this project adds. base: SimLingo. rig: built around them to measure them. */
export type Kind = "ours" | "base" | "rig";
export type Part = {
  name: string;
  kind: Kind;
  /** Short lines inside the box. The splitter and the encoder show measured numbers instead. */
  lines: string[];
  owner?: string;
  text: string;
  /** Parts this one works with. They stay lit while it is selected. */
  with: PartId[];
};

export const PARTS: Record<PartId, Part> = {
  camera: { name: "Front camera", kind: "base", lines: ["1024 × 512 pixels"], with: ["splitter"], text: "One camera, no map and no lidar. The bottom 153 rows only show the car’s own bonnet, so they’re cropped. The rest becomes two 448-pixel tiles." },
  route: { name: "Speed and route", kind: "base", lines: ["Command and", "two target points"], with: ["policy", "prompt"], text: "The car’s speed, the navigation command and the next two target points. Every method gets exactly these, through one shared interface." },
  splitter: { name: "Patch splitter", kind: "ours", owner: "M2", lines: [], with: ["camera", "policy", "encoder"], text: "Cuts the picture into large and small patches before the encoder runs. The drawing is one real selection: orange cells keep four 14-pixel patches, empty ones use a single 28-pixel patch." },
  policy: { name: "Budget policy", kind: "ours", owner: "M3", lines: ["Picks the blocks that", "keep their detail"], with: ["route", "splitter"], text: "Chooses where detail is worth its cost, from the budget, the speed and the command. Trained with PPO on synthetic scenes, it stays within 1.6% of the budget it’s given." },
  encoder: { name: "Vision encoder", kind: "base", lines: [], with: ["splitter", "llm"], text: "InternViT-300M turns patches into features, one tile at a time. At a 35% budget it takes 26 ms instead of 146. Measured on 100 frames, Tesla T4." },
  prompt: { name: "Prompt", kind: "base", lines: ["Speed and route,", "as a sentence"], with: ["route", "llm"], text: "“Current speed: 9.0 m/s. Command: follow the road. What should the ego do next?” The model reads its speed and route as plain text." },
  llm: { name: "Language model", kind: "base", lines: ["512 image tokens"], with: ["encoder", "prompt", "words", "plan"], text: "Qwen2-0.5B reads the image tokens and the prompt, writes one sentence, then plans. It keeps no cache, so every new word rereads the whole sequence." },
  words: { name: "Commentary", kind: "base", lines: ["One sentence, first"], with: ["llm", "plan"], text: "The model says what it’s about to do before it plans. Our audit found that the sentence explains the plan but hardly changes it." },
  plan: { name: "The plan", kind: "base", lines: ["20 path points,", "10 speed waypoints"], with: ["llm", "words"], text: "Twenty path points to steer along, and ten waypoints, a quarter of a second apart, that set the speed." },
  latency: { name: "Latency wrapper", kind: "rig", owner: "M1", lines: ["Delays each command", "by the model’s time"], with: ["plan"], text: "Holds each driving command back by as many 50 ms ticks as the model took to answer, so a slow model acts late. It comes with a junction suite and the driving metrics, all unit-tested." },
  baselines: { name: "Baselines", kind: "rig", owner: "M4", lines: ["Other methods at", "the same budget"], with: ["encoder", "llm", "plan"], text: "APT, LoFi, ToMe and random merging cut tokens after the encoder, on the same 20 junction frames at the same budgets. At half the tokens the path moves by 5 to 12 cm." },
  probe: { name: "Interventions", kind: "rig", owner: "M5", lines: ["Change one input,", "watch the plan"], with: ["camera", "prompt", "words", "plan"], text: "Blanks the camera, swaps the speed or the command, rewrites the sentence, and measures how far the plan moves. Run on 100 frames, it shows what the model really listens to." },
  profiler: { name: "Profiler", kind: "rig", owner: "M6", lines: ["Every stage timed", "on 10,000 frames"], with: ["encoder", "llm"], text: "Times each stage of SimLingo on the GPU over 10,000 frames, with confidence intervals." },
  site: { name: "This demo", kind: "rig", owner: "M3, M4", lines: ["A database, an API", "and this site"], with: ["baselines", "probe"], text: "Predictions and interventions sit in a small database, and an API serves them to these pages. Nothing here waits for a GPU." },
};
export const ORDER = Object.keys(PARTS) as PartId[];

/** Image patches are drawn as moving squares; everything else is a line. */
export type Wire = { from: PartId; to: PartId; d: string; load?: "full" | "split" };
type Rect = [x: number, y: number, w: number, h: number];
export type Spot = { box: Rect; text: [x: number, y: number]; pic?: Rect };
export type Layout = {
  w: number;
  h: number;
  name: number;
  line: number;
  spots: Record<PartId, Spot>;
  wires: Wire[];
  groups: { box: Rect; label: string; ours?: boolean }[];
  note: [x: number, y: number];
  /** Where a group's label starts, from its left edge. */
  inset: number;
};
export const NOTE = "Built around it, to measure it";

const spot = (x: number, y: number, w: number, h: number, pad = 14): Spot => ({ box: [x, y, w, h], text: [x + pad, y + 28] });
const pictured = (x: number, y: number, w: number, h: number, ph: number, pad = 14): Spot => ({ box: [x, y, w, h], pic: [x + pad, y + pad, w - 2 * pad, ph], text: [x + pad, y + pad + ph + 27] });

export const WIDE: Layout = {
  w: 1168, h: 552, name: 17, line: 15,
  groups: [
    { box: [236, 1, 270, 386], label: "DriveSPLIT, what we add", ours: true },
    { box: [548, 1, 382, 386], label: "SimLingo, the driver we build on" },
  ],
  note: [1, 438],
  inset: 16,
  spots: {
    camera: pictured(1, 48, 189, 190, 96),
    route: spot(1, 276, 189, 96),
    splitter: pictured(252, 48, 238, 190, 104),
    policy: spot(252, 276, 238, 96),
    encoder: pictured(564, 48, 150, 190, 96),
    prompt: spot(564, 276, 150, 96),
    llm: pictured(754, 48, 162, 190, 96),
    plan: pictured(976, 48, 191, 190, 84),
    words: spot(976, 276, 191, 96),
    latency: spot(1, 454, 217, 96),
    baselines: spot(238, 454, 217, 96),
    probe: spot(475, 454, 217, 96),
    profiler: spot(712, 454, 217, 96),
    site: spot(949, 454, 218, 96),
  },
  wires: [
    { from: "camera", to: "splitter", d: "M190 143H252", load: "full" },
    { from: "splitter", to: "encoder", d: "M490 143H564", load: "split" },
    { from: "encoder", to: "llm", d: "M714 143H754" },
    { from: "llm", to: "plan", d: "M916 143H976" },
    { from: "route", to: "policy", d: "M190 324H252" },
    { from: "policy", to: "splitter", d: "M371 276V238" },
    { from: "route", to: "prompt", d: "M95 372V398Q95 406 103 406H631Q639 406 639 398V372" },
    { from: "prompt", to: "llm", d: "M714 324H792Q800 324 800 316V238" },
    { from: "llm", to: "words", d: "M878 238V316Q878 324 886 324H976" },
  ],
};

export const NARROW: Layout = {
  w: 358, h: 1256, name: 15.5, line: 13.5,
  groups: [
    { box: [8, 178, 330, 210], label: "DriveSPLIT, what we add", ours: true },
    { box: [8, 422, 330, 322], label: "SimLingo, the driver we build on" },
  ],
  note: [8, 978],
  inset: 34,
  spots: {
    camera: pictured(18, 1, 150, 144, 68, 10),
    route: spot(180, 1, 148, 144, 10),
    splitter: pictured(18, 220, 150, 158, 72, 10),
    policy: spot(180, 220, 148, 158, 10),
    encoder: pictured(18, 464, 150, 158, 66, 10),
    prompt: spot(180, 464, 148, 158, 10),
    llm: { box: [18, 654, 310, 80], pic: [30, 664, 112, 60], text: [160, 690] },
    plan: pictured(18, 778, 150, 158, 64, 10),
    words: spot(180, 778, 148, 158, 10),
    latency: { box: [8, 994, 330, 76], text: [18, 1021] },
    baselines: spot(8, 1082, 159, 80, 10),
    probe: spot(179, 1082, 159, 80, 10),
    profiler: spot(8, 1174, 159, 80, 10),
    site: spot(179, 1174, 159, 80, 10),
  },
  wires: [
    { from: "camera", to: "splitter", d: "M29 145V220", load: "full" },
    { from: "splitter", to: "encoder", d: "M29 378V464", load: "split" },
    { from: "encoder", to: "llm", d: "M93 622V654" },
    { from: "llm", to: "plan", d: "M93 734V778" },
    { from: "route", to: "policy", d: "M254 145V220" },
    { from: "policy", to: "splitter", d: "M180 299H168" },
    { from: "route", to: "prompt", d: "M328 73H342Q350 73 350 81V535Q350 543 342 543H328" },
    { from: "prompt", to: "llm", d: "M254 622V654" },
    { from: "llm", to: "words", d: "M254 734V778" },
  ],
};
