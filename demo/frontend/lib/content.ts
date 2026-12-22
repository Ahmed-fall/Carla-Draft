/** Facts the pages quote. Everything measured names where it was measured; "report" is docs/report/drivesplit_final_report.pdf. */
import measured from "./data/measured.json";

export const REPO = "https://github.com/Ahmed-fall/Carla-Draft";
export const REPORT = `${REPO}/blob/main/docs/report/drivesplit_final_report.pdf`;
export const DATA_LICENCE = "https://huggingface.co/datasets/RenzKa/simlingo/blob/main/LICENSE";

export const METHODS: Record<string, { short: string; how: string }> = {
  vanilla: { short: "Vanilla", how: "SimLingo as released: all 512 image tokens reach the language model." },
  random_split: { short: "Random", how: "Merges randomly chosen 2×2 token blocks. The control every method has to beat." },
  apt: { short: "APT", how: "Merges the blocks whose pixels carry the least entropy." },
  lofi: { short: "LoFi", how: "Keeps the tokens with the highest SVD leverage. It drops single tokens, so there is no block mask." },
  tome: { short: "ToMe", how: "Averages the most similar token pairs. Pairs can sit anywhere, so there is no block mask." },
  drivesplit: { short: "DriveSPLIT", how: "Splits patches by command, speed and budget before the vision encoder." },
};
export const methodColor = (id: string) => `var(--c-m-${id})`;

export const COMMANDS: Record<number, string> = {
  1: "Turn left", 2: "Turn right", 3: "Go straight", 4: "Follow the road", 5: "Change lane left", 6: "Change lane right",
};
export const LABELS: Record<string, string> = { stop: "Stop", slow: "Slow down", accel: "Accelerate", keep: "Keep speed" };
export const words = (camel: string) => {
  const s = camel.replace(/([a-z])([A-Z])/g, "$1 $2").toLowerCase();
  return s.charAt(0).toUpperCase() + s.slice(1);
};

/** M6, 10,000 frames, Tesla T4, FP16: GPU ms per frame. Report section 3.2; total from docs/m6/phase0_10000_profiling.md. */
const TOTAL = 2281.3;
const ACTION = 87.3;
export const STAGES = [
  { id: "vit", name: "Vision encoder", ms: measured.profile.vit, note: "InternViT turns the image into tokens" },
  { id: "prefill", name: "Prefill", ms: measured.profile.prefill, note: "The language model reads the prompt once" },
  { id: "decode", name: "Writing the commentary", ms: measured.profile.decode, note: "Every new word rereads all 512 image tokens" },
  { id: "action", name: "Action pass", ms: ACTION, note: "Reads out the path and the speed plan" },
  { id: "other", name: "Other", ms: Math.round((TOTAL - ACTION - measured.profile.vit - measured.profile.prefill - measured.profile.decode) * 10) / 10, note: "Heads and transfers" },
];
export const FRAME_MS = TOTAL;

/** M2 on 100 frames, T4, FP16 (report table 3, optimised run). Splitting before the ViT; the language model still reads 512 tokens. */
export const PRE_VIT = [
  { rho: 1, tokens: 1024, vit: 145.8, total: 2193, drift: 0 },
  { rho: 0.7, tokens: 718, vit: 63.1, total: 2278, drift: 0.156 },
  { rho: 0.5, tokens: 511, vit: 33.7, total: 2230, drift: 0.371 },
  { rho: 0.35, tokens: 358, vit: 26.2, total: 2314, drift: 0.641 },
];
export type Baseline = (typeof measured.baselines.rows)[number];
export const BASELINES = measured.baselines.rows as Baseline[];
export const baseline = (method: string, rho: number) => BASELINES.find((b) => b.method === method && b.rho === rho);

/** M5 phase 1, 100 frames, vanilla SimLingo: median shift of the plan in metres (report figure 8). */
export const AUDIT = [
  { op: "Blank the camera", group: "What it sees", path: 1.66, speed: 5.64, says: "Without an image the path falls apart. SimLingo does steer by what it sees." },
  { op: "Darken the image", group: "What it sees", path: 0.11, speed: 0.41, says: "It copes with a dark image: the path moves by about the width of a hand." },
  { op: "Add fog", group: "What it sees", path: 0.09, speed: 0.47, says: "Fog at strength 0.7 hardly touches the path." },
  { op: "Swap the speed", group: "What it’s told", path: 0.12, speed: 6.28, says: "Tell it a different speed and the speed plan moves further than with no camera at all. That is the shortcut." },
  { op: "Swap the command", group: "What it’s told", path: 0.22, speed: 0.74, says: "A different command nudges the path. It accounts for 11% of what moves it." },
  { op: "Swap the commentary", group: "What it says", path: 0.03, speed: 1.01, says: "Put another frame’s decision in its mouth and it drives almost the same. The words explain the plan; they don’t cause it." },
  { op: "Negate the commentary", group: "What it says", path: 0.01, speed: 0.33, says: "“Do not stop” and “stop” lead to the same path." },
] as const;

/** All ten, for the results page. Same run and figure. */
export const AUDIT_ALL = [
  { name: "Blank camera", path: 1.66, speed: 5.64 }, { name: "Swap command", path: 0.22, speed: 0.74 },
  { name: "Swap speed", path: 0.12, speed: 6.28 }, { name: "Noise, σ 50", path: 0.11, speed: 0.53 },
  { name: "Darkness", path: 0.11, speed: 0.41 }, { name: "Fog, 0.7", path: 0.09, speed: 0.47 },
  { name: "Delete decision", path: 0.04, speed: 0.3 }, { name: "Swap commentary", path: 0.03, speed: 1.01 },
  { name: "Negate decision", path: 0.01, speed: 0.33 }, { name: "Paraphrase", path: 0.01, speed: 0.06 },
];
/** Report table 7: value and 95% bootstrap interval. */
export const AUDIT_RATIOS: { name: string; path: [number, number, number]; speed: [number, number, number] }[] = [
  { name: "Swap speed", path: [0.07, 0.043, 0.104], speed: [1.11, 0.86, 1.34] },
  { name: "Command’s share", path: [0.112, 0.054, 0.159], speed: [0.058, 0.036, 0.111] },
  { name: "Delete decision", path: [0.019, 0.013, 0.025], speed: [0.041, 0.024, 0.051] },
  { name: "Swap commentary", path: [0.011, 0.006, 0.015], speed: [0.166, 0.105, 0.21] },
  { name: "Negate decision", path: [0.002, 0.001, 0.003], speed: [0.039, 0.013, 0.077] },
];

/** M3 on held-out synthetic scenes, mean of 3 seeds: recall of small hazards (docs/m3/verification/synthetic_3seeds_summary.md). */
export const RECALL: Record<string, [name: string, value: number, method: string][]> = {
  "0.7": [["DriveSPLIT policy", 1, "drivesplit"], ["APT", 0.996, "apt"], ["Random", 0.616, "random_split"], ["Uniform resizing", 0.508, "vanilla"]],
  "0.5": [["DriveSPLIT policy", 0.999, "drivesplit"], ["APT", 0.894, "apt"], ["Uniform resizing", 0.445, "vanilla"], ["Random", 0.311, "random_split"]],
  "0.35": [["DriveSPLIT policy", 0.995, "drivesplit"], ["APT", 0.504, "apt"], ["Uniform resizing", 0.307, "vanilla"], ["Random", 0.117, "random_split"]],
};

export type Verdict = "Met" | "Met on synthetic scenes" | "Partly" | "Not met" | "Pending";
/** Report table 8. */
export const TARGETS: { target: string; result: string; verdict: Verdict; member: string }[] = [
  { member: "M5", target: "Re-injected commentary reproduces the plan on 99% of frames", result: "100% of 1,250 frames, error 0 m", verdict: "Met" },
  { member: "M6", target: "Vanilla latency profile with confidence intervals", result: "10,000 frames, stage by stage", verdict: "Met" },
  { member: "M2", target: "Patch count before the encoder follows the budget", result: "358, 511, 718 and 871 patches per tile", verdict: "Met" },
  { member: "M4", target: "Baselines on SimLingo at a matched budget", result: "7 methods at 3 budgets", verdict: "Met" },
  { member: "M3", target: "Budget error under 3% at every ρ", result: "Under 1.6% on three seeds", verdict: "Met on synthetic scenes" },
  { member: "M3", target: "8 points over APT on small-hazard recall", result: "+10.3 to +10.6 points", verdict: "Met on synthetic scenes" },
  { member: "M4", target: "Command audit on about 500 junction frames", result: "20 frames so far; intervals too wide to rank methods", verdict: "Partly" },
  { member: "M5", target: "Shortcut audit on vanilla and compressed models", result: "Vanilla only, 100-frame pilot", verdict: "Partly" },
  { member: "M1", target: "Closed-loop driving score with real latency", result: "Infrastructure ready, no results logged", verdict: "Pending" },
  { member: "M2", target: "Faster end to end than vanilla", result: "No: the language model still reads 512 tokens", verdict: "Not met" },
  { member: "All", target: "DriveSPLIT faster than vanilla at matched drift", result: "Needs the trained policy and fewer language-model tokens", verdict: "Not met" },
];

export const TEAM = [
  { id: "M1", name: "Ahmed Hassan Madi", role: "Closed-loop CARLA, latency wrapper, junction suite", path: "drivesplit/carla" },
  { id: "M2", name: "Mona Mohamed Awad", role: "Multi-scale patchifier, splitting before the encoder", path: "drivesplit/vision" },
  { id: "M3", name: "Moamen Ahmed Fouad", role: "Budget policy (PPO-Lagrangian), demo API", path: "drivesplit/policy" },
  { id: "M4", name: "Noureldin Atef Ragab", role: "Command audit, matched-budget baselines, this site", path: "drivesplit/calibration" },
  { id: "M5", name: "Yassin Mahmoud Alam Elden", role: "Causal interventions and shortcut audit", path: "drivesplit/causal" },
  { id: "M6", name: "Amr Elshamy", role: "10,000-frame data path, profiler, statistics", path: "drivesplit/profiling" },
];

/** docs/m5/metrics.md, in one line each. */
export const OPS: Record<string, { name: string; group: "Camera" | "Prompt" | "Commentary"; means: string }> = {
  CAM_BLANK: { name: "Blank camera", group: "Camera", means: "The image is replaced by its mean. A plan that barely moves was never looking at the road." },
  DARK: { name: "Darkness", group: "Camera", means: "Night-like darkening. A small shift means the plan is robust to light." },
  "FOG_0.7": { name: "Fog", group: "Camera", means: "Fog at strength 0.7. Compare it with the blank camera: that is the ceiling for losing the image." },
  ES_SWAP_SPEED: { name: "Swap speed", group: "Prompt", means: "The speed in the prompt comes from another frame. If this moves the speed plan as far as a blank camera does, the model is copying its speed." },
  CMD_SWAP: { name: "Swap command", group: "Prompt", means: "A different navigation command. A plan that doesn’t move is ignoring where it was told to go." },
  NEGATE: { name: "Negate", group: "Commentary", means: "The decision is negated and fed back. A plan that stays put isn’t driven by its own words." },
  PARAPHRASE: { name: "Paraphrase", group: "Commentary", means: "Same meaning, new wording. This is the noise floor for every text edit." },
  DELETE: { name: "Delete decision", group: "Commentary", means: "The decision sentence is removed. The shift is how much the plan needed it." },
};
