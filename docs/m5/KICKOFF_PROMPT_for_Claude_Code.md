# Kickoff prompt for Claude Code — paste everything below the line as your first message

---

You are joining a university research project as a senior ML engineer. I am Yassin, Member 5 of a 6-person team. My scope is the **causal interventions and shortcut audit** for DriveSPLIT (SPLIT-style adaptive pre-ViT tokenization for the SimLingo driving VLA).

In this repo you will find:
- `docs/HANDOFF_M5_CAUSAL_AUDIT.md` — your full brief: context, SimLingo facts to verify, frozen metric definitions, package layout, phase plan, determinism rules, what not to do.
- `docs/DriveSPLIT_Project_Plan.pdf` — the team plan (6 members, 4 phases, shared interface).
- `docs/papers/SPLIT_2611.05742.pdf` — the method DriveSPLIT builds on.
- `docs/papers/CARLA-GS_2607.07601.pdf` — related work (corner-case synthesis; we borrow the object-edit counterfactual idea).
- Local data: `D:\workstation\Carla Research\datasets\` (compressed SimLingo shards) with `simlingo_index\DATASET_NOTES.md`, `frame_index.csv`, `phase0_sample_1000.csv`.

**Do this now, and do NOT write any implementation code yet:**

1. Read the handoff completely, then the team plan PDF, then the SPLIT paper (method sections 3–4 and appendices B, E closely), then DATASET_NOTES.md.
2. Clone https://github.com/RenzKa/simlingo (pin the commit hash) and read `team_code/agent_simlingo.py` and the model code under `simlingo_training/`.
3. Write `docs/step0_recon.md` that:
   - confirms or corrects facts F1–F9 from handoff Section 3, each with file + function + line reference;
   - names exactly where commentary generation ends and the action queries (q_w, q_p) are appended, and how I can teacher-force a given commentary string through that same path;
   - gives the number of path waypoints N_p and speed waypoints N_w, and the ego-frame sign convention (which axis is forward, which side is left);
   - checks that `measurements/*.json.gz` fields (speed, target_point, target_point_next, route) map onto what the agent feeds the model at inference.
4. Then give me a **review of the plan and handoff** as a short report:
   - Restate in your own words what Member 5 must deliver and how it plugs into Members 1, 2, 4, 6 (so I can check you understood).
   - Anything wrong, ambiguous, or risky in the handoff's definitions (Section 5), especially the injection check at 1e-3 m, ES-swap, CAM-blank, mask-held vs mask-free.
   - Anything missing that will block Phase 0.
   - Your proposed Phase 0 task order with time estimates.
5. Stop and wait for my approval before writing code. After approval, work test-first (unit tests before implementation), on branch `m5/causal-audit`, and never modify or delete the dataset archives.

Ask me questions only where the answer changes what you build; otherwise state your assumption and continue the review.
