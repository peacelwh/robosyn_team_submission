# profiles_v2 — finals sim-data v2 randomization profiles (2026-11-03)

`<task>/final_v2/gym_config.json` = the organizers' expanded random config (`bundle_data/configs/<task>/random/gym_config.json`,
the prelim evaluation ranges) plus:

1. **Lighting and materials once per episode** (`random_light` and every `randomize_visual_material`: mode `interval`/10 steps
   -> `reset`), matching finals FAQ "lighting fixed within an episode". Ranges unchanged. Material functors also get
   `solid_texture_count 256` (default palette is 32 colours, generated once per process) and, for non-robot objects,
   `metallic_range [0,0.4]`, `roughness_range [0.3,1]` (applied in the library-texture tier).
2. **Target size** `v2_scale_<uid>` = `randomize_rigid_object_scale` (EmbodiChain randomization/geometry.py). NOTE: it sets
   the ABSOLUTE body_scale, so ranges are written as configured body_scale x factor, per mesh axis, sampled independently.
   Placed first in `env.events` (before pose randomization, `prepare_extra_attr`, `register_info_to_env`).
3. **Transparent objects** (beaker1 / beaker / test tube, BSDF glass set at startup) get `v2_material_<uid>`:
   p_original 0.5 keeps the glass, otherwise an opaque random colour/texture (EmbodiChain has no alpha/transmission
   randomization; this is the only transparency switch available without new interfaces).
4. **Same-class distractors near the targets**: two extra slots `distractor_s0/s1`, each a
   `replace_distractor_slots_from_library` instance over one look-alike asset (`folder_path` + `patterns`), with xy boxes
   next to the targets, `min_distance_to_avoid` from the targets, appear prob 0.5-0.7, yaw U[-180,180]. The pool object
   (`distractor_pool_000_<mesh>`) then gets its own scale (x U[0.8,1.2]) and material randomization; those events must come
   after the slot functor (the event manager resolves entity uids functor by functor; the pool is created by the slot
   functor's constructor). Only z-up / flat meshes are used because the slot functor sets an absolute yaw-only rotation.
   The organizers' two library slots are unchanged. Boxes are only BEHIND (larger x) or OUTSIDE (larger |y|) the
   targets: the open-loop expert does not avoid obstacles between the robot and a target or on a carry path.
   Exception: items_handover has no near slots (its expert is very fragile; see the report).

Per-task ranges and the reasons for every narrowing: `<task>/final_v2/v2_spec.json` and the report.

Generator: `make_v2_profiles.py --src <bundle_data/configs> --out <dir>` (spec per task inside; `v2_spec.json` lists every
change). Validation: 3090 `/workspace/official_replay/simv2/` (scripted expert on the organizers' 100 seeds per task,
organizers' code path 77ce57bd + EmbodiChain 89c14da8, `run_expert_task.sh`); report in the project folder
`仿真数据v2_随机化与采集_2026-11-03.md`.

Collection on the pods: `acp/collect_job_5090.sh <task> final_v2 <n> <tag>` installs `profiles_v2/<task>/<profile>/`
when it exists (else the handle_basket retreat profile, unchanged behaviour). Until the 20 hb retreat jobs are done the
extended script lives in `acp/collect_job_5090.sh.next` (replacing a script under a running bash on geesefs kills it with
"Stale file handle"); the `020_fv2_*` jobs run a local copy of `.next` if present, else of the main script.
Output: `/shared/robosyn/synth_5090/<task>/final_v2/*.tar`.
