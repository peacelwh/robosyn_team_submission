#!/usr/bin/env python3
"""Serve the submission policy (policy/robosyn_team, pi05 runtime) to a simulator process over a local socket.

The collection env needs LeRobot 0.4 (official LeRobotRecorder) while the pi05 runtime venv ships OpenPI's LeRobot
0.1, so the policy runs here and the simulator in the collection env.  One request = one inference cycle of
pi05_runtime.eval: encode_obs -> update_observation_window -> get_action()[:pi0_step] -> resample_chunk; the client
executes the returned chunk open loop, exactly like the evaluator.  Messages are .npz byte strings (no pickling).

  cd <RoboSynChallenge root>; PYTHONPATH=... ROBOSYN_JAX_GPU=G python policy_server.py --sock /path/s.sock
"""
import argparse, io, os, sys
from multiprocessing.connection import Listener
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path.cwd() / "scripts"))
import eval_policy as EP  # noqa: E402

CAMS = ("cam_high", "cam_right_wrist", "cam_left_wrist")


def unpack(b):
    z = np.load(io.BytesIO(b), allow_pickle=False)
    return {k: z[k] for k in z.files}


def pack(**arrays):
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    return buf.getvalue()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sock", required=True)
    ap.add_argument("--task", default="item_assembly")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--config", default="policy/robosyn_team/deploy_policy.yml")
    args = ap.parse_args()

    config = yaml.safe_load(open(args.config))
    config.update(task_name=args.task, setting="random", seed=args.seed, gpu_id=args.gpu, headless=True)
    pkg = EP.load_policy_adapter(config["policy_name"])
    model = pkg.get_model(config)
    impl, inner = model._robosyn_impl, getattr(model, "inner", model)
    if os.path.exists(args.sock):
        os.unlink(args.sock)
    listener = Listener(args.sock, family="AF_UNIX")
    print(f"POLICY_SERVER_READY {args.sock}", flush=True)
    while True:
        conn = listener.accept()
        try:
            while True:
                req = unpack(conn.recv_bytes())
                cmd = str(req["cmd"])
                if cmd == "reset":
                    pkg.reset_model(model)
                    conn.send_bytes(pack(ok=np.array(1)))
                elif cmd == "act":
                    if inner.observation_window is None:
                        inner.set_language(str(req["instruction"]))
                    obs = {"sensor": {n: {"color": req[n]} for n in CAMS}, "robot": {"qpos": req["qpos"]}}
                    images, state = impl.encode_obs(obs)
                    inner.update_observation_window(images, state)
                    actions = impl.resample_chunk(inner.get_action()[: inner.pi0_step], getattr(inner, "speed", 1.0))
                    conn.send_bytes(pack(actions=np.asarray(actions, dtype=np.float32)))
                elif cmd == "quit":
                    conn.close()
                    print("POLICY_SERVER_QUIT", flush=True)
                    return
        except EOFError:
            conn.close()


if __name__ == "__main__":
    main()
