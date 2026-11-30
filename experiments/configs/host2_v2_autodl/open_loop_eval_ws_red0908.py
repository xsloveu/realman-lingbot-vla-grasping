from __future__ import annotations
import argparse, json, math, statistics, time
from pathlib import Path
import av
import numpy as np
import pandas as pd
import websockets.sync.client
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from deploy.msgpack_numpy import Packer, unpackb


def read_video_frames_rgb(video_path: Path):
    container = av.open(str(video_path))
    frames = [frame.to_ndarray(format='rgb24') for frame in container.decode(video=0)]
    container.close()
    return frames


def stack_series(series):
    return np.stack([np.asarray(v, dtype=np.float32) for v in series.to_list()])


class PolicyClient:
    def __init__(self, host, port):
        self.packer = Packer()
        self.ws = websockets.sync.client.connect(f'ws://{host}:{port}', compression=None, max_size=None, open_timeout=20)
        self.metadata = unpackb(self.ws.recv())

    def infer(self, obs):
        self.ws.send(self.packer.pack(obs))
        resp = self.ws.recv()
        if isinstance(resp, str):
            raise RuntimeError(resp)
        return unpackb(resp)

    def reset(self, robo_name):
        return self.infer({'reset': True, 'robo_name': robo_name})

    def close(self):
        self.ws.close()


def get_action(resp, use_length):
    if 'action' in resp:
        arr = np.asarray(resp['action'], dtype=np.float32)
        return arr[:use_length]
    arm = resp.get('action.arm.position')
    eff = resp.get('action.effector.position')
    if arm is None or eff is None:
        raise KeyError(f'Cannot find action in response keys: {list(resp.keys())}')
    arm = np.asarray(arm, dtype=np.float32)
    eff = np.asarray(eff, dtype=np.float32)
    if eff.ndim == 1:
        eff = eff[:, None]
    return np.concatenate([arm, eff], axis=1)[:use_length]


def first_close(g, threshold=4500.0):
    idx = np.flatnonzero(g >= threshold)
    return int(idx[0]) if len(idx) else None


def plot_traj(traj_id, gt, pred, state, starts, out_path, dims=None):
    dims = dims or list(range(gt.shape[1]))
    fig, axes = plt.subplots(len(dims), 1, figsize=(11, max(3, 2.35 * len(dims))), sharex=True)
    if len(dims) == 1:
        axes = [axes]
    fig.suptitle(f'Open-loop trajectory {traj_id}', fontsize=15, color='blue')
    x = np.arange(len(gt))
    for ax, d in zip(axes, dims):
        if state is not None and state.shape == gt.shape:
            ax.plot(x, state[:, d], label='state', color='tab:blue', linewidth=1.0, alpha=0.55)
        ax.plot(x, gt[:, d], label='gt action', color='tab:green', linewidth=1.25)
        ax.plot(x, pred[:, d], label='pred action', color='tab:orange', linewidth=1.25)
        for j, s in enumerate(starts):
            if 0 <= s < len(gt):
                ax.plot(s, gt[s, d], 'ro', markersize=4, label='inference point' if j == 0 else None)
        ax.set_title(f'Action {d}')
        ax.grid(True, alpha=0.25)
        ax.legend(loc='best', fontsize=8)
    axes[-1].set_xlabel('time step')
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def eval_one(dataset, episode_name, client, args):
    pq = dataset / 'data/chunk-000' / f'{episode_name}.parquet'
    video = dataset / 'videos/chunk-000/observation.images.front' / f'{episode_name}.mp4'
    df = pd.read_parquet(pq)
    states = stack_series(df['observation.state'])
    actions = stack_series(df['action'])
    frames = read_video_frames_rgb(video)
    n = min(len(df), len(frames), len(actions), len(states))
    gt_chunks, pred_chunks, state_chunks, starts = [], [], [], []
    chunk_rows = []
    for start in range(0, n - args.use_length + 1, args.action_horizon):
        obs = {
            'task': args.task,
            'observation.state': states[start].astype(np.float32),
            'observation.images.front': frames[start].astype(np.uint8),
        }
        t0 = time.time()
        resp = client.infer(obs)
        infer_ms = resp.get('server_timing', {}).get('infer_ms', (time.time() - t0) * 1000)
        pred = get_action(resp, args.use_length)
        gt = actions[start:start + args.use_length].astype(np.float32)
        st = states[start:start + args.use_length].astype(np.float32)
        L = min(len(pred), len(gt), args.use_length)
        pred, gt, st = pred[:L], gt[:L], st[:L]
        err = pred - gt
        arm_err = err[:, :6]
        grip_err = err[:, 6]
        pc = first_close(pred[:, 6], args.close_threshold)
        tc = first_close(gt[:, 6], args.close_threshold)
        row = {
            'episode': episode_name, 'start': int(start), 'valid_len': int(L),
            'mse_all': float(np.mean(err ** 2)), 'mae_all': float(np.mean(np.abs(err))),
            'mse_arm': float(np.mean(arm_err ** 2)), 'mae_arm': float(np.mean(np.abs(arm_err))),
            'mse_gripper': float(np.mean(grip_err ** 2)), 'mae_gripper': float(np.mean(np.abs(grip_err))),
            'pred_gripper_max': float(pred[:, 6].max()), 'true_gripper_max': float(gt[:, 6].max()),
            'pred_close_step': pc, 'true_close_step': tc,
            'close_step_error': None if pc is None or tc is None else int(pc - tc),
            'infer_ms': float(infer_ms),
        }
        chunk_rows.append(row)
        gt_chunks.append(gt); pred_chunks.append(pred); state_chunks.append(st); starts.append(len(np.concatenate(gt_chunks[:-1], axis=0)) if len(gt_chunks) > 1 else 0)
    gt_all = np.concatenate(gt_chunks, axis=0)
    pred_all = np.concatenate(pred_chunks, axis=0)
    state_all = np.concatenate(state_chunks, axis=0)
    traj_err = pred_all - gt_all
    summary = {
        'episode': episode_name,
        'num_chunks': len(chunk_rows),
        'steps': int(len(gt_all)),
        'mse_all': float(np.mean(traj_err ** 2)),
        'mae_all': float(np.mean(np.abs(traj_err))),
        'mse_arm': float(np.mean(traj_err[:, :6] ** 2)),
        'mae_arm': float(np.mean(np.abs(traj_err[:, :6]))),
        'mse_gripper': float(np.mean(traj_err[:, 6] ** 2)),
        'mae_gripper': float(np.mean(np.abs(traj_err[:, 6]))),
        'pred_close_chunk_rate': float(np.mean([r['pred_close_step'] is not None for r in chunk_rows])),
        'true_close_chunk_rate': float(np.mean([r['true_close_step'] is not None for r in chunk_rows])),
        'pred_8000_chunk_rate': float(np.mean([r['pred_gripper_max'] >= 8000 for r in chunk_rows])),
        'true_8000_chunk_rate': float(np.mean([r['true_gripper_max'] >= 8000 for r in chunk_rows])),
        'mean_infer_ms': float(statistics.mean([r['infer_ms'] for r in chunk_rows])) if chunk_rows else math.nan,
    }
    return summary, chunk_rows, gt_all, pred_all, state_all, starts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_path', required=True)
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--port', type=int, default=6006)
    ap.add_argument('--robo_name', default='my_robot')
    ap.add_argument('--task', default='pick up the red block')
    ap.add_argument('--traj_ids', type=int, nargs='+', default=list(range(10)))
    ap.add_argument('--use_length', type=int, default=50)
    ap.add_argument('--action_horizon', type=int, default=50)
    ap.add_argument('--close_threshold', type=float, default=4500.0)
    ap.add_argument('--save_dir', required=True)
    ap.add_argument('--plot_all_dims', action='store_true')
    args = ap.parse_args()
    dataset = Path(args.data_path)
    out = Path(args.save_dir)
    out.mkdir(parents=True, exist_ok=True)
    pq_files = sorted((dataset / 'data/chunk-000').glob('episode_*.parquet'))
    client = PolicyClient(args.host, args.port)
    print('metadata', client.metadata, flush=True)
    print('reset', client.reset(args.robo_name), flush=True)
    traj_rows, chunk_rows_all = [], []
    for tid in args.traj_ids:
        if tid < 0 or tid >= len(pq_files):
            print('skip invalid traj', tid, flush=True); continue
        ep = pq_files[tid].stem
        print(f'Running trajectory {tid}: {ep}', flush=True)
        summary, chunks, gt, pred, state, starts = eval_one(dataset, ep, client, args)
        summary['traj_id'] = tid
        traj_rows.append(summary)
        for r in chunks:
            r['traj_id'] = tid
            chunk_rows_all.append(r)
        dims = list(range(gt.shape[1])) if args.plot_all_dims else list(range(min(7, gt.shape[1])))
        plot_traj(tid, gt, pred, state, starts, out / f'traj_{tid:03d}_all_actions.png', dims=dims)
        plot_traj(tid, gt, pred, state, starts, out / f'traj_{tid:03d}_first3.png', dims=list(range(min(3, gt.shape[1]))))
        print(f"MSE traj {tid}: {summary['mse_all']:.4f}, MAE: {summary['mae_all']:.4f}, arm MAE: {summary['mae_arm']:.4f}, gripper MAE: {summary['mae_gripper']:.1f}", flush=True)
    client.close()
    traj_df = pd.DataFrame(traj_rows)
    chunk_df = pd.DataFrame(chunk_rows_all)
    traj_df.to_csv(out / 'open_loop_traj_metrics.csv', index=False)
    chunk_df.to_csv(out / 'open_loop_chunk_metrics.csv', index=False)
    overall = {
        'data_path': str(dataset), 'host': args.host, 'port': args.port, 'task': args.task,
        'traj_ids': args.traj_ids, 'use_length': args.use_length, 'action_horizon': args.action_horizon,
        'num_traj': int(len(traj_df)), 'num_chunks': int(len(chunk_df)),
    }
    for col in ['mse_all','mae_all','mse_arm','mae_arm','mse_gripper','mae_gripper','pred_close_chunk_rate','true_close_chunk_rate','pred_8000_chunk_rate','true_8000_chunk_rate','mean_infer_ms']:
        overall['avg_' + col] = float(traj_df[col].mean()) if len(traj_df) else None
    (out / 'open_loop_summary.json').write_text(json.dumps(overall, ensure_ascii=False, indent=2), encoding='utf-8')
    print('\nSUMMARY')
    print(json.dumps(overall, ensure_ascii=False, indent=2))
    print('Saved:', out)

if __name__ == '__main__':
    main()
