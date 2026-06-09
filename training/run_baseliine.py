"""
baseline_eval.py  —  第一步：纯 Baseline 评测，不接修复 API

修复：每个 episode 独立建 WebSocket 连接，解决 keepalive ping timeout 问题。

数据目录（libero_grouped_tasks）：
  KITCHEN_SCENE4_.../
    KITCHEN_SCENE4_..._bowl_....bddl          ← 无 _table_N = Clean
    KITCHEN_SCENE4_..._bowl_..._table_1.bddl  ← 扰动变体
    ...

运行：
  python baseline_eval.py                          # 全跑
  python baseline_eval.py --max_scenes 1 --num_evals 2  # 调试
"""

import os, sys, re, json, math, time, asyncio, collections
from pathlib import Path
from datetime import datetime
import cv2
import numpy as np
import msgpack, msgpack_numpy, websockets

msgpack_numpy.patch()

# ============================================================
# ★ 配置区
# ============================================================
GROUPED_TASKS_DIR = "/data/wyt/bddl_files/libero_grouped_tasks"
SERVER_URL        = "ws://172.17.0.3:8000"
SAVE_DIR          = Path("/data/wyt/openpi-main/baseline_results")
MAX_STEPS         = 500
REPLAN_STEPS      = 5
NUM_EVALS         = 5
MAX_SCENES        = None   # None=全跑；调试改为 1
# ============================================================

LIBERO_SRC = "/data/wyt/LIBERO-plus-main/LIBERO-plus-main"
if LIBERO_SRC not in sys.path:
    sys.path.append(LIBERO_SRC)
try:
    from libero.libero.envs import OffScreenRenderEnv
except ImportError:
    print(f"❌ 无法加载 Libero: {LIBERO_SRC}"); sys.exit(1)


# ============================================================
# 工具
# ============================================================

def _quat2axisangle(quat):
    q3  = float(np.clip(quat[3], -1.0, 1.0))
    den = np.sqrt(max(1.0 - q3 * q3, 0.0))
    if math.isclose(den, 0.0): return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(q3)) / den

def extract_task_desc(bddl_path: str) -> str:
    stem = Path(bddl_path).stem
    stem = re.sub(r'_table_\d+$', '', stem)
    stem = re.sub(r'^[A-Z_]+SCENE\d+_', '', stem)
    return stem.replace("_", " ").strip()

def scan_grouped_tasks(root: str) -> list:
    scenes = []
    for folder in sorted(Path(root).iterdir()):
        if not folder.is_dir(): continue
        clean, perturbed = None, []
        for bddl in sorted(folder.glob("*.bddl")):
            if re.search(r'_table_\d+\.bddl$', bddl.name):
                perturbed.append(str(bddl))
            else:
                clean = str(bddl)
        if clean is None:
            print(f"  ⚠️  [{folder.name}] 无 clean 文件，跳过"); continue
        scenes.append({"scene_id": folder.name, "clean": clean, "perturbed": perturbed})
        print(f"  📁 {folder.name}  clean=1  perturbed={len(perturbed)}")
    return scenes


# ============================================================
# 策略推理（传入已建好的 ws）
# ============================================================

async def get_pi0_action(ws, img, wrist, state, task_desc):
    try:
        def proc(x):
            if x is None or x.size == 0:
                return np.zeros((3, 224, 224), dtype=np.float32)
            x = cv2.resize(x, (224, 224), interpolation=cv2.INTER_AREA)
            return np.ascontiguousarray(x.transpose(2, 0, 1), dtype=np.float32) / 255.0

        payload = {
            "observation/image":       proc(img),
            "observation/wrist_image": proc(wrist),
            "observation/state":       state.astype(np.float32),
            "prompt":                  str(task_desc),
        }
        await ws.send(msgpack.packb(payload))
        resp   = await asyncio.wait_for(ws.recv(), timeout=15.0)
        res    = msgpack.unpackb(resp)
        if not isinstance(res, dict): return None
        action = res.get("actions", res.get("action"))
        return np.array(action)
    except Exception as e:
        print(f"    [Policy] ❌ {type(e).__name__}: {e}")
        return None


# ============================================================
# 单次 Episode —— 每次独立建 WebSocket，解决 ping timeout
# ============================================================

async def rollout_episode(bddl_path: str, task_desc: str, video_path: str) -> bool:
    """
    每个 episode 独立建立 WebSocket 连接。
    设置 ping_interval=None 彻底关闭心跳，避免长 episode 中断连接。
    """
    env, writer, success = None, None, False
    try:
        time.sleep(0.8)
        env = OffScreenRenderEnv(bddl_file_name=bddl_path, render_gpu_device_id=0)
        obs = env.reset()
        for _ in range(10):
            obs, _, _, _ = env.step([0.0] * 6 + [-1.0])

        writer = cv2.VideoWriter(
            video_path, cv2.VideoWriter_fourcc(*'mp4v'), 20, (256, 256))
        plan = collections.deque()

        async with websockets.connect(
            SERVER_URL,
            ping_interval=None,   # ← 关闭心跳，不再超时断连
            ping_timeout=None,
            open_timeout=30,
        ) as ws:
            # 清空服务端发来的初始 metadata 帧
            try:
                await asyncio.wait_for(ws.recv(), timeout=5.0)
            except asyncio.TimeoutError:
                pass

            for step in range(MAX_STEPS):
                if obs is None or "agentview_image" not in obs: break

                img_raw = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                wrist_raw = np.ascontiguousarray(
                    obs.get("robot0_eye_in_hand_image",
                            np.zeros_like(obs["agentview_image"]))[::-1, ::-1])
                state = np.concatenate([
                    obs["robot0_eef_pos"],
                    _quat2axisangle(obs["robot0_eef_quat"]),
                    obs["robot0_gripper_qpos"],
                ])

                writer.write(cv2.resize(
                    cv2.cvtColor(img_raw, cv2.COLOR_RGB2BGR), (256, 256)))

                if not plan:
                    chunk = await get_pi0_action(
                        ws, img_raw, wrist_raw, state, task_desc)
                    if chunk is None: break
                    plan.extend(chunk[:REPLAN_STEPS])

                obs, reward, done, _ = env.step(plan.popleft().tolist())

                if step % 100 == 0:
                    print(f"      ⏳ step {step}/{MAX_STEPS}")
                if reward > 0:
                    success = True; break
                if done:
                    break

    except Exception as e:
        print(f"    ❌ rollout 异常: {type(e).__name__}: {e}")
    finally:
        if writer and writer.isOpened(): writer.release()
        if env is not None:
            env.close(); del env
        time.sleep(0.4)

    return success


# ============================================================
# 单场景评测
# ============================================================

async def eval_scene(scene: dict, scene_dir: Path) -> dict:
    task_desc = extract_task_desc(scene["clean"])
    print(f"\n{'='*60}")
    print(f"📂 {scene['scene_id']}")
    print(f"📋 任务: {task_desc}")

    result = {
        "scene_id":  scene["scene_id"],
        "task_desc": task_desc,
        "clean":     {"success": 0, "total": 0, "sr": 0.0, "runs": []},
        "perturbed": [],
    }

    # ── [A] Clean ──
    print(f"\n  [A] Clean  ({NUM_EVALS} runs)")
    for i in range(NUM_EVALS):
        tmp = str(scene_dir / f"tmp_clean_{i}.mp4")
        ok  = await rollout_episode(scene["clean"], task_desc, tmp)
        result["clean"]["total"]   += 1
        result["clean"]["success"] += int(ok)
        result["clean"]["runs"].append(ok)
        status = "SUCCESS" if ok else "FAIL"
        os.rename(tmp, str(scene_dir / f"{status}_00_clean_run{i}.mp4"))
        print(f"    run{i+1}/{NUM_EVALS}: {status}")

    sr_c = result["clean"]["success"] / result["clean"]["total"]
    result["clean"]["sr"] = round(sr_c, 4)
    print(f"  ✅ Clean SR: {sr_c*100:.1f}%")

    # ── [B] 每个扰动变体 ──
    print(f"\n  [B] Perturbed  ({len(scene['perturbed'])} 变体 × {NUM_EVALS} runs)")
    for pert_path in scene["perturbed"]:
        m          = re.search(r'(table_\d+)\.bddl$', Path(pert_path).name)
        short_name = m.group(1) if m else Path(pert_path).stem
        print(f"\n    👉 {short_name}")

        pr = {"bddl": pert_path, "variant": short_name,
              "success": 0, "total": 0, "sr": 0.0, "runs": []}
        for i in range(NUM_EVALS):
            tmp = str(scene_dir / f"tmp_{short_name}_{i}.mp4")
            ok  = await rollout_episode(pert_path, task_desc, tmp)
            pr["total"]   += 1
            pr["success"] += int(ok)
            pr["runs"].append(ok)
            status = "SUCCESS" if ok else "FAIL"
            os.rename(tmp, str(scene_dir / f"{status}_01_{short_name}_run{i}.mp4"))
            print(f"      run{i+1}/{NUM_EVALS}: {status}")

        pr["sr"] = round(pr["success"] / pr["total"], 4)
        result["perturbed"].append(pr)
        print(f"    📊 {short_name}: {pr['sr']*100:.1f}%")

    # 场景小结
    avg_p = float(np.mean([p["sr"] for p in result["perturbed"]])) \
            if result["perturbed"] else 0.0
    print(f"\n  ┌─ 场景小结 ───────────────────────────────")
    print(f"  │ Clean SR:         {sr_c*100:.1f}%")
    print(f"  │ Perturbed Avg SR: {avg_p*100:.1f}%")
    print(f"  │ 成功率下降:       {(sr_c - avg_p)*100:.1f}%")
    print(f"  └───────────────────────────────────────────")
    return result


# ============================================================
# 全局汇总
# ============================================================

def build_summary(report: list) -> dict:
    c_srs = [s["clean"]["sr"] for s in report]
    p_srs = [p["sr"] for s in report for p in s["perturbed"]]
    return {
        "total_scenes":     len(report),
        "clean_avg_sr":     round(float(np.mean(c_srs)), 4) if c_srs else 0.0,
        "perturbed_avg_sr": round(float(np.mean(p_srs)), 4) if p_srs else 0.0,
        "avg_drop":         round(float(np.mean(c_srs) - np.mean(p_srs)), 4)
                            if c_srs and p_srs else 0.0,
        "per_scene": [{
            "scene_id":           s["scene_id"],
            "task_desc":          s["task_desc"],
            "clean_sr":           s["clean"]["sr"],
            "perturbed_avg_sr":   round(float(np.mean(
                                      [p["sr"] for p in s["perturbed"]])), 4)
                                  if s["perturbed"] else 0.0,
            "variants": [{"name": p["variant"], "sr": p["sr"]}
                         for p in s["perturbed"]],
        } for s in report],
    }


# ============================================================
# 主函数
# ============================================================

async def main():
    root_dir = SAVE_DIR / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    root_dir.mkdir(parents=True, exist_ok=True)
    print(f"📂 结果目录: {root_dir}\n")

    print(f"🔍 扫描: {GROUPED_TASKS_DIR}")
    scenes = scan_grouped_tasks(GROUPED_TASKS_DIR)
    if MAX_SCENES:
        scenes = scenes[:MAX_SCENES]
    print(f"\n✅ 共 {len(scenes)} 个场景\n")

    full_report = []
    for scene in scenes:
        sdir = root_dir / scene["scene_id"]
        sdir.mkdir(parents=True, exist_ok=True)

        result = await eval_scene(scene, sdir)
        full_report.append(result)

        with open(sdir / "scene_report.json", "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        summary = build_summary(full_report)
        with open(root_dir / "global_report.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

        print(f"\n  💾 进度 → Clean:{summary['clean_avg_sr']*100:.1f}%  "
              f"Perturbed:{summary['perturbed_avg_sr']*100:.1f}%  "
              f"Drop:{summary['avg_drop']*100:.1f}%")

    summary = build_summary(full_report)
    print("\n" + "="*60)
    print("🎉 Baseline 评测完成！")
    print(f"  场景数:            {summary['total_scenes']}")
    print(f"  Clean 平均 SR:     {summary['clean_avg_sr']*100:.1f}%")
    print(f"  Perturbed 平均 SR: {summary['perturbed_avg_sr']*100:.1f}%")
    print(f"  平均成功率下降:    {summary['avg_drop']*100:.1f}%")
    print(f"\n  报告: {root_dir / 'global_report.json'}")
    print("="*60)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--grouped_dir", default=GROUPED_TASKS_DIR)
    ap.add_argument("--server",      default=SERVER_URL)
    ap.add_argument("--save_dir",    default=str(SAVE_DIR))
    ap.add_argument("--num_evals",   type=int, default=NUM_EVALS)
    ap.add_argument("--max_scenes",  type=int, default=MAX_SCENES)
    a = ap.parse_args()
    GROUPED_TASKS_DIR = a.grouped_dir
    SERVER_URL        = a.server
    SAVE_DIR          = Path(a.save_dir)
    NUM_EVALS         = a.num_evals
    MAX_SCENES        = a.max_scenes
    asyncio.run(main())
