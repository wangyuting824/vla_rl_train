"""
repaired_eval.py  —  双视角修复评测
第三人称（agentview）+ 腕部（wrist）都走同一套修复方案：
  AppearanceEncoderDINO + TextureAdapter + SDXL + ControlNet Canny

两路修复端点：
  /repair       → 第三人称视角（DINO+SAM 找桌面掩码）
  /repair_wrist → 腕部视角（以第三人称修复图作为跨视角纹理参考）

运行：
  python repaired_eval.py --max_scenes 1 --num_evals 1          # 调试
  python repaired_eval.py --full                                  # 完整评测
  python repaired_eval.py --debug --max_scenes 1 --num_evals 1  # 截图验证
"""

import os, sys, re, json, math, time, asyncio, collections, base64, io
from pathlib import Path
from datetime import datetime

import cv2
import numpy as np
from PIL import Image
import aiohttp
import msgpack, msgpack_numpy, websockets

msgpack_numpy.patch()

# ============================================================
# ★ 配置区
# ============================================================
GROUPED_TASKS_DIR = "/data/wyt/bddl_files/libero_grouped_tasks"
SERVER_URL        = "ws://172.17.0.3:8000"
REPAIR_URL        = "http://localhost:8081/repair"
WRIST_REPAIR_URL  = "http://localhost:8081/repair_wrist"
SAVE_DIR          = Path("/data/wyt/openpi-main/repaired_results")
DEBUG_WRIST_DIR   = Path("/data/wyt/openpi-main/debug_wrist")
MAX_STEPS         = 500
REPLAN_STEPS      = 5
NUM_EVALS         = 5
MAX_SCENES        = None
DEBUG_MODE        = False
EXP_NAME          = ""
# ============================================================

LIBERO_SRC = "/data/wyt/LIBERO-plus-main/LIBERO-plus-main"
if LIBERO_SRC not in sys.path:
    sys.path.append(LIBERO_SRC)
try:
    from libero.libero.envs import OffScreenRenderEnv
except ImportError:
    print(f"❌ 无法加载 Libero: {LIBERO_SRC}"); sys.exit(1)


# ============================================================
# 图像编解码工具
# ============================================================

def _img_to_b64(img_np: np.ndarray, size: int = 256) -> str:
    if img_np.shape[:2] != (size, size):
        img_np = cv2.resize(img_np, (size, size), interpolation=cv2.INTER_AREA)
    buf = io.BytesIO()
    Image.fromarray(img_np).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()

def _b64_to_img(b64: str, orig_h: int, orig_w: int) -> np.ndarray:
    arr = np.array(Image.open(io.BytesIO(base64.b64decode(b64))))
    return cv2.resize(arr, (orig_w, orig_h), interpolation=cv2.INTER_AREA)


# ============================================================
# 修复函数
# ============================================================

async def repair_agentview(img_np: np.ndarray,
                           timeout: float = 600.0):
    """
    第三人称视角修复。
    端点：/repair
    流程：DINO+SAM 找桌面掩码 → AppearanceEncoder + SDXL + Canny 重建
    返回修复图，失败返回 None。
    """
    orig_h, orig_w = img_np.shape[:2]
    payload = {
        "distorted_image":     _img_to_b64(img_np),
        "mask_image":          _img_to_b64(                        # 占位，服务端忽略
            np.ones((256, 256, 3), dtype=np.uint8) * 255),
        "instruction":         "Describe texture distortions and provide restoration prompt.",
        "num_inference_steps": 20,
        "max_retries":         1,
        "threshold":           30.0,
    }
    try:
        async with aiohttp.ClientSession() as sess:
            async with sess.post(
                REPAIR_URL, json=payload,
                timeout=aiohttp.ClientTimeout(total=timeout)
            ) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    repaired = _b64_to_img(data["restored_image"], orig_h, orig_w)
                    print(f"    [Repair/agentview] ✅ score={data.get('score', 0):.1f}")
                    return repaired
                else:
                    print(f"    [Repair/agentview] ❌ HTTP {resp.status}: "
                          f"{(await resp.text())[:100]}")
                    return None
    except Exception as e:
        print(f"    [Repair/agentview] ❌ {type(e).__name__}: {e}")
        return None


async def repair_wrist(wrist_np: np.ndarray,
                       ref_np: np.ndarray,
                       timeout: float = 600.0):
    """
    腕部视角修复。
    端点：/repair_wrist
    流程：AppearanceEncoderDINO(ref_np, wrist_np) → z_map →
          同 /repair 的 SDXL+Canny 修复流程（全图掩码）

    ref_np：第三人称修复图，作为跨视角干净纹理参考。
    若 ref_np 为 None，服务端退化为自对齐（腕部自身）。
    """
    orig_h, orig_w = wrist_np.shape[:2]
    payload = {
        "distorted_image":    _img_to_b64(wrist_np),
        "reference_image":    _img_to_b64(ref_np) if ref_np is not None else "",
        "instruction":        "Describe texture distortions and provide restoration prompt.",
        "num_inference_steps": 20,
        "denoising_strength":  0.65,
    }
    try:
        async with aiohttp.ClientSession() as sess:
            async with sess.post(
                WRIST_REPAIR_URL, json=payload,
                timeout=aiohttp.ClientTimeout(total=timeout)
            ) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    repaired = _b64_to_img(data["restored_image"], orig_h, orig_w)
                    print(f"    [Repair/wrist] ✅ 腕部修复完成")
                    return repaired
                else:
                    print(f"    [Repair/wrist] ❌ HTTP {resp.status}: "
                          f"{(await resp.text())[:100]}")
                    return None
    except Exception as e:
        print(f"    [Repair/wrist] ❌ {type(e).__name__}: {e}")
        return None


async def repair_both(agentview_np: np.ndarray,
                      wrist_np: np.ndarray):
    """
    两路串行修复：
      Step1: 修复第三人称 → 得到 ref（干净全局材质）
      Step2: 以 ref 为参考修复腕部（跨视角纹理对齐）

    串行原因：腕部修复需要第三人称修复结果作为纹理参考。
    """
    print(f"    [Repair] ── Step 1: 修复第三人称视角 ──")
    repaired_agentview = await repair_agentview(agentview_np)

    # 第三人称修复失败则用原图作参考（次优但不崩）
    ref_for_wrist = repaired_agentview if repaired_agentview is not None \
                    else agentview_np

    print(f"    [Repair] ── Step 2: 修复腕部视角（跨视角纹理对齐）──")
    repaired_wrist = await repair_wrist(wrist_np, ref_for_wrist)

    return repaired_agentview, repaired_wrist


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
        scenes.append({"scene_id": folder.name,
                       "clean": clean, "perturbed": perturbed})
        print(f"  📁 {folder.name}  clean=1  perturbed={len(perturbed)}")
    return scenes


# ============================================================
# 策略推理
# ============================================================

async def get_pi0_action(ws, img, wrist, state, task_desc):
    try:
        def proc(x):
            if x is None or x.size == 0:
                return np.zeros((3, 224, 224), dtype=np.float32)
            x = cv2.resize(x, (224, 224), interpolation=cv2.INTER_AREA)
            return np.ascontiguousarray(x.transpose(2, 0, 1),
                                        dtype=np.float32) / 255.0
        payload = {
            "observation/image":       proc(img),
            "observation/wrist_image": proc(wrist),
            "observation/state":       state.astype(np.float32),
            "prompt":                  str(task_desc),
        }
        await ws.send(msgpack.packb(payload))
        resp = await asyncio.wait_for(ws.recv(), timeout=15.0)
        res  = msgpack.unpackb(resp)
        if not isinstance(res, dict): return None
        action = res.get("actions", res.get("action"))
        return np.array(action)
    except Exception as e:
        print(f"    [Policy] ❌ {type(e).__name__}: {e}")
        return None


# ============================================================
# 单次 Episode
# ============================================================

async def rollout_episode(bddl_path: str, task_desc: str,
                          video_path: str,
                          use_repair: bool = False,
                          debug_wrist_dir: Path = None) -> bool:
    """
    use_repair=False → 两路都用原图（baseline）
    use_repair=True  → 热身后并发修复两路，全程用修复图
    debug_wrist_dir  → 非 None 时全程保存腕部截图（原始+修复对比）
    """
    env, writer, success = None, None, False
    try:
        time.sleep(0.8)
        env = OffScreenRenderEnv(bddl_file_name=bddl_path,
                                  render_gpu_device_id=0)
        obs = env.reset()
        for _ in range(10):
            obs, _, _, _ = env.step([0.0] * 6 + [-1.0])

        # ── 一次性双视角修复 ──────────────────────────────
        repaired_agentview = None
        repaired_wrist     = None

        if use_repair and obs is not None and "agentview_image" in obs:
            init_agent = np.ascontiguousarray(
                obs["agentview_image"][::-1, ::-1])
            init_wrist = np.ascontiguousarray(
                obs.get("robot0_eye_in_hand_image",
                        np.zeros_like(obs["agentview_image"]))[::-1, ::-1])

            repaired_agentview, repaired_wrist = await repair_both(
                init_agent, init_wrist)

            if repaired_agentview is None:
                print(f"    ⚠️  第三人称修复失败，用原图")
            if repaired_wrist is None:
                print(f"    ⚠️  腕部修复失败，用原图")
        # ────────────────────────────────────────────────

        writer = cv2.VideoWriter(
            video_path, cv2.VideoWriter_fourcc(*'mp4v'), 20, (256, 256))
        plan = collections.deque()

        async with websockets.connect(
            SERVER_URL, ping_interval=None, ping_timeout=None, open_timeout=30
        ) as ws:
            try:
                await asyncio.wait_for(ws.recv(), timeout=5.0)
            except asyncio.TimeoutError:
                pass

            for step in range(MAX_STEPS):
                if obs is None or "agentview_image" not in obs: break

                img_raw   = np.ascontiguousarray(
                    obs["agentview_image"][::-1, ::-1])
                wrist_raw = np.ascontiguousarray(
                    obs.get("robot0_eye_in_hand_image",
                            np.zeros_like(obs["agentview_image"]))[::-1, ::-1])
                state = np.concatenate([
                    obs["robot0_eef_pos"],
                    _quat2axisangle(obs["robot0_eef_quat"]),
                    obs["robot0_gripper_qpos"],
                ])

                # 两路全程用修复图（稳定，不切换）
                img_for_policy   = (repaired_agentview
                                    if repaired_agentview is not None
                                    else img_raw)
                wrist_for_policy = (repaired_wrist
                                    if repaired_wrist is not None
                                    else wrist_raw)

                # 录像（第三人称视角）
                writer.write(cv2.resize(
                    cv2.cvtColor(img_for_policy, cv2.COLOR_RGB2BGR),
                    (256, 256)))

                # Debug：保存腕部截图（原始 vs 修复 对比）
                if debug_wrist_dir is not None:
                    debug_wrist_dir.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(
                        str(debug_wrist_dir / f"step{step:04d}_raw.png"),
                        cv2.cvtColor(wrist_raw, cv2.COLOR_RGB2BGR))
                    if repaired_wrist is not None:
                        cv2.imwrite(
                            str(debug_wrist_dir / f"step{step:04d}_repaired.png"),
                            cv2.cvtColor(wrist_for_policy, cv2.COLOR_RGB2BGR))
                    if step % 50 == 0:
                        print(f"    📸 step={step} 腕部截图已保存")

                if not plan:
                    chunk = await get_pi0_action(
                        ws, img_for_policy, wrist_for_policy,
                        state, task_desc)
                    if chunk is None: break
                    plan.extend(chunk[:REPLAN_STEPS])

                obs, reward, done, _ = env.step(plan.popleft().tolist())
                if step % 100 == 0:
                    mode = "repaired" if use_repair else "baseline"
                    print(f"      ⏳ [{mode}] step {step}/{MAX_STEPS}")
                if reward > 0: success = True; break
                if done:       break

    except Exception as e:
        print(f"    ❌ rollout 异常: {type(e).__name__}: {e}")
    finally:
        if writer and writer.isOpened(): writer.release()
        if env is not None: env.close(); del env
        time.sleep(0.4)

    return success


# ============================================================
# 单场景评测
# ============================================================

async def eval_scene(scene: dict, scene_dir: Path,
                     run_name: str) -> dict:
    task_desc = extract_task_desc(scene["clean"])
    print(f"\n{'='*60}")
    print(f"📂 {scene['scene_id']}")
    print(f"📋 任务: {task_desc}")
    if DEBUG_MODE:
        print(f"🔬 DEBUG：只跑 Repaired，全程保存腕部截图")

    result = {
        "scene_id":  scene["scene_id"],
        "task_desc": task_desc,
        "clean":     {"success": 0, "total": 0, "sr": 0.0, "runs": []},
        "perturbed": [],
    }

    # ── [A] Clean ──
    if not DEBUG_MODE:
        print(f"\n  [A] Clean  ({NUM_EVALS} runs)")
        for i in range(NUM_EVALS):
            tmp = str(scene_dir / f"tmp_clean_{i}.mp4")
            ok  = await rollout_episode(scene["clean"], task_desc, tmp,
                                        use_repair=False)
            result["clean"]["total"]   += 1
            result["clean"]["success"] += int(ok)
            result["clean"]["runs"].append(ok)
            status = "SUCCESS" if ok else "FAIL"
            os.rename(tmp, str(scene_dir / f"{status}_00_clean_run{i}.mp4"))
            print(f"    run{i+1}/{NUM_EVALS}: {status}")
        sr_c = result["clean"]["success"] / result["clean"]["total"]
        result["clean"]["sr"] = round(sr_c, 4)
        print(f"  ✅ Clean SR: {sr_c*100:.1f}%")
    else:
        print(f"\n  [A] Clean  ⏩ 跳过")

    # ── [B/C] 扰动变体 ──
    print(f"\n  [B/C] Perturbed  ({len(scene['perturbed'])} 变体)")
    for pert_path in scene["perturbed"]:
        m          = re.search(r'(table_\d+)\.bddl$', Path(pert_path).name)
        short_name = m.group(1) if m else Path(pert_path).stem
        print(f"\n    👉 {short_name}")

        pr = {
            "bddl": pert_path, "variant": short_name,
            "baseline": {"success": 0, "total": 0, "sr": 0.0, "runs": []},
            "repaired": {"success": 0, "total": 0, "sr": 0.0, "runs": []},
        }

        # B: Baseline
        if not DEBUG_MODE:
            print(f"      [B] Baseline ...")
            for i in range(NUM_EVALS):
                tmp = str(scene_dir / f"tmp_base_{short_name}_{i}.mp4")
                ok  = await rollout_episode(pert_path, task_desc, tmp,
                                            use_repair=False)
                pr["baseline"]["total"]   += 1
                pr["baseline"]["success"] += int(ok)
                pr["baseline"]["runs"].append(ok)
                status = "SUCCESS" if ok else "FAIL"
                os.rename(tmp, str(scene_dir /
                          f"{status}_01_baseline_{short_name}_run{i}.mp4"))
                print(f"        run{i+1}/{NUM_EVALS}: {status}")
            sr_b = pr["baseline"]["success"] / pr["baseline"]["total"]
            pr["baseline"]["sr"] = round(sr_b, 4)
        else:
            print(f"      [B] Baseline  ⏩ 跳过")

        # C: Repaired
        evals  = 1 if DEBUG_MODE else NUM_EVALS
        label  = "（Debug 模式）" if DEBUG_MODE else ""
        print(f"      [C] Repaired {label}...")
        for i in range(evals):
            tmp = str(scene_dir / f"tmp_rep_{short_name}_{i}.mp4")

            # Debug 模式：构造腕部截图目录
            dbg_dir = None
            if DEBUG_MODE:
                dbg_dir = (DEBUG_WRIST_DIR / run_name /
                           scene["scene_id"] / f"{short_name}_run{i}")

            ok = await rollout_episode(pert_path, task_desc, tmp,
                                       use_repair=True,
                                       debug_wrist_dir=dbg_dir)
            pr["repaired"]["total"]   += 1
            pr["repaired"]["success"] += int(ok)
            pr["repaired"]["runs"].append(ok)
            status = "SUCCESS" if ok else "FAIL"
            os.rename(tmp, str(scene_dir /
                      f"{status}_02_repaired_{short_name}_run{i}.mp4"))
            print(f"        run{i+1}/{evals}: {status}")
            if DEBUG_MODE:
                print(f"        📸 腕部截图 → {dbg_dir}")

        sr_r = pr["repaired"]["success"] / max(pr["repaired"]["total"], 1)
        pr["repaired"]["sr"] = round(sr_r, 4)

        if not DEBUG_MODE:
            sr_b = pr["baseline"]["sr"]
            print(f"    📊 {short_name}: baseline={sr_b*100:.1f}%  "
                  f"repaired={sr_r*100:.1f}%  Δ={(sr_r-sr_b)*100:+.1f}%")
        else:
            print(f"    📊 {short_name}: repaired={sr_r*100:.1f}%")

        result["perturbed"].append(pr)

    if not DEBUG_MODE:
        base_srs = [p["baseline"]["sr"] for p in result["perturbed"]]
        rep_srs  = [p["repaired"]["sr"]  for p in result["perturbed"]]
        sr_c     = result["clean"]["sr"]
        avg_b    = float(np.mean(base_srs)) if base_srs else 0.0
        avg_r    = float(np.mean(rep_srs))  if rep_srs  else 0.0
        print(f"\n  ┌─ 场景小结 ─────────────────────────────────")
        print(f"  │ Clean SR:         {sr_c*100:.1f}%")
        print(f"  │ Baseline Avg SR:  {avg_b*100:.1f}%")
        print(f"  │ Repaired Avg SR:  {avg_r*100:.1f}%")
        print(f"  │ Δ (repair↑):      {(avg_r-avg_b)*100:+.1f}%")
        print(f"  └─────────────────────────────────────────────")

    return result


# ============================================================
# 全局汇总
# ============================================================

def build_summary(report: list) -> dict:
    c_srs = [s["clean"]["sr"] for s in report]
    b_srs = [p["baseline"]["sr"] for s in report for p in s["perturbed"]]
    r_srs = [p["repaired"]["sr"]  for s in report for p in s["perturbed"]]
    return {
        "total_scenes":     len(report),
        "clean_avg_sr":     round(float(np.mean(c_srs)), 4) if c_srs else 0.0,
        "baseline_avg_sr":  round(float(np.mean(b_srs)), 4) if b_srs else 0.0,
        "repaired_avg_sr":  round(float(np.mean(r_srs)), 4) if r_srs else 0.0,
        "delta_avg":        round(float(np.mean(r_srs) - np.mean(b_srs)), 4)
                            if b_srs and r_srs else 0.0,
        "per_scene": [{
            "scene_id":        s["scene_id"],
            "task_desc":       s["task_desc"],
            "clean_sr":        s["clean"]["sr"],
            "baseline_avg_sr": round(float(np.mean(
                                   [p["baseline"]["sr"] for p in s["perturbed"]])), 4)
                               if s["perturbed"] else 0.0,
            "repaired_avg_sr": round(float(np.mean(
                                   [p["repaired"]["sr"] for p in s["perturbed"]])), 4)
                               if s["perturbed"] else 0.0,
            "variants": [{
                "name":        p["variant"],
                "baseline_sr": p["baseline"]["sr"],
                "repaired_sr": p["repaired"]["sr"],
                "delta":       round(p["repaired"]["sr"] - p["baseline"]["sr"], 4),
            } for p in s["perturbed"]],
        } for s in report],
    }


# ============================================================
# 主函数
# ============================================================

async def main():
    ts       = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"run_{ts}_{EXP_NAME}" if EXP_NAME else f"run_{ts}"

    root_dir = SAVE_DIR / run_name
    root_dir.mkdir(parents=True, exist_ok=True)

    mode_str = "DEBUG（只跑Repaired+截图）" if DEBUG_MODE else "完整评测"
    print(f"📂 结果目录: {root_dir}  模式: {mode_str}")
    print(f"🔧 修复方案: 第三人称(/repair) + 腕部(/repair_wrist) 同套SDXL技术\n")
    if DEBUG_MODE:
        print(f"📸 腕部截图基目录: {DEBUG_WRIST_DIR / run_name}\n")

    print(f"🔍 扫描: {GROUPED_TASKS_DIR}")
    scenes = scan_grouped_tasks(GROUPED_TASKS_DIR)
    if MAX_SCENES: scenes = scenes[:MAX_SCENES]
    print(f"\n✅ 共 {len(scenes)} 个场景\n")

    full_report = []
    for scene in scenes:
        sdir = root_dir / scene["scene_id"]
        sdir.mkdir(parents=True, exist_ok=True)

        result = await eval_scene(scene, sdir, run_name)
        full_report.append(result)

        with open(sdir / "scene_report.json", "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)

        if not DEBUG_MODE:
            summary = build_summary(full_report)
            with open(root_dir / "global_report.json", "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2, ensure_ascii=False)
            print(f"\n  💾 进度 → Clean:{summary['clean_avg_sr']*100:.1f}%  "
                  f"Baseline:{summary['baseline_avg_sr']*100:.1f}%  "
                  f"Repaired:{summary['repaired_avg_sr']*100:.1f}%  "
                  f"Δ:{summary['delta_avg']*100:+.1f}%")

    if DEBUG_MODE:
        print(f"\n{'='*60}")
        print(f"🔬 Debug 完成！")
        print(f"   腕部截图目录: {DEBUG_WRIST_DIR / run_name}")
        print(f"   step*_raw.png     ← 原始腕部（有扰动）")
        print(f"   step*_repaired.png ← 修复后腕部（应无扰动）")
        print(f"{'='*60}")
    else:
        summary = build_summary(full_report)
        print("\n" + "="*60)
        print("🎉 完整评测完成！")
        print(f"  Clean 平均 SR:     {summary['clean_avg_sr']*100:.1f}%")
        print(f"  Baseline 平均 SR:  {summary['baseline_avg_sr']*100:.1f}%")
        print(f"  Repaired 平均 SR:  {summary['repaired_avg_sr']*100:.1f}%")
        print(f"  修复提升 Δ:        {summary['delta_avg']*100:+.1f}%")
        print(f"  报告: {root_dir / 'global_report.json'}")
        print("="*60)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--grouped_dir",  default=GROUPED_TASKS_DIR)
    ap.add_argument("--server",       default=SERVER_URL)
    ap.add_argument("--repair_url",   default=REPAIR_URL)
    ap.add_argument("--wrist_url",    default=WRIST_REPAIR_URL)
    ap.add_argument("--save_dir",     default=str(SAVE_DIR))
    ap.add_argument("--debug_dir",    default=str(DEBUG_WRIST_DIR))
    ap.add_argument("--exp_name",     default="")
    ap.add_argument("--num_evals",    type=int, default=NUM_EVALS)
    ap.add_argument("--max_scenes",   type=int, default=MAX_SCENES)
    ap.add_argument("--debug",        action="store_true")
    ap.add_argument("--full",         action="store_true")
    a = ap.parse_args()

    GROUPED_TASKS_DIR = a.grouped_dir
    SERVER_URL        = a.server
    REPAIR_URL        = a.repair_url
    WRIST_REPAIR_URL  = a.wrist_url
    SAVE_DIR          = Path(a.save_dir)
    DEBUG_WRIST_DIR   = Path(a.debug_dir)
    EXP_NAME          = a.exp_name
    NUM_EVALS         = a.num_evals
    MAX_SCENES        = a.max_scenes
    if a.debug: DEBUG_MODE = True
    if a.full:  DEBUG_MODE = False

    asyncio.run(main())