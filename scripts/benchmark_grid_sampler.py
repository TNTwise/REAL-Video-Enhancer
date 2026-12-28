"""Benchmark and quality-compare RVE TensorRT grid_sampler modes.

Runs the backend in one or more modes (auto/native/decomposed), optionally
repeatedly, and records:
  - engine build time and whether the engine was built or loaded
  - model setup time
  - render/inference throughput (avg_fps, elapsed time, frame counts)
  - end-to-end FFmpeg write throughput
  - peak GPU memory sampled with nvidia-smi
  - lossless output comparison between modes (MAE, max diff, PSNR, worst frame)

Example (run with the backend Python interpreter):
  python scripts/benchmark_grid_sampler.py \
      --python C:/REAL-Video-Enhancer/python/python/python.exe \
      --ffmpeg-path C:/REAL-Video-Enhancer/bin/ffmpeg.exe \
      --input test.mp4 --model rife4.7.pkl \
      --modes native,decomposed --runs 3 --ensemble \
      --render-dir outputs --json results.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

try:
    import cv2
    import numpy as np
except Exception:  # pragma: no cover - optional for quality comparison
    cv2 = None
    np = None


SUMMARY_PATTERNS = {
    "model_setup_s": r"Performance summary: model_setup_s=([0-9.]+)",
    "render_input_frames": r"Performance summary: input_frames=(\d+)",
    "render_output_frames": r"Performance summary: output_frames=(\d+)",
    "render_elapsed_s": r"Performance summary: .*?render_elapsed_s=([0-9.]+)",
    "render_avg_fps": r"Performance summary: .*?avg_fps=([0-9.]+)",
    "gpu_mem_used_gib": r"Performance summary: gpu_mem_used_gib=([0-9.]+)",
    "torch_peak_allocated_gib": r"Performance summary: torch_peak_allocated_gib=([0-9.]+)",
    "torch_peak_reserved_gib": r"Performance summary: torch_peak_reserved_gib=([0-9.]+)",
    "ffmpeg_write_frames": r"Performance summary: ffmpeg_write_frames=(\d+)",
    "end_to_end_write_s": r"Performance summary: .*?end_to_end_write_s=([0-9.]+)",
    "avg_write_fps": r"Performance summary: .*?avg_write_fps=([0-9.]+)",
}


def parse_log(text: str) -> dict:
    result: dict = {
        "grid_sampler_mode": None,
        "grid_sampler_resolved": None,
        "engine_build_times_s": [],
        "engine_loads": 0,
        "engine_build_memory": [],
    }
    m = re.search(
        r"TensorRT: grid_sampler mode=(\w+) resolved=(\w+) \(torch-tensorrt=([^)]+)\)",
        text,
    )
    if m:
        result["grid_sampler_mode"] = m.group(1)
        result["grid_sampler_resolved"] = m.group(2)
        result["torch_tensorrt_version"] = m.group(3)
    result["engine_build_times_s"] = [
        float(x) for x in re.findall(r"TensorRT engine built in ([0-9.]+) seconds", text)
    ]
    result["engine_loads"] = len(re.findall(r"Loading TensorRT engine from", text))
    result["engine_build_memory"] = re.findall(
        r"TensorRT engine build memory: gpu_used ([0-9.]+) GiB.*?torch_peak_allocated ([0-9.]+) GiB",
        text,
    )
    for key, pattern in SUMMARY_PATTERNS.items():
        matches = re.findall(pattern, text)
        if matches:
            result[key] = float(matches[-1])
    if result.get("render_elapsed_s") is not None:
        result["engine_action"] = (
            "build"
            if result["engine_build_times_s"] and result["engine_loads"] == 0
            else ("load" if result["engine_loads"] and not result["engine_build_times_s"] else "mixed")
        )
    return result


def query_nvidia_smi() -> dict:
    data = {"gpu_used_mib": None, "processes_mib": {}}
    exe = shutil.which("nvidia-smi")
    if not exe:
        return data
    try:
        out = subprocess.check_output(
            [exe, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        vals = [float(v.strip()) for v in out.splitlines() if v.strip()]
        if vals:
            data["gpu_used_mib"] = max(vals)
    except Exception:
        pass
    try:
        out = subprocess.check_output(
            [exe, "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        procs = {}
        for line in out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2 and parts[1]:
                procs[int(parts[0])] = float(parts[1])
        data["processes_mib"] = procs
    except Exception:
        pass
    return data


def monitor_gpu(proc: subprocess.Popen, interval: float, stop: threading.Event) -> dict:
    peak_total = 0.0
    peak_proc = 0.0
    peak_any = 0.0
    while not stop.is_set() and proc.poll() is None:
        sample = query_nvidia_smi()
        if sample["gpu_used_mib"] is not None:
            peak_total = max(peak_total, sample["gpu_used_mib"])
        procs = sample["processes_mib"]
        if procs:
            peak_any = max(peak_any, max(procs.values()))
            if proc.pid in procs:
                peak_proc = max(peak_proc, procs[proc.pid])
        stop.wait(interval)
    return {
        "peak_gpu_total_mib": peak_total or None,
        "peak_gpu_process_mib": peak_proc or None,
        "peak_gpu_any_process_mib": peak_any or None,
    }


def build_command(args, mode: str, output_file: Path | None) -> list[str]:
    cmd = [
        args.python,
        args.backend,
        "-i",
        args.input,
        "-b",
        "tensorrt",
        "--precision",
        args.precision,
        "--pytorch_gpu_id",
        str(args.gpu_id),
        "--ncnn_gpu_id",
        str(args.gpu_id),
        "--cwd",
        str(args.cwd),
        "--ffmpeg_path",
        args.ffmpeg_path,
        "--interpolate_model",
        args.model,
        "--interpolate_factor",
        str(args.interpolate_factor),
        "--scene_detect_method",
        args.scene_detect_method,
        "--tensorrt_opt_profile",
        str(args.tensorrt_opt_profile),
        "--tensorrt_grid_sampler",
        mode,
    ]
    if args.ensemble:
        cmd.append("--ensemble")
    if args.dynamic_shapes:
        cmd.append("--tensorrt_dynamic_shapes")
    if args.start_time is not None:
        cmd += ["--start_time", str(args.start_time)]
    if args.end_time is not None:
        cmd += ["--end_time", str(args.end_time)]
    if output_file is not None:
        cmd += [
            "-o",
            str(output_file),
            "--overwrite",
            "--custom_encoder",
            "-c:v ffv1 -pix_fmt yuv420p",
        ]
    else:
        cmd.append("--benchmark")
    if args.extra_args:
        cmd += args.extra_args
    return cmd


def run_one(args, mode: str, run_idx: int, output_file: Path | None) -> dict:
    args.logs.mkdir(parents=True, exist_ok=True)
    log_path = args.logs / f"{Path(args.model).stem}_{mode}_run{run_idx}.log"
    cmd = build_command(args, mode, output_file)
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    stop = threading.Event()
    gpu: dict = {}
    monitor = threading.Thread(
        target=lambda: gpu.update(monitor_gpu(proc, args.smi_interval, stop)), daemon=True
    )
    monitor.start()
    start = time.perf_counter()
    stdout, _ = proc.communicate()
    wall_s = time.perf_counter() - start
    stop.set()
    monitor.join(timeout=2)
    log_path.write_text(stdout or "", encoding="utf-8")
    parsed = parse_log(stdout or "")
    parsed.update(
        {
            "mode": mode,
            "run": run_idx,
            "returncode": proc.returncode,
            "wall_s": round(wall_s, 3),
            "log": str(log_path),
            "output_file": str(output_file) if output_file else None,
            "peak_gpu_total_mib": gpu.get("peak_gpu_total_mib"),
            "peak_gpu_process_mib": gpu.get("peak_gpu_process_mib"),
        }
    )
    return parsed


def compare_outputs(reference_path: Path, test_path: Path, worst_png: Path | None = None) -> dict:
    if cv2 is None or np is None:
        return {"error": "opencv/numpy not available in this interpreter"}
    ref = cv2.VideoCapture(str(reference_path))
    test = cv2.VideoCapture(str(test_path))
    total_abs = 0.0
    total_pixels = 0
    max_abs = 0
    changed = 0
    sum_sq = 0.0
    psnr_sum = 0.0
    psnr_frames = 0
    frame_idx = 0
    worst = (-1.0, -1, None)
    while True:
        ok_ref, frame_ref = ref.read()
        ok_test, frame_test = test.read()
        if not ok_ref and not ok_test:
            break
        if ok_ref != ok_test:
            ref.release()
            test.release()
            return {"error": f"frame count mismatch at frame {frame_idx}"}
        diff = np.abs(frame_ref.astype(np.int16) - frame_test.astype(np.int16))
        mae = float(diff.mean())
        mse = float(np.mean((frame_ref.astype(np.float32) - frame_test.astype(np.float32)) ** 2))
        psnr = float("inf") if mse == 0 else 10.0 * math.log10(255.0**2 / mse)
        total_abs += float(diff.sum())
        total_pixels += diff.size
        max_abs = max(max_abs, int(diff.max()))
        changed += int(np.count_nonzero(diff))
        sum_sq += mse * diff.size
        if math.isfinite(psnr):
            psnr_sum += psnr
            psnr_frames += 1
        if mae > worst[0]:
            worst = (mae, frame_idx, diff.max(axis=2).astype(np.uint8))
        frame_idx += 1
    ref.release()
    test.release()
    if frame_idx == 0:
        return {"error": "no frames decoded"}
    mae = total_abs / total_pixels
    rmse = math.sqrt(sum_sq / total_pixels)
    psnr = float("inf") if rmse == 0 else 20.0 * math.log10(255.0 / rmse)
    result = {
        "frames": frame_idx,
        "mae": round(mae, 6),
        "rmse": round(rmse, 6),
        "max_abs_diff": max_abs,
        "psnr_db": None if not math.isfinite(psnr) else round(psnr, 3),
        "mean_frame_psnr_db": round(psnr_sum / psnr_frames, 3) if psnr_frames else None,
        "changed_channels": changed,
        "changed_pct": round(100.0 * changed / total_pixels, 6),
        "worst_frame": worst[1],
        "identical": max_abs == 0,
    }
    if worst_png is not None and worst[2] is not None:
        try:
            worst_png.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(worst_png), worst[2] * 16)
            result["worst_diff_png"] = str(worst_png)
        except Exception:
            pass
    return result


def median_or_none(values):
    values = [v for v in values if v is not None]
    return round(statistics.median(values), 3) if values else None


def print_summary(runs: list[dict], modes: list[str]) -> None:
    print("\n=== Grid sampler performance summary ===")
    header = (
        f"{'mode':<12} {'runs':>4} {'path':<11} {'action':<8} "
        f"{'build_s':>8} {'setup_s':>8} {'render_s':>9} {'fps':>8} "
        f"{'write_fps':>10} {'gpu_used_gib':>12} {'smi_peak_mib':>12} {'wall_s':>8}"
    )
    print(header)
    print("-" * len(header))
    for mode in modes:
        mode_runs = [r for r in runs if r["mode"] == mode and r["returncode"] == 0]
        if not mode_runs:
            print(f"{mode:<12} {'0':>4} FAILED")
            continue
        print(
            f"{mode:<12} {len(mode_runs):>4} "
            f"{str(mode_runs[-1].get('grid_sampler_resolved', '?')):<11} "
            f"{str(mode_runs[-1].get('engine_action', '?')):<8} "
            f"{str(median_or_none([sum(r.get('engine_build_times_s', [])) or None for r in mode_runs])):>8} "
            f"{str(median_or_none([r.get('model_setup_s') for r in mode_runs])):>8} "
            f"{str(median_or_none([r.get('render_elapsed_s') for r in mode_runs])):>9} "
            f"{str(median_or_none([r.get('render_avg_fps') for r in mode_runs])):>8} "
            f"{str(median_or_none([r.get('avg_write_fps') for r in mode_runs])):>10} "
            f"{str(median_or_none([r.get('gpu_mem_used_gib') for r in mode_runs])):>12} "
            f"{str(median_or_none([r.get('peak_gpu_total_mib') for r in mode_runs])):>12} "
            f"{str(median_or_none([r.get('wall_s') for r in mode_runs])):>8}"
        )


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--backend", default=str(repo_root / "backend" / "rve-backend.py"))
    parser.add_argument("--ffmpeg-path", default=shutil.which("ffmpeg") or "ffmpeg")
    parser.add_argument("--input", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--modes", default="native,decomposed")
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--precision", default="auto")
    parser.add_argument("--interpolate-factor", type=float, default=2.0)
    parser.add_argument("--scene-detect-method", default="none")
    parser.add_argument("--tensorrt-opt-profile", type=int, default=3)
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--start-time", type=float)
    parser.add_argument("--end-time", type=float)
    parser.add_argument("--ensemble", action="store_true")
    parser.add_argument("--dynamic-shapes", action="store_true")
    parser.add_argument("--render-dir", type=Path, help="Render lossless FFV1 outputs and compare modes")
    parser.add_argument("--json", type=Path, help="Write full results JSON here")
    parser.add_argument("--cwd", type=Path, default=Path.cwd())
    parser.add_argument("--logs", type=Path, default=Path("grid_sampler_logs"))
    parser.add_argument("--smi-interval", type=float, default=0.1)
    parser.add_argument("--extra-args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    modes = [m.strip().lower() for m in args.modes.split(",") if m.strip()]
    args.cwd.mkdir(parents=True, exist_ok=True)
    args.logs.mkdir(parents=True, exist_ok=True)
    if args.render_dir:
        args.render_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict] = []
    outputs: dict[str, Path] = {}
    for run_idx in range(1, args.runs + 1):
        for mode in modes:
            out_file = None
            if args.render_dir:
                out_file = (args.render_dir / f"{Path(args.model).stem}_{mode}_run{run_idx}.mkv").resolve()
            print(f"[run {run_idx}/{args.runs}] mode={mode} ...", flush=True)
            res = run_one(args, mode, run_idx, out_file)
            results.append(res)
            if out_file and res["returncode"] == 0:
                outputs[mode] = out_file
            status = "OK" if res["returncode"] == 0 else f"FAILED ({res['returncode']})"
            print(
                f"  {status} path={res.get('grid_sampler_resolved')} action={res.get('engine_action')} "
                f"fps={res.get('render_avg_fps')} write_fps={res.get('avg_write_fps')} wall={res.get('wall_s')}s",
                flush=True,
            )

    print_summary(results, modes)
    quality = {}
    if outputs:
        ref_mode = "decomposed" if "decomposed" in outputs else next(iter(outputs))
        ref_path = outputs[ref_mode]
        print(f"\n=== Quality comparison (reference: {ref_mode}) ===")
        for mode, path in outputs.items():
            if mode == ref_mode:
                continue
            diff_png = args.render_dir / f"{mode}_vs_{ref_mode}_worst_diff_x16.png"
            metrics = compare_outputs(ref_path, path, diff_png)
            quality[mode] = {"reference": ref_mode, **metrics}
            print(f"{mode} vs {ref_mode}: {json.dumps(metrics)}")

    if args.json:
        args.json.write_text(
            json.dumps({"args": vars(args), "runs": results, "quality": quality}, indent=2, default=str),
            encoding="utf-8",
        )
        print(f"Wrote {args.json}")
    failed = [r for r in results if r["returncode"] != 0]
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
