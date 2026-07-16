import os
import subprocess
import re
import numpy as np
from concurrent.futures import ThreadPoolExecutor

def bd_rate(R1, PSNR1, R2, PSNR2):
    """
    Calculate Bjontegaard Delta Rate (BD-Rate)
    R1, PSNR1: Rates and PSNRs of anchor
    R2, PSNR2: Rates and PSNRs of test
    """
    lR1 = np.log(R1)
    lR2 = np.log(R2)
    
    p1 = np.polyfit(PSNR1, lR1, 3)
    p2 = np.polyfit(PSNR2, lR2, 3)
    
    min_psnr = max(min(PSNR1), min(PSNR2))
    max_psnr = min(max(PSNR1), max(PSNR2))
    
    int1 = np.polyint(p1)
    int2 = np.polyint(p2)
    
    avg_exp_diff = (np.polyval(int2, max_psnr) - np.polyval(int2, min_psnr)) - \
                   (np.polyval(int1, max_psnr) - np.polyval(int1, min_psnr))
    
    avg_exp_diff /= (max_psnr - min_psnr)
    
    return (np.exp(avg_exp_diff) - 1) * 100

def get_encoder_path():
    possible_paths = [
        "/home/yvvyee/SSD/dev/ECM/bin/umake/gcc-13.3/x86_64/release/EncoderApp",
        "/home/yvvyee/SSD/dev/ECM/bin/gcc-13.3/x86_64/release/EncoderApp",
        "/home/yvvyee/SSD/dev/ECM/bin/ninja/gcc-13.3/x86_64/release/EncoderApp",
        "/home/yvvyee/SSD/dev/ECM/bin/EncoderApp"
    ]
    for path in possible_paths:
        if os.path.exists(path):
            return path
    # Fallback default
    return possible_paths[0]

def run_encode(name, qp, use_nn):
    yuv = "/home/yvvyee/SSD/dataset/CTC/Tango2_3840x2160_60fps_10bit_420.yuv"
    cfg = "/home/yvvyee/SSD/dev/ECM/cfg/random_access.cfg"
    seq_cfg = "/home/yvvyee/SSD/dev/ECM/cfg/per-sequence/Tango2.cfg"
    out_bin = f"out_tango2_{name}_qp{qp}.bin"
    out_log = f"out_tango2_{name}_qp{qp}.log"
    
    # 1. Check if complete log already exists to reuse results (Caching)
    if os.path.exists(out_log):
        with open(out_log, "r") as f:
            content = f.read()
        match = re.search(r'\s+a\s+([\d\.]+)\s+([\d\.]+)\s+', content)
        if match:
            bitrate = float(match.group(1))
            y_psnr = float(match.group(2))
            print(f"Found completed log for {name} QP {qp}: Bitrate {bitrate}, Y-PSNR {y_psnr}")
            return bitrate, y_psnr
            
    # 2. Run encoding if not completed
    enc_path = get_encoder_path()
    cmd = [
        enc_path,
        "-c", cfg,
        "-c", seq_cfg,
        "-i", yuv,
        "-f", "16",  # 16 frames for evaluation as requested
        "-q", str(qp),
        "-b", out_bin
    ]
    
    if use_nn:
        cmd.extend([
            "--UseNNME=1",
            "--NNMEMode=1",
            "--NNMEModelPath=/home/yvvyee/SSD/dev/NNILIF/checkpoints/min_sad/jit/nnilif16_y_full.jit.pt",
            "--NNMEDevice=0"
        ])
    
    print(f"Started encoding {name} QP {qp} (Frames: 16)...")
    with open(out_log, "w") as f:
        subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
        
    # Extract Bitrate and Y-PSNR
    if not os.path.exists(out_log):
        print(f"Failed to find log file: {out_log}")
        return None, None
        
    with open(out_log, "r") as f:
        content = f.read()
        
    # Format: a   0.0911    42.6687   43.2037   42.8465   42.7937
    match = re.search(r'\s+a\s+([\d\.]+)\s+([\d\.]+)\s+', content)
    if match:
        bitrate = float(match.group(1))
        y_psnr = float(match.group(2))
        print(f"Finished encoding {name} QP {qp}: Bitrate {bitrate}, Y-PSNR {y_psnr}")
        return bitrate, y_psnr
    else:
        print(f"Failed to parse log file: {out_log}")
        return None, None

def main():
    qps = [22, 27, 32, 37]
    
    results = {}
    
    def worker(args):
        name, qp, use_nn = args
        r, p = run_encode(name, qp, use_nn)
        return (name, qp, r, p)
        
    # Hybrid Concurrency Scheduling to drastically save time:
    # 1. Run all CPU-only anchor runs in parallel with limited concurrency (concurrency=2)
    #    since they do not consume any GPU VRAM.
    anchor_runs = [("anchor", qp, False) for qp in qps]
    print(f"Starting 4 anchor encodings in parallel (CPU-only, WPP=4)...")
    with ThreadPoolExecutor(max_workers=2) as executor:
        anchor_futures = list(executor.map(worker, anchor_runs))
        
    # 2. Run all GPU-enabled test runs in parallel with limited concurrency (concurrency=2)
    #    to prevent GPU VRAM OOM error.
    test_runs = [("test", qp, True) for qp in qps]
    print(f"Starting 4 test encodings in parallel (GPU-enabled, max_workers=2)...")
    with ThreadPoolExecutor(max_workers=2) as executor:
        test_futures = list(executor.map(worker, test_runs))
        
    futures = anchor_futures + test_futures
        
    for name, qp, r, p in futures:
        if name not in results:
            results[name] = {}
        results[name][qp] = (r, p)
            
    # Check if any failed
    failed = False
    for name in ["anchor", "test"]:
        for qp in qps:
            if qp not in results.get(name, {}) or results[name][qp][0] is None:
                print(f"Error: Encoding failed for {name} at QP {qp}")
                failed = True
                
    if failed:
        return
        
    anc_rates = [results["anchor"][qp][0] for qp in qps]
    anc_psnrs = [results["anchor"][qp][1] for qp in qps]
    test_rates = [results["test"][qp][0] for qp in qps]
    test_psnrs = [results["test"][qp][1] for qp in qps]
    
    bd = bd_rate(anc_rates, anc_psnrs, test_rates, test_psnrs)
    print("\n" + "=" * 50)
    print("Class A (Tango2) 16-frame Comparative Results:")
    print("=" * 50)
    print(f"{'QP':<5} | {'Anchor Bitrate':<14} | {'Test Bitrate':<12} | {'Anchor PSNR':<11} | {'Test PSNR':<10}")
    print("-" * 60)
    for i, qp in enumerate(qps):
        print(f"{qp:<5} | {anc_rates[i]:<14.2f} | {test_rates[i]:<12.2f} | {anc_psnrs[i]:<11.4f} | {test_psnrs[i]:<10.4f}")
    print("-" * 60)
    print(f"Final Y-BD-Rate: {bd:+.2f}%")
    print("=" * 50)

if __name__ == "__main__":
    main()
