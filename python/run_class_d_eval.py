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

def run_encode(name, qp, use_nn):
    yuv = "/home/ywlee/SSD/dataset/CTC/BQSquare_416x240_60.yuv"
    cfg = "/home/ywlee/SSD/dev/ECM/cfg/encoder_randomaccess_ecm.cfg"
    seq_cfg = "/home/ywlee/SSD/dev/ECM/cfg/per-sequence/BQSquare.cfg"
    out_bin = f"out_bqsquare_{name}_qp{qp}.bin"
    out_log = f"out_bqsquare_{name}_qp{qp}.log"
    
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
    cmd = [
        "/home/ywlee/SSD/dev/ECM/bin/ninja/gcc-13.3/x86_64/release/EncoderApp",
        "-c", cfg,
        "-c", seq_cfg,
        "-i", yuv,
        "-f", "8",  # 8 frames for faster evaluation
        "-q", str(qp),
        "-b", out_bin
    ]
    
    if use_nn:
        cmd.extend([
            "--UseNNME=1",
            "--NNMEMode=1",
            "--NNMEModelPath=/home/ywlee/SSD/dev/NNILIF/checkpoints/min_sad/jit/nnilif16_y_full.jit.pt",
            "--NNMEDevice=0"
        ])
    
    print(f"Started encoding {name} QP {qp}...")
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
    runs = []
    
    # Queue all 8 runs
    for qp in qps:
        runs.append(("anchor", qp, False))
    for qp in qps:
        runs.append(("test", qp, True))
        
    print(f"Starting {len(runs)} encoding runs in parallel...")
    
    results = {}
    
    def worker(args):
        name, qp, use_nn = args
        r, p = run_encode(name, qp, use_nn)
        return (name, qp, r, p)
        
    # Run all 8 encodings concurrently (some will finish instantly due to cache)
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = list(executor.map(worker, runs))
        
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
    print("Class D (BQSquare) 8-frame Comparative Results:")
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
