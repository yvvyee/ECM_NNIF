import os
import subprocess
import re
import numpy as np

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
    yuv = "/home/ywlee/SSD/data/ecm_traindump/QP22/yuv/AAdvertisingMassagesBangkokVidevo_3840x2176_25fps_10bit_420.yuv"
    cfg = "/home/ywlee/SSD/dev/ECM/cfg/encoder_randomaccess_ecm.cfg"
    out_bin = f"out_{name}_qp{qp}.bin"
    out_log = f"out_{name}_qp{qp}.log"
    
    cmd = [
        "/home/ywlee/SSD/dev/ECM/bin/ninja/gcc-13.3/x86_64/release/EncoderApp",
        "-c", cfg,
        "-i", yuv,
        "-wdt", "240", "-hgt", "136",
        "-fr", "25",
        "--InputBitDepth=10",
        "-f", "8",  # 8 frames for faster eval
        "-q", str(qp),
        "-b", out_bin
    ]
    
    if use_nn:
        cmd.extend([
            "--UseNNME=1",
            "--NNMEMode=1",
            "--NNMEModelPath=/home/ywlee/SSD/dev/NNILIF/checkpoints/ultimate_jit/ultimate_nnilif_255ch.jit.pt",
            "--NNMEDevice=0"
        ])
    
    print(f"Running {name} QP {qp}...")
    with open(out_log, "w") as f:
        subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
        
    # Extract Bitrate and Y-PSNR
    with open(out_log, "r") as f:
        content = f.read()
        
    # Format: a   0.0911    42.6687   43.2037   42.8465   42.7937
    # Look for "a" at the start of the line at the very end
    match = re.search(r'^a\s+([\d\.]+)\s+([\d\.]+)\s+', content, re.MULTILINE)
    if match:
        bitrate = float(match.group(1))
        y_psnr = float(match.group(2))
        return bitrate, y_psnr
    else:
        print(f"Failed to parse {out_log}")
        return None, None

def main():
    qps = [22, 27, 32, 37]
    
    anc_rates, anc_psnrs = [], []
    for qp in qps:
        r, p = run_encode("anchor", qp, False)
        anc_rates.append(r)
        anc_psnrs.append(p)
        print(f"Anchor QP {qp}: Bitrate {r}, Y-PSNR {p}")
        
    test_rates, test_psnrs = [], []
    for qp in qps:
        r, p = run_encode("test", qp, True)
        test_rates.append(r)
        test_psnrs.append(p)
        print(f"Test QP {qp}: Bitrate {r}, Y-PSNR {p}")
        
    bd = bd_rate(anc_rates, anc_psnrs, test_rates, test_psnrs)
    print(f"\nFinal BD-Rate (Y): {bd:.2f}%")
    
if __name__ == "__main__":
    main()
