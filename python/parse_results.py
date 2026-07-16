import os
import re
import numpy as np

def bd_rate(R1, PSNR1, R2, PSNR2):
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

def parse_log(filename):
    with open(filename, "r") as f:
        content = f.read()
    match = re.search(r'^\s*\d+\s+a\s+([\d\.]+)\s+([\d\.]+)\s+', content, re.MULTILINE)
    if match:
        return float(match.group(1)), float(match.group(2))
    return None, None

def main():
    qps = [22, 27, 32, 37]
    anc_r, anc_p = [], []
    for q in qps:
        r, p = parse_log(f"/home/ywlee/SSD/dev/ECM/out_anchor_qp{q}.log")
        anc_r.append(r)
        anc_p.append(p)
        print(f"Anchor QP {q}: Bitrate {r}, Y-PSNR {p}")
        
    test_r, test_p = [], []
    for q in qps:
        r, p = parse_log(f"/home/ywlee/SSD/dev/ECM/out_test_qp{q}.log")
        test_r.append(r)
        test_p.append(p)
        print(f"Test QP {q}: Bitrate {r}, Y-PSNR {p}")
        
    bd = bd_rate(anc_r, anc_p, test_r, test_p)
    print(f"\nFinal BD-Rate (Y): {bd:.2f}%")

if __name__ == "__main__":
    main()
