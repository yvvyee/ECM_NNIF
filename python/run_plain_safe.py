import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

ECM_DIR = "/home/yvvyee/data/ecm"
BIN = f"{ECM_DIR}/bin/EncoderApp"
CFG_RA = f"{ECM_DIR}/cfg/encoder_randomaccess_ecm.cfg"
YUV_DIR = f"{ECM_DIR}/dataset/CTC"
EXP_DIR = f"{ECM_DIR}/exp"

def get_seq_name(yuv_file):
    if yuv_file == "RaceHorses_832x480_30.yuv":
        return "RaceHorsesC", "RaceHorsesC"
    elif yuv_file == "RaceHorses_416x240_30.yuv":
        return "RaceHorses", "RaceHorses"
    base = yuv_file.split("_")[0]
    return base, base

def worker(yuv_file, cfg_prefix, exp_seq_name, qp):
    out_dir = f"{EXP_DIR}/RA_{exp_seq_name}/plain/QP{qp}"
    os.makedirs(out_dir, exist_ok=True)
    
    seq_cfg = f"{ECM_DIR}/cfg/per-sequence/{cfg_prefix}.cfg"
    
    cmd = [
        BIN,
        "-c", CFG_RA,
        "-c", seq_cfg,
        f"--InputFile={YUV_DIR}/{yuv_file}",
        f"--BitstreamFile={out_dir}/str.bin",
        f"--ReconFile={out_dir}/rec.yuv",
        f"--QP={qp}"
    ]
    
    log_path = f"{out_dir}/enc.log"
    print(f"Starting {exp_seq_name} QP{qp}...")
    with open(log_path, "w") as f:
        subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    print(f"Finished {exp_seq_name} QP{qp}.")

def main():
    qps = [22, 27, 32, 37]
    jobs = []
    
    if not os.path.exists(YUV_DIR):
        print(f"Directory {YUV_DIR} not found.")
        return

    for yuv_file in os.listdir(YUV_DIR):
        if not yuv_file.endswith(".yuv"):
            continue
        cfg_prefix, exp_seq_name = get_seq_name(yuv_file)
        for qp in qps:
            jobs.append((yuv_file, cfg_prefix, exp_seq_name, qp))
            
    print(f"Total jobs: {len(jobs)}")
    
    # Safely limit concurrency to 16 to prevent 1TB RAM OOM on 4K sequences
    # 16 processes * ~25GB (max per 4K) = 400GB RAM, very safe.
    with ThreadPoolExecutor(max_workers=16) as executor:
        for job in jobs:
            executor.submit(worker, *job)

if __name__ == "__main__":
    main()
