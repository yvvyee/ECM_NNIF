# yvvyee: analyze the NNME headroom-probe CSV (per fractional-ME block:
# yvvyee: costNN vs costDCTIF). Reports how often the NN filter beats DCTIF at
# yvvyee: the ME stage, overall and split by block size and AMVR (imvShift).
import sys
import csv
from collections import defaultdict


def main(path):
    # yvvyee: accumulators (all blocks)
    tot = 0
    nn_win = dctif_win = tie = 0
    sum_delta = 0.0
    by_size = defaultdict(lambda: [0, 0])   # yvvyee: key -> [count, nn_win]
    by_imv = defaultdict(lambda: [0, 0])
    # yvvyee: fractional-only accumulators (imvShift==0, i.e. genuine half/quarter-pel
    # yvvyee: refinement; excludes AMVR integer/4-pel blocks whose NN==DCTIF ties are degenerate)
    f_tot = f_nn = f_dctif = f_tie = 0
    f_sum_delta = 0.0

    with open(path) as f:
        r = csv.DictReader(f)
        for row in r:
            cn = float(row["costNN"]); cd = float(row["costDCTIF"])
            tot += 1
            sum_delta += (cn - cd)
            if cn < cd:
                nn_win += 1
            elif cn > cd:
                dctif_win += 1
            else:
                tie += 1
            k = f"{row['w']}x{row['h']}"
            by_size[k][0] += 1
            by_size[k][1] += (cn < cd)
            by_imv[row["imvShift"]][0] += 1
            by_imv[row["imvShift"]][1] += (cn < cd)
            if row["imvShift"] == "0":
                f_tot += 1
                f_sum_delta += (cn - cd)
                if cn < cd:
                    f_nn += 1
                elif cn > cd:
                    f_dctif += 1
                else:
                    f_tie += 1

    if tot == 0:
        print("empty CSV"); return
    p = 100.0 / tot
    print(f"[ALL blocks]        n={tot}  NN_win={nn_win*p:.2f}%  DCTIF_win={dctif_win*p:.2f}%  "
          f"tie={tie*p:.2f}%  mean_delta(NN-DCTIF)={sum_delta/tot:.1f}")
    if f_tot:
        fp = 100.0 / f_tot
        print(f"[FRACTIONAL only]   n={f_tot}  NN_win={f_nn*fp:.2f}%  DCTIF_win={f_dctif*fp:.2f}%  "
              f"tie={f_tie*fp:.2f}%  mean_delta(NN-DCTIF)={f_sum_delta/f_tot:.1f}   "
              f"(imvShift==0; ME-stage SATD+lambda*MVD proxy)")
    print("\nby block size (count, NN_win%):")
    for k in sorted(by_size, key=lambda s: -by_size[s][0])[:15]:
        c, w = by_size[k]
        print(f"  {k:>9}  n={c:<7} NN_win={100.0*w/c:.1f}%")
    print("\nby imvShift/AMVR (count, NN_win%):")
    for k in sorted(by_imv):
        c, w = by_imv[k]
        print(f"  imv={k}  n={c:<7} NN_win={100.0*w/c:.1f}%")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "headroom.csv")
