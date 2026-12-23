"""Edge rule on THICK metal (0.2 um, real corners) under a grounded cover, checked with the boundary elements of bem.py. Homogeneous medium.

    python docs/ideas/edge_rule/thick_metal/cover_test.py      # about 15 minutes

Columns: exact share (integral of sigma^2 over all faces); every face grown (exact form, no constant); edges grown x ln(l/T)/pi; the same
plus the cover term t |d ln C / dH|. With the cut-off at T/300 (Martinis 2022, Eq. 25) instead of T, multiply the edge column by
(ln(l/T) + ln 300) / ln(l/T): see results.txt.
"""
import sys, numpy as np; sys.path.insert(0, __import__("os").path.dirname(__file__)); from bem import solve
T = 0.2; t = 1.0                                       # metal thickness 0.2 um; layer thickness 1 (shares come out per um of layer)
print("gap  width cover | exact share | all faces grown | edges grown x ln/pi | edges + cover term")
for g, w in ((10, 60), (30, 150), (90, 150), (30, 400)):
    for H in (None, 200, 50, 20, 5):
        r = solve(g / 2, w, T, H); C = r["C"]; exact = t * r["s2"] / C           # energy of the layer / total energy (both halve)
        d = 2e-3
        up, dn = solve(g / 2 - d, w + 2 * d, T + 2 * d, None if H is None else H - d), solve(g / 2 + d, w - 2 * d, T - 2 * d, None if H is None else H + d)
        grow_all = t * (up["C"] - dn["C"]) / (2 * d) / C
        lu, ld = solve(g / 2 - d, w + 2 * d, T, H), solve(g / 2 + d, w - 2 * d, T, H)
        lat = (lu["C"] - ld["C"]) / (2 * d) / C
        edge = t * lat * np.log(min(g, w) / T) / np.pi
        cover = 0.0
        if H is not None:
            cu, cd = solve(g / 2, w, T, H + d), solve(g / 2, w, T, H - d); cover = t * abs(cu["C"] - cd["C"]) / (2 * d) / C
        print(f"{g:3d} {w:5d} {str(H):>5s} | {exact:.5f} | {grow_all:.5f} ({grow_all/exact:5.3f}) | {edge:.5f} ({edge/exact:5.3f}) | {edge+cover:.5f} ({(edge+cover)/exact:5.3f})", flush=True)
