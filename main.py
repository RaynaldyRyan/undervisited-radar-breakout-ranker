"""Undervisited Radar entry.

Reads one snapshot of game records and writes a ranked shortlist of the
eligible games (visits < 25000) most likely to reach 100000 visits within
30 days. The score is an ensemble of two regularized logistic models over
mechanistic features: recent level versus the daily rate required to reach
100k, log-growth slopes (shrunk by history length), duration-limited
30-day projections, launch/spike shape, favorites/session staying power,
and platform drift estimated from established games. The number of picks
is chosen by maximizing the expected pass rate over the score bars under
the predicted probabilities; a strongly negative platform drift (a week
where nothing breaks out) yields an empty list.
"""

import json
import math
import os
import statistics as st
import sys

FEATS = ['lvl3', 'lvlL', 's_a7', 's_full', 'g_ep', 'r33', 's_last3', 's_trim', 'margin', 'margin_ep', 'margin_trim', 'p30', 'p14', 'p7d', 'ptrim', 'fav', 'sess_log', 'dsr_log', 'new3', 'new7', 'alen', 'postpeak', 'peakshare', 'firstshare', 'day1share', 'peak_decay', 'spike', 'cv', 'visits_log', 'headroom', 'drift_est', 'est_ratio', 'drift_x_margin', 'drift_x_lvl', 'drift_x_new7', 'new_x_first', 'new_x_slope', 'new_x_lvl', 'new_x_rise', 'new_x_stay', 'stay', 'margin_x_stay', 'p14_x_stay', 'ptrim_x_stay', 'pk_age', 'greq', 's_full_s', 's_a7_s', 'g_ep_s', 'margin_s', 'margin_ep_s', 'p14_s', 'ptrim_s', 'is1', 'is1_x_lvl', 'is1_x_stay', 'is1_x_staylvl', 'lvl_x_alen', 'new_x_slope_s', 'margin_s_x_stay', 'drift_x_margin_s']
DROP_B = ('fav', 'sess_log', 'stay')
IDX_B = [i for i, f in enumerate(FEATS) if f not in DROP_B]
NEW3_IDX = FEATS.index('new3')
# Games released within 3 days have very noisy slopes and levels; the
# fitted ensemble overrates them, so their logit is shifted down
# (chosen by leave-one-snapshot-out validation on the practice set).
NEW3_LOGIT_SHIFT = 1.2

A_B = -4.86852
A_W = [0.113609,0.154711,-0.171624,0.170713,0.0733488,-0.124921,0.0995073,-0.130702,-0.0769925,0.135179,-0.0386484,0.0690667,0.0862573,0.106315,0.154628,0.237621,0.190237,0.000815749,-0.0758484,-0.0333913,0.0851093,0.166418,-0.140686,-0.118446,-0.00687811,0.302284,-0.380489,-0.288301,0.146735,-0.127751,0.363786,0.11341,0.200823,-0.00714415,0.250662,-0.10815,-0.11766,0.0727863,-0.0166688,0.076445,0.242978,-0.0345913,0.137215,0.222977,0.0328628,-0.149607,0.263376,-0.148058,0.144378,-0.0374218,0.186017,0.0769914,0.105819,0.127979,0.0742164,0.268214,0.0168497,0.105412,-0.0755824,0.00342154,0.101054]
A_MU = [-3.29554,-3.29954,0.0152917,0.0159856,0.0178957,0.016126,0.010281,0.0136043,-0.158722,-0.156118,-0.16041,-2.78031,-3.11309,-3.24855,-2.99085,0.0524672,2.45989,3.57277,0.0954839,0.165161,11.9316,0.665732,0.205903,0.651652,0.126543,-0.525684,0.486298,0.294106,8.06029,0.246005,-0.00104295,0.0738521,0.00685071,0.00346584,-0.00340418,0.143746,-0.00038213,-0.37216,-0.00694846,0.466645,2.87792,-0.449425,-8.88527,-8.52317,5.4628,0.174014,0.0133745,0.0128054,0.0149674,-0.161208,-0.159046,-3.15084,-3.06289,0.0223656,-0.054736,0.0639175,-0.157482,-2.96067,-0.000514983,-0.459009,0.0057943]
A_SD = [1.59132,1.57934,0.151009,0.100175,0.10506,0.211081,0.296894,0.141769,0.182802,0.144612,0.173022,2.9495,2.26858,1.892,2.52303,0.029847,0.620091,1.58174,0.293882,0.371326,4.02776,0.223249,0.183199,0.318459,0.168407,0.628855,0.661332,0.329076,1.31499,0.255202,0.0184698,0.195658,0.0436896,0.0675556,0.0734647,0.330813,0.0681012,0.937192,0.154419,1.09903,0.787892,0.564809,7.17853,7.90311,4.71219,0.0791573,0.0711214,0.11923,0.0758635,0.15527,0.122545,2.14612,2.34017,0.147869,0.396267,0.440735,1.1857,1.83952,0.035369,0.484572,0.0404967]

B_B = -4.78551
B_W = [0.129812,0.168677,-0.14966,0.166964,0.0725228,-0.0994502,0.0999449,-0.113351,-0.0535851,0.141232,-0.0188708,0.0939034,0.110783,0.128145,0.171779,-0.00504767,-0.0611872,-0.0765627,0.12355,0.176177,-0.176919,-0.100655,-0.0334043,0.307347,-0.360505,-0.287463,0.153165,-0.10218,0.366012,0.107562,0.18711,-0.0125808,0.212227,-0.148837,-0.104838,0.0962814,-0.0227406,0.260558,-0.0287548,-0.0165854,0.15521,0.0203069,-0.161761,0.255161,-0.127211,0.139914,-0.0152173,0.191105,0.0960574,0.124332,0.0720387,0.0892597,0.333604,-0.0442202,0.108663,-0.0649788,-0.055443,0.0872879]
B_MU = [-3.29554,-3.29954,0.0152917,0.0159856,0.0178957,0.016126,0.010281,0.0136043,-0.158722,-0.156118,-0.16041,-2.78031,-3.11309,-3.24855,-2.99085,3.57277,0.0954839,0.165161,11.9316,0.665732,0.205903,0.651652,0.126543,-0.525684,0.486298,0.294106,8.06029,0.246005,-0.00104295,0.0738521,0.00685071,0.00346584,-0.00340418,0.143746,-0.00038213,-0.37216,-0.00694846,0.466645,-0.449425,-8.88527,-8.52317,5.4628,0.174014,0.0133745,0.0128054,0.0149674,-0.161208,-0.159046,-3.15084,-3.06289,0.0223656,-0.054736,0.0639175,-0.157482,-2.96067,-0.000514983,-0.459009,0.0057943]
B_SD = [1.59132,1.57934,0.151009,0.100175,0.10506,0.211081,0.296894,0.141769,0.182802,0.144612,0.173022,2.9495,2.26858,1.892,2.52303,1.58174,0.293882,0.371326,4.02776,0.223249,0.183199,0.318459,0.168407,0.628855,0.661332,0.329076,1.31499,0.255202,0.0184698,0.195658,0.0436896,0.0675556,0.0734647,0.330813,0.0681012,0.937192,0.154419,1.09903,0.564809,7.17853,7.90311,4.71219,0.0791573,0.0711214,0.11923,0.0758635,0.15527,0.122545,2.14612,2.34017,0.147869,0.396267,0.440735,1.1857,1.83952,0.035369,0.484572,0.0404967]

DRIFT_GATE = -0.0165
W = [1.0 / math.log2(i + 1) for i in range(1, 11)]
CUM = [0.0] + [sum(W[:i]) for i in range(1, 11)]


def slope_intercept(ys):
    n = len(ys)
    if n < 2:
        return 0.0, (ys[0] if ys else 0.0)
    mx = (n - 1) / 2
    my = sum(ys) / n
    den = sum((i - mx) ** 2 for i in range(n))
    b = sum((i - mx) * (y - my) for i, y in enumerate(ys)) / den if den else 0.0
    return b, my - b * mx


def lslope(vals):
    return slope_intercept([math.log1p(max(0.0, v)) for v in vals])[0]


def greq_calc(level, need):
    level = max(level, 1.0)
    if level * 30 >= need:
        return 0.0
    lo, hi = 0.0, 1.5
    for _ in range(50):
        mid = (lo + hi) / 2
        s = level * ((1 + mid) * ((1 + mid) ** 30 - 1) / mid)
        if s < need:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def proj_dur(level, g, need, dur):
    g = max(-0.2, min(0.35, g))
    level = max(level, 0.5)
    total = 0.0
    cur = level
    for t in range(1, 31):
        if t <= dur:
            cur = level * ((1 + g) ** t)
        total += cur
    return math.log(max(total, 1.0) / need)


def week_feats(games):
    est = [g for g in games if g["visits"] >= 25000]
    drift_est = st.median([lslope(g["daily_visits"]) for g in est]) if est else 0.0

    def tot(gs, a, b):
        return sum(sum(g["daily_visits"][a:b]) for g in gs)

    n = len(games[0]["daily_visits"]) if games else 14
    k = min(3, n // 2) if n >= 2 else 1
    est_ratio = math.log((tot(est, n - k, n) + 1) / (tot(est, 0, k) + 1)) if est else 0.0
    return drift_est, est_ratio


def game_feats(g, wf):
    dv = [float(x) for x in g["daily_visits"]]
    v = float(g["visits"])
    need = 100000.0 - v
    req = need / 30.0
    fav = g["favorites"] / max(1.0, v)
    sess = float(g["avg_session_min"])
    dsr = int(g["days_since_release"])
    nz = [i for i, x in enumerate(dv) if x > 0]
    act = dv[nz[0]:] if nz else [0.0]
    alen = len(act)
    a3 = act[-3:]
    a7 = act[-7:]
    last3a = sum(a3) / len(a3)
    last7a = sum(a7) / len(a7)
    last1 = act[-1]
    if alen >= 2:
        b_full, a_full = slope_intercept([math.log1p(x) for x in act])
    else:
        b_full, a_full = 0.0, math.log1p(act[0])
    s_full = b_full
    s_a7 = lslope(a7) if len(a7) >= 3 else s_full
    s_last3 = lslope(a3) if len(a3) >= 2 else 0.0
    level_fit = max(math.expm1(a_full + b_full * (alen - 1)) if alen >= 2 else last1, 0.0)
    level = 0.5 * (last3a + level_fit)
    if alen >= 6:
        g_ep = (math.log(max(sum(act[-3:]) / 3, 0.5)) - math.log(max(sum(act[:3]) / 3, 0.5))) / (alen - 3)
        r33 = math.log(max(sum(act[-3:]) / 3, 0.5) / max(sum(act[-6:-3]) / 3, 0.5)) / 3.0
    else:
        g_ep = s_full
        r33 = s_full
    if len(a7) >= 4:
        mx = max(a7)
        trimmed = [x for x in a7 if x != mx] or a7
        s_trim = lslope(trimmed) if len(trimmed) >= 3 else s_a7
    else:
        s_trim = s_a7
    sh = alen / (alen + 2.5)
    s_full_s = s_full * sh
    s_a7_s = s_a7 * sh
    g_ep_s = g_ep * sh
    s_trim_s = s_trim * sh
    gr = greq_calc(level, need)
    margin = s_a7 - gr
    margin_ep = g_ep - gr
    margin_trim = s_trim - gr
    margin_s = s_a7_s - gr
    margin_ep_s = g_ep_s - gr
    lvl3 = math.log1p(last3a) - math.log(req)
    lvlL = math.log1p(level) - math.log(req)
    p30 = proj_dur(level, s_a7, need, 30)
    p14 = proj_dur(level, s_a7, need, 14)
    p7d = proj_dur(level, s_a7, need, 7)
    ptrim = proj_dur(level, s_trim, need, 21)
    p14_s = proj_dur(level, s_a7_s, need, 14)
    ptrim_s = proj_dur(level, s_trim_s, need, 21)
    peak = max(act)
    pk_i = act.index(peak)
    postpeak = last3a / max(peak, 1.0)
    peakshare = peak / max(1.0, sum(act))
    firstshare = act[0] / max(peak, 1.0)
    day1share = act[0] / max(1.0, sum(act))
    peak_decay = math.log(max(last1, 0.5) / max(peak, 1.0))
    med7 = st.median(a7) if a7 else 0.0
    spike = math.log(max(max(a7) / max(med7, 1.0), 1.0))
    cv = (st.pstdev(a7) / last7a) if last7a > 0 and len(a7) > 1 else 0.0
    drift_est, est_ratio = wf
    new3 = 1.0 if dsr <= 3 else 0.0
    new7 = 1.0 if dsr <= 7 else 0.0
    is1 = 1.0 if dsr == 1 else 0.0
    stay = min(fav * 8 + math.log(max(sess, 0.1)), 4.5)
    rise = math.log(max(last1, 0.5) / max(act[0], 0.5)) if alen >= 2 else 0.0
    f = dict(
        lvl3=lvl3, lvlL=lvlL, s_a7=s_a7, s_full=s_full, g_ep=g_ep, r33=r33,
        s_last3=s_last3, s_trim=s_trim, margin=margin, margin_ep=margin_ep,
        margin_trim=margin_trim, p30=p30, p14=p14, p7d=p7d, ptrim=ptrim,
        fav=fav, sess_log=math.log(max(sess, 0.1)), dsr_log=math.log(dsr),
        new3=new3, new7=new7, alen=float(alen), postpeak=postpeak,
        peakshare=peakshare, firstshare=firstshare, day1share=day1share,
        peak_decay=peak_decay, spike=spike, cv=cv, visits_log=math.log1p(v),
        headroom=v / 25000.0, drift_est=drift_est, est_ratio=est_ratio,
        drift_x_margin=drift_est * margin * 10, drift_x_lvl=drift_est * lvlL,
        drift_x_new7=drift_est * new7 * 10, new_x_first=new7 * firstshare,
        new_x_slope=new7 * s_full, new_x_lvl=new7 * lvl3, new_x_rise=new7 * rise,
        new_x_stay=new7 * stay, stay=stay, margin_x_stay=margin * stay,
        p14_x_stay=p14 * stay, ptrim_x_stay=ptrim * stay,
        pk_age=float(alen - 1 - pk_i), greq=gr, s_full_s=s_full_s,
        s_a7_s=s_a7_s, g_ep_s=g_ep_s, margin_s=margin_s, margin_ep_s=margin_ep_s,
        p14_s=p14_s, ptrim_s=ptrim_s, is1=is1, is1_x_lvl=is1 * lvlL,
        is1_x_stay=is1 * stay, is1_x_staylvl=is1 * stay * lvlL,
        lvl_x_alen=lvlL * min(alen, 14) / 14.0, new_x_slope_s=new7 * s_full_s,
        margin_s_x_stay=margin_s * stay, drift_x_margin_s=drift_est * margin_s * 10,
    )
    return [f[k] for k in FEATS]


def logit_of(w, b, mu, sd, xs):
    z = b
    for wi, mui, sdi, xi in zip(w, mu, sd, xs):
        z += wi * (xi - mui) / sdi
    return z


def breakout_prob(xs):
    za = logit_of(A_W, A_B, A_MU, A_SD, xs)
    zb = logit_of(B_W, B_B, B_MU, B_SD, [xs[i] for i in IDX_B])
    z = 0.5 * (za + zb)
    if xs[NEW3_IDX] == 1.0:
        z -= NEW3_LOGIT_SHIFT
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def utility_k(ps):
    # Conditioned on at least one breakout: the drift gate has already
    # excluded weeks where nothing breaks out.
    m = len(ps)
    suf = [None] * (m + 1)
    suf[m] = [1.0] + [0.0] * 10
    for i in range(m - 1, -1, -1):
        prev = suf[i + 1]
        cur = [0.0] * 11
        p = ps[i]
        for t in range(11):
            cur[t] += prev[t] * (1 - p)
            cur[min(t + 1, 10)] += prev[t] * p
        suf[i] = cur
    best_k = 0
    best_u = -1.0
    for k in range(0, 11):
        if k > m:
            break
        tail = suf[k]
        u = 0.0
        for mask in range(1 << k):
            prob = 1.0
            num = 0.0
            c = 0
            for i in range(k):
                if mask >> i & 1:
                    prob *= ps[i]
                    num += W[i]
                    c += 1
                else:
                    prob *= (1 - ps[i])
            if prob < 1e-12:
                continue
            for t in range(11):
                if tail[t] < 1e-12:
                    continue
                total = c + t
                if total == 0:
                    continue
                s = 0.0 if k == 0 else num / CUM[max(k, min(total, 10))]
                u += prob * tail[t] * ((s >= 0.2) + (s >= 0.4) + (s >= 0.6)) / 3.0
        if k > 0:
            u += 0.005
        if u > best_u + 1e-9:
            best_u = u
            best_k = k
    return best_k


def solve(snap):
    games = snap.get("games", [])
    wf = week_feats(games)
    if wf[0] < DRIFT_GATE:
        return []
    scored = []
    for g in games:
        if g["visits"] >= 25000:
            continue
        xs = game_feats(g, wf)
        scored.append((g["id"], breakout_prob(xs)))
    scored.sort(key=lambda t: (-t[1], t[0]))
    ps = [p for _, p in scored]
    k = utility_k(ps)
    return [gid for gid, _ in scored[:k]]


def run_case(in_path, out_path):
    with open(in_path, "r", encoding="utf-8-sig") as fh:
        snap = json.load(fh)
    ranked = solve(snap)
    text = json.dumps({"ranked": ranked}) + "\n"
    if out_path is None:
        sys.stdout.write(text)
        return
    parent = os.path.dirname(out_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(text)


def main():
    in_dir = "/input"
    if os.path.isdir(in_dir):
        names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
        if names:
            for name in names:
                cid = name[:-3]
                run_case(os.path.join(in_dir, name), os.path.join("/output", cid + ".out"))
            return
    if len(sys.argv) >= 3:
        run_case(sys.argv[1], sys.argv[2])
    elif len(sys.argv) == 2:
        run_case(sys.argv[1], None)
    else:
        sys.stdout.write(json.dumps({"ranked": []}) + "\n")


if __name__ == "__main__":
    main()
