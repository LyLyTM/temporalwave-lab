"""Cộng hưởng phức tắt dần + attention pha/horizon — tái dựng tường minh.

Chỉ đọc abstract arXiv:2612.34766 (Temporal Wave Intelligence), chưa đọc
toàn văn. Mô hình ở đây là tái dựng của lab này, không phải của bài báo:

- Resonator vô hướng phức ``z_t = a z_{t-1} + x_t`` với ``a`` Gauss-hữu tỉ
  (``Fraction`` cho phần thực/ảo), ``|a| = r < 1``, ``arg a = theta``.
- Điểm attention pha: ``Re[conj(q) k]`` với q/k dựng từ biên độ/pha trạng
  thái; phạt khoảng cách ``-d / H(q)`` horizon phụ thuộc truy vấn gấp đúng
  vào dot product bằng thêm chiều.
- Ablation bỏ pha: chỉ giữ biên độ ``|z|`` hoặc phần thực ``Re z``.
- Baseline phạt cố định kiểu ALiBi: ``score = match - m * d``.

Mọi census nhỏ dùng số học chính xác ``Fraction``; Monte Carlo dùng float
với seed cố định và được ghi rõ là lấy mẫu.
"""

from __future__ import annotations

import math
import random
from collections import Counter
from fractions import Fraction

# ---------------------------------------------------------------- Gauss-hữu tỉ

G = tuple[Fraction, Fraction]  # (re, im)


def g(re, im=0) -> G:
    return (Fraction(re), Fraction(im))


def gadd(u: G, v: G) -> G:
    return (u[0] + v[0], u[1] + v[1])


def gmul(u: G, v: G) -> G:
    return (u[0] * v[0] - u[1] * v[1], u[0] * v[1] + u[1] * v[0])


def gconj(u: G) -> G:
    return (u[0], -u[1])


def gabs2(u: G) -> Fraction:
    return u[0] * u[0] + u[1] * u[1]


def gpow(u: G, k: int) -> G:
    out = g(1)
    for _ in range(k):
        out = gmul(out, u)
    return out


def gscale(u: G, s: Fraction) -> G:
    return (u[0] * s, u[1] * s)


# Resonator chuẩn của lab: |a| = 9/10, arg = atan(4/3) ~ 53,13 độ.
A_STD: G = g(Fraction(27, 50), Fraction(36, 50))
# Phasor đơn vị hữu tỉ cùng góc: (3+4i)/5.
U_STD: G = g(Fraction(3, 5), Fraction(4, 5))
# Bank phasor đơn vị hữu tỉ (bộ ba Pythagore) cho địa chỉ hoá độ trễ.
PHASORS: list[G] = [
    g(Fraction(3, 5), Fraction(4, 5)),
    g(Fraction(5, 13), Fraction(12, 13)),
    g(Fraction(8, 17), Fraction(15, 17)),
    g(Fraction(20, 29), Fraction(21, 29)),
    g(Fraction(9, 41), Fraction(40, 41)),
    g(Fraction(12, 37), Fraction(35, 37)),
]


def run_resonator(a: G, tokens: list[G]) -> list[G]:
    """Trạng thái sau mỗi token: z_t = a z_{t-1} + x_t, z_{-1} = 0."""
    z = g(0)
    out = []
    for x in tokens:
        z = gadd(gmul(a, z), x)
        out.append(z)
    return out


def horizon(r: Fraction) -> Fraction:
    """Tổng trọng số bộ nhớ sum_k r^k = 1/(1-r): chân trời hiệu dụng."""
    return Fraction(1) / (1 - r)


def impulse_distinct(a: G, kmax: int) -> tuple[int, float]:
    """Số giá trị phân biệt của a^k (k=0..kmax) chính xác + khoảng cách
    Euclid nhỏ nhất giữa hai lũy thừa (float)."""
    powers = [g(1)]
    for _ in range(kmax):
        powers.append(gmul(powers[-1], a))
    distinct = len(set(powers))
    pts = [(float(p[0]), float(p[1])) for p in powers]
    best = math.inf
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            d = math.hypot(pts[i][0] - pts[j][0], pts[i][1] - pts[j][1])
            best = min(best, d)
    return distinct, best


# ------------------------------------------------- gấp phạt khoảng cách vào dot

def fold_score(q: list[Fraction], k: list[Fraction], d: int,
               slope: Fraction) -> tuple[Fraction, Fraction]:
    """score = q.k - slope*d gấp thành dot product mở rộng.

    q' = (q, slope), k' = (k, -d) nên q'.k' = q.k - slope*d chính xác.
    slope = 1/H(q) phụ thuộc truy vấn vẫn gấp được vì nó nằm phía q.
    Trả về (score trực tiếp, score đã gấp)."""
    direct = sum(qi * ki for qi, ki in zip(q, k)) - slope * d
    folded = sum(qi * ki for qi, ki in zip(q, k)) + slope * (-d)
    return direct, folded


def fold_poly_score(q: list[Fraction], k: list[Fraction], i: int, j: int,
                    coeffs: list[Fraction]) -> tuple[Fraction, Fraction]:
    """Phạt đa thức theo d=i-j: sum_p c_p (i-j)^p gấp bằng p+1 chiều.

    (i-j)^p khai triển nhị thức thành tổng hạng tử tách i/j, nên phạt bậc
    p cần đúng p+1 chiều phụ. coeffs[p] là hệ số của d^p (phụ thuộc q).
    Trả về (trực tiếp, đã gấp qua khai triển)."""
    d = i - j
    direct = sum(qi * ki for qi, ki in zip(q, k)) + sum(
        c * d ** p for p, c in enumerate(coeffs))
    folded = sum(qi * ki for qi, ki in zip(q, k))
    for p, c in enumerate(coeffs):
        for s in range(p + 1):
            folded += c * math.comb(p, s) * i ** (p - s) * (-j) ** s
    return direct, folded


def matrix_rank(mat: list[list[Fraction]]) -> int:
    """Hạng chính xác trên Q bằng khử Gauss Fraction."""
    m = [row[:] for row in mat]
    rows, cols = len(m), len(m[0])
    rank = 0
    for col in range(cols):
        piv = next((r for r in range(rank, rows) if m[r][col] != 0), None)
        if piv is None:
            continue
        m[rank], m[piv] = m[piv], m[rank]
        pv = m[rank][col]
        m[rank] = [x / pv for x in m[rank]]
        for r in range(rows):
            if r != rank and m[r][col] != 0:
                f = m[r][col]
                m[r] = [x - f * y for x, y in zip(m[r], m[rank])]
        rank += 1
        if rank == rows:
            break
    return rank


def penalty_matrix(n: int, kind: str) -> list[list[Fraction]]:
    """Ma trận phạt M[i][j] = f(i-j) trên mọi cặp, hoặc bản nhân quả.

    Hạng của M trên mọi cặp = số chiều phụ tối thiểu để gấp f vào dot
    product (mask nhân quả áp riêng trong attention). Bản '*_causal' đặt
    0 khi j>i ngay trong ma trận: mask phá cấu trúc hạng thấp.
    kind: 'linear' -d, 'quad' -d^2, 'exp' (1/2)^d, 'inv' 1/(1+|d|),
    'linear_causal', 'exp_causal'."""
    M = []
    for i in range(n):
        row = []
        for j in range(n):
            d = i - j
            if kind == "inv":
                row.append(Fraction(1, 1 + abs(d)))
            elif kind == "linear":
                row.append(Fraction(-d))
            elif kind == "quad":
                row.append(Fraction(-d * d))
            elif kind == "exp":
                row.append(Fraction(1, 2) ** d)
            elif kind == "linear_causal":
                row.append(Fraction(-d) if d >= 0 else Fraction(0))
            elif kind == "exp_causal":
                row.append(Fraction(1, 2) ** d if d >= 0 else Fraction(0))
            else:
                raise ValueError(kind)
        M.append(row)
    return M


# ------------------------------------------------------- địa chỉ hoá độ trễ pha

def lag_scores(phasors: list[G], d_star: int, dmax: int) -> list[Fraction]:
    """Điểm pha cho ứng viên độ trễ d: trung bình Re[u_j^{d-d*}] chính xác.

    u_j đơn vị nên Re[u^{d-d*}] = Re[conj(u^{d*}) u^d] = cos((d-d*)theta_j).
    Đỉnh duy nhất tại d=d* nếu các pha không aliasing."""
    powers = []
    for u in phasors:
        pw = [g(1)]
        for _ in range(dmax):
            pw.append(gmul(pw[-1], u))
        powers.append(pw)
    out = []
    for d in range(dmax + 1):
        total = Fraction(0)
        for pw in powers:
            if d >= d_star:
                total += pw[d - d_star][0]
            else:
                total += pw[d_star - d][0]  # cos chẵn
        out.append(total / len(phasors))
    return out


def lag_margin(phasors: list[G], dmax: int) -> tuple[Fraction, Fraction, int]:
    """(margin nhỏ nhất, margin trung bình, số d* có đỉnh duy nhất đúng)
    trên mọi d* trong [0, dmax], chính xác Fraction."""
    margins = []
    exact = 0
    for d_star in range(dmax + 1):
        scores = lag_scores(phasors, d_star, dmax)
        best = max(range(dmax + 1), key=lambda d: scores[d])
        if best == d_star and scores.count(scores[d_star]) == 1:
            exact += 1
        second = max(scores[d] for d in range(dmax + 1) if d != d_star)
        margins.append(scores[d_star] - second)
    return min(margins), sum(margins) / len(margins), exact


def lag_margin_float(phasors: list[G], dmax: int) -> tuple[float, float]:
    """Margin địa chỉ hoá độ trễ bản float (cho dmax lớn, nơi Fraction
    mẫu số phình): điểm chỉ phụ thuộc hiệu d-d* nên một bảng cos dùng
    chung mọi d*. Trả (min, mean) trên mọi d*."""
    thetas = [math.atan2(float(u[1]), float(u[0])) for u in phasors]
    table = [sum(math.cos(k * t) for t in thetas) / len(thetas)
             for k in range(dmax + 1)]
    margins = []
    for d_star in range(dmax + 1):
        second = max(table[abs(d - d_star)]
                     for d in range(dmax + 1) if d != d_star)
        margins.append(1.0 - second)
    return min(margins), sum(margins) / len(margins)


def lag_address_mc(phasors: list[G], dmax: int, sigma: float,
                   trials: int, seed: int) -> float:
    """Độ chính xác chọn đúng độ trễ khi điểm cộng nhiễu Gauss sigma
    (float, seed cố định)."""
    thetas = [math.atan2(float(u[1]), float(u[0])) for u in phasors]
    rng = random.Random(seed)
    ok = 0
    for _ in range(trials):
        d_star = rng.randrange(dmax + 1)
        best_d, best_s = -1, -math.inf
        for d in range(dmax + 1):
            s = sum(math.cos((d - d_star) * t) for t in thetas) / len(thetas)
            s += rng.gauss(0.0, sigma)
            if s > best_s:
                best_s, best_d = s, d
        ok += best_d == d_star
    return ok / trials


# ------------------------------------------------------------- passkey + horizon

def passkey_exact_threshold(gap: Fraction, horizon_h: Fraction) -> Fraction:
    """Độ trễ tối đa còn truy hồi được: match thắng phạt d/H iff d < gap*H.

    gap = chênh điểm nội dung giữa khóa thật và distractor tốt nhất."""
    return gap * horizon_h


def passkey_mc(length: int, horizon_h: float, sigma: float,
               trials: int, seed: int) -> float:
    """Passkey: một vị trí khóa điểm nội dung 1, còn lại 0, cộng nhiễu
    Gauss sigma mỗi vị trí; điểm = nội dung - độ_trễ/H. Trả tỉ lệ chọn
    đúng vị trí khóa (float, seed cố định)."""
    rng = random.Random(seed)
    ok = 0
    for _ in range(trials):
        p = rng.randrange(length)
        best_j, best_s = -1, -math.inf
        for j in range(length):
            content = 1.0 if j == p else 0.0
            s = content + rng.gauss(0.0, sigma) - (length - 1 - j) / horizon_h
            if s > best_s:
                best_s, best_j = s, j
        ok += best_j == p
    return ok / trials


# ------------------------------------------------------------ census va chạm

def collision_census(a: G, length: int, alphabet: list[G]) -> dict:
    """Liệt kê mọi lịch sử token, đếm số trạng thái phân biệt theo z đầy đủ,
    |z|^2 (chỉ biên độ) và Re z (bỏ pha một nửa). Chính xác Fraction."""
    powers = [g(1)]
    for _ in range(length):
        powers.append(gmul(powers[-1], a))
    cz: Counter = Counter()
    camp: Counter = Counter()
    cre: Counter = Counter()
    total = len(alphabet) ** length
    for n in range(total):
        z = g(0)
        m = n
        for t in range(length):
            x = alphabet[m % len(alphabet)]
            m //= len(alphabet)
            z = gadd(z, gmul(x, powers[length - 1 - t]))
        cz[z] += 1
        camp[gabs2(z)] += 1
        cre[z[0]] += 1
    return {
        "histories": total,
        "distinct_z": len(cz),
        "distinct_amp2": len(camp),
        "distinct_re": len(cre),
        "max_collision_amp": max(camp.values()),
    }


# ------------------------------------------------- ước lượng token theo độ trễ

def lag_estimate_mse(a: G, d: int, lmax: int) -> tuple[Fraction, Fraction]:
    """MSE chính xác khi ước lượng token x_d (độ trễ d, token +-1 độc lập)
    từ trạng thái cuối z = sum_l a^l x_l.

    Bộ ước lượng pha: Re[conj(a^d) z] / |a|^{2d}; nhiễu giao thoa từ độ
    trễ l có hệ số Re[a^{l-d}]/|a|^{2d} * ... rút gọn thành
    (|a|^{l-d} cos((l-d)theta)) với dấu; bình phương kỳ vọng cộng dồn.
    Bộ ước lượng resonator thực cùng |a|: hệ số |a|^{l-d} không có cos.
    Trả (MSE pha, MSE thực) cắt tại lmax (đuôi l>lmax không đáng kể khi
    |a|<1 và được ghi rõ ở benchmark)."""
    r2 = gabs2(a)  # r^2 hữu tỉ
    # cos(k theta) = Re[u^k], u = a/r; tính qua Re[a^k]/r^k bằng Fraction:
    # hệ số giao thoa bình phương = r^{2(l-d)} cos^2((l-d)theta)
    #                             = Re[a^{|l-d|}]^2 / r^{2d}  (kiểm: |l-d|=k,
    # Re[a^k]=r^k cos(k theta) nên Re[a^k]^2/r^{2d}=r^{2k-2d}cos^2, mà
    # r^{2(l-d)} = r^{2k} hoặc r^{-2k} tuỳ dấu — hai trường hợp khác nhau,
    # xử lý riêng dưới đây.)
    mse_phase = Fraction(0)
    mse_real = Fraction(0)
    powers = [g(1)]
    for _ in range(max(d, lmax) + 1):
        powers.append(gmul(powers[-1], a))
    for l in range(lmax + 1):
        if l == d:
            continue
        if l > d:  # token cũ hơn: hệ số r^{l-d} cos((l-d)theta)
            k = l - d
            coeff2 = powers[k][0] ** 2  # = r^{2k} cos^2(k theta)
            mse_phase += coeff2
            mse_real += r2 ** k
        else:  # token mới hơn: hệ số r^{l-d} cos((l-d)theta), r^{l-d}=1/r^{d-l}
            k = d - l
            # cos^2(k theta)/r^{2k} = Re[a^k]^2 / r^{4k}
            coeff2 = powers[k][0] ** 2 / (r2 ** (2 * k))
            mse_phase += coeff2
            mse_real += Fraction(1) / (r2 ** k)
    return mse_phase, mse_real


# ------------------------------------------------------------ bank resonator

def bank_separation(phasors: list[G], r: Fraction, dmax: int) -> float:
    """Khoảng cách Euclid nhỏ nhất giữa chữ ký độ trễ s(d) = (r^d u_j^d)_j
    cho d=0..dmax (float). Chữ ký càng tách, độ trễ càng phân biệt được
    dưới nhiễu."""
    sigs = []
    for d in range(dmax + 1):
        vec = []
        for u in phasors:
            p = gpow(u, d)
            vec.append(float(r) ** d * float(p[0]))
            vec.append(float(r) ** d * float(p[1]))
        sigs.append(vec)
    best = math.inf
    for i in range(len(sigs)):
        for j in range(i + 1, len(sigs)):
            dist = math.sqrt(sum((x - y) ** 2
                                 for x, y in zip(sigs[i], sigs[j])))
            best = min(best, dist)
    return best


# ------------------------------------------------------------- chi phí chính xác

def fraction_bit_growth(a: G, steps: int, seed: int) -> tuple[int, float]:
    """Chạy resonator chính xác với token +-1 ngẫu nhiên: (số bit mẫu số
    lớn nhất của z sau `steps` bước, sai số float so với chính xác)."""
    rng = random.Random(seed)
    tokens = [g(rng.choice([1, -1])) for _ in range(steps)]
    z = run_resonator(a, tokens)[-1]
    bits = max(z[0].denominator.bit_length(), z[1].denominator.bit_length())
    af = complex(float(a[0]), float(a[1]))
    zf = 0j
    for x in tokens:
        zf = af * zf + float(x[0])
    err = abs(zf - complex(float(z[0]), float(z[1])))
    return bits, err
