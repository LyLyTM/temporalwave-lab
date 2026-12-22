"""Benchmark 8 bảng cho temporalwave-lab. Chạy: python3 -m benchmarks.bench

Bảng chính xác dùng Fraction; bảng Monte Carlo ghi rõ seed/số trial.
"""

from fractions import Fraction

from temporalwave.core import (
    A_STD, PHASORS, U_STD, bank_separation, collision_census,
    fraction_bit_growth, g, horizon, impulse_distinct, lag_address_mc,
    lag_estimate_mse, lag_margin, lag_margin_float, matrix_rank,
    passkey_exact_threshold,
    passkey_mc, penalty_matrix,
)


def table1_impulse():
    print("== 1. Xung đáp ứng, horizon, tính phân biệt của a^k ==")
    for name, a, r in [
        ("(3+4i)/10", g(Fraction(3, 10), Fraction(4, 10)), Fraction(1, 2)),
        ("(27+36i)/50", A_STD, Fraction(9, 10)),
        ("(297+396i)/500", g(Fraction(297, 500), Fraction(396, 500)),
         Fraction(99, 100)),
    ]:
        distinct, sep = impulse_distinct(a, 200)
        print(f"a={name} |a|={float(r):.2f} horizon={horizon(r)} "
              f"a^k phân biệt k=0..200: {distinct}/201 "
              f"khoảng cách min={sep:.3e}")


def table2_folding():
    print("\n== 2. Hạng ma trận phạt = chiều phụ tối thiểu để gấp vào dot ==")
    for kind in ("exp", "linear", "quad", "inv", "linear_causal",
                 "exp_causal"):
        ranks = [matrix_rank(penalty_matrix(n, kind)) for n in (4, 8, 12)]
        print(f"{kind:11s} hạng n=4/8/12: {ranks}")


def table3_lag_addressing():
    print("\n== 3. Địa chỉ hoá độ trễ bằng pha: margin chính xác + nhiễu ==")
    for j in (1, 2, 3, 6):
        min_m, mean_m, exact = lag_margin(PHASORS[:j], 64)
        print(f"J={j} dmax=  64 đỉnh đúng duy nhất {exact}/65 "
              f"margin min={float(min_m):.4f} mean={float(mean_m):.4f} "
              f"(chính xác)")
        fmin, fmean = lag_margin_float(PHASORS[:j], 512)
        print(f"J={j} dmax= 512 margin min={fmin:.4f} mean={fmean:.4f} "
              f"(float)")
    for j in (1, 3, 6):
        acc = lag_address_mc(PHASORS[:j], 512, 0.1, 500, seed=3)
        print(f"J={j} nhiễu sigma=0.1 dmax=512: acc={acc:.3f} (500 trial)")


def table4_passkey():
    print("\n== 4. Passkey: horizon cố định sụp theo độ dài, thích ứng phẳng ==")
    print("ngưỡng chính xác: độ trễ tối đa = gap*H; "
          f"gap=1,H=20 -> {passkey_exact_threshold(Fraction(1), Fraction(20))}")
    for length in (64, 512, 4096, 8192):
        fixed = passkey_mc(length, 20.0, 0.05, 300, seed=5)
        adapt = passkey_mc(length, float(length), 0.05, 300, seed=5)
        print(f"L={length:5d} H=20 cố định acc={fixed:.3f}  "
              f"H=L thích ứng acc={adapt:.3f} (300 trial, sigma=0.05)")


def table5_collisions():
    print("\n== 5. Census va chạm lịch sử: z đầy đủ vs chỉ biên độ ==")
    a = g(Fraction(3, 10), Fraction(4, 10))
    c = collision_census(a, 12, [g(1), g(-1)])
    print(f"alphabet +-1 L=12: {c}")
    c = collision_census(a, 6, [g(1), g(-1), g(0, 1), g(0, -1)])
    print(f"alphabet 4 pha L=6: {c}")
    c = collision_census(A_STD, 10, [g(1), g(-1)])
    print(f"a=(27+36i)/50 alphabet +-1 L=10: {c}")


def table6_lag_mse():
    print("\n== 6. MSE ước lượng token theo độ trễ: pha vs resonator thực ==")
    for name, a in [
        ("|a|=0.5", g(Fraction(3, 10), Fraction(4, 10))),
        ("|a|=0.9", A_STD),
        ("|a|=0.99", g(Fraction(297, 500), Fraction(396, 500))),
    ]:
        for d in (0, 2, 5, 10, 20):
            mp, mr = lag_estimate_mse(a, d, 300)
            print(f"{name} d={d:2d} MSE pha={float(mp):.4g} "
                  f"thực={float(mr):.4g} tỉ lệ={float(mp/mr):.3f}")


def table7_bank():
    print("\n== 7. Tách chữ ký độ trễ của bank resonator ==")
    for j in (1, 2, 3, 6):
        for dmax in (16, 64, 256):
            s = bank_separation(PHASORS[:j], Fraction(9, 10), dmax)
            print(f"J={j} dmax={dmax:4d} khoảng cách chữ ký min={s:.4f}")


def table8_cost():
    print("\n== 8. Chi phí: bit Fraction phình, float đủ, state O(J) vs KV O(L) ==")
    for steps in (50, 200, 1000):
        bits, err = fraction_bit_growth(A_STD, steps, seed=1)
        print(f"bước={steps:5d} bit mẫu số z={bits} sai số float={err:.3e}")
    for length in (512, 8192, 32768):
        print(f"L={length:6d} KV cache ~{length} vector; "
              f"resonator bank J=6: 6 số phức không đổi")


if __name__ == "__main__":
    table1_impulse()
    table2_folding()
    table3_lag_addressing()
    table4_passkey()
    table5_collisions()
    table6_lag_mse()
    table7_bank()
    table8_cost()
