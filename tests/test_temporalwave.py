import math
import random
import unittest
from fractions import Fraction

from temporalwave.core import (
    A_STD, PHASORS, U_STD, bank_separation, collision_census, fold_poly_score,
    fold_score, fraction_bit_growth, g, gabs2, gconj, gmul, gpow, horizon,
    impulse_distinct, lag_address_mc, lag_estimate_mse, lag_margin,
    lag_scores, matrix_rank, passkey_exact_threshold, passkey_mc,
    penalty_matrix, run_resonator,
)


class TestGaussRational(unittest.TestCase):
    def test_std_modulus_and_phasor(self):
        self.assertEqual(gabs2(A_STD), Fraction(81, 100))  # |a| = 9/10
        self.assertEqual(gabs2(U_STD), Fraction(1))
        for u in PHASORS:
            self.assertEqual(gabs2(u), Fraction(1))

    def test_horizon(self):
        self.assertEqual(horizon(Fraction(9, 10)), Fraction(10))
        self.assertEqual(horizon(Fraction(1, 2)), Fraction(2))
        self.assertEqual(horizon(Fraction(99, 100)), Fraction(100))

    def test_impulse_response_exact(self):
        # một xung đơn vị: z_k = a^k, |z_k|^2 = (81/100)^k
        states = run_resonator(A_STD, [g(1)] + [g(0)] * 9)
        for k, z in enumerate(states):
            self.assertEqual(z, gpow(A_STD, k))
            self.assertEqual(gabs2(z), Fraction(81, 100) ** k)

    def test_powers_all_distinct(self):
        distinct, sep = impulse_distinct(A_STD, 120)
        self.assertEqual(distinct, 121)
        self.assertGreater(sep, 0.0)


class TestFolding(unittest.TestCase):
    def test_linear_penalty_folds_exactly(self):
        rng = random.Random(7)
        for _ in range(200):
            q = [Fraction(rng.randint(-5, 5), rng.randint(1, 4))
                 for _ in range(3)]
            k = [Fraction(rng.randint(-5, 5), rng.randint(1, 4))
                 for _ in range(3)]
            d = rng.randrange(0, 500)
            slope = Fraction(1, rng.randint(1, 64))  # 1/H(q)
            direct, folded = fold_score(q, k, d, slope)
            self.assertEqual(direct, folded)

    def test_poly_penalty_folds_exactly(self):
        rng = random.Random(11)
        for _ in range(100):
            q = [Fraction(rng.randint(-3, 3)) for _ in range(2)]
            k = [Fraction(rng.randint(-3, 3)) for _ in range(2)]
            i, j = rng.randrange(50), rng.randrange(50)
            coeffs = [Fraction(0), Fraction(-1, 10), Fraction(-1, 100)]
            direct, folded = fold_poly_score(q, k, i, j, coeffs)
            self.assertEqual(direct, folded)

    def test_penalty_ranks(self):
        # hạng = số chiều phụ tối thiểu để gấp vào dot product
        for n in (4, 8, 12):
            self.assertEqual(matrix_rank(penalty_matrix(n, "linear")), 2)
            self.assertEqual(matrix_rank(penalty_matrix(n, "quad")), 3)
            self.assertEqual(matrix_rank(penalty_matrix(n, "exp")), 1)
            self.assertEqual(matrix_rank(penalty_matrix(n, "inv")), n)
            # mask nhân quả nhúng vào ma trận phá hạng thấp: gấp chỉ đúng
            # trên các cặp được phép, mask phải áp riêng
            self.assertEqual(
                matrix_rank(penalty_matrix(n, "linear_causal")), n - 1)
            self.assertEqual(
                matrix_rank(penalty_matrix(n, "exp_causal")), n)


class TestLagAddressing(unittest.TestCase):
    def test_single_phasor_peak_but_tiny_margin(self):
        scores = lag_scores([U_STD], 5, 64)
        self.assertEqual(scores[5], Fraction(1))
        self.assertEqual(max(range(65), key=lambda d: scores[d]), 5)
        min_m, mean_m, exact = lag_margin([U_STD], 64)
        self.assertEqual(exact, 65)
        self.assertLess(float(min_m), 0.001)  # aliasing gần như hoà

    def test_bank_margin_grows(self):
        m1, _, _ = lag_margin(PHASORS[:1], 128)
        m3, _, e3 = lag_margin(PHASORS[:3], 128)
        m6, _, e6 = lag_margin(PHASORS[:6], 128)
        self.assertLess(m1, m3)
        self.assertLess(m3, m6)
        self.assertEqual(e3, 129)
        self.assertEqual(e6, 129)
        self.assertGreater(float(m6), 0.2)

    def test_alibi_cannot_peak_interior(self):
        # phạt tuyến tính đơn điệu theo d: argmax luôn ở d=0 (gần nhất)
        for slope in (Fraction(1, 100), Fraction(1, 2), Fraction(2)):
            scores = [-slope * d for d in range(65)]
            self.assertEqual(max(range(65), key=lambda d: scores[d]), 0)

    def test_bank_beats_single_under_noise(self):
        acc1 = lag_address_mc(PHASORS[:1], 128, 0.1, 300, seed=3)
        acc6 = lag_address_mc(PHASORS[:6], 128, 0.1, 300, seed=3)
        self.assertGreater(acc6, acc1 + 0.3)
        self.assertGreater(acc6, 0.9)


class TestPasskeyHorizon(unittest.TestCase):
    def test_exact_threshold(self):
        self.assertEqual(
            passkey_exact_threshold(Fraction(1), Fraction(20)), Fraction(20))
        self.assertEqual(
            passkey_exact_threshold(Fraction(1, 2), Fraction(20)),
            Fraction(10))

    def test_fixed_horizon_collapses_adaptive_flat(self):
        fixed = passkey_mc(1024, 20.0, 0.05, 200, seed=5)
        adapt = passkey_mc(1024, 1024.0, 0.05, 200, seed=5)
        self.assertLess(fixed, 0.2)
        self.assertGreater(adapt, 0.8)


class TestCollisions(unittest.TestCase):
    def test_binary_alphabet(self):
        a = g(Fraction(3, 10), Fraction(4, 10))
        c = collision_census(a, 10, [g(1), g(-1)])
        self.assertEqual(c["histories"], 1024)
        self.assertEqual(c["distinct_z"], 1024)       # z đầy đủ đơn ánh
        self.assertEqual(c["distinct_amp2"], 512)     # biên độ mất nửa
        self.assertEqual(c["distinct_re"], 1024)

    def test_quaternary_alphabet(self):
        a = g(Fraction(3, 10), Fraction(4, 10))
        alpha = [g(1), g(-1), g(0, 1), g(0, -1)]
        c = collision_census(a, 6, alpha)
        self.assertEqual(c["distinct_z"], 4096)
        self.assertEqual(c["distinct_amp2"], 1024)    # mất factor 4
        self.assertEqual(c["max_collision_amp"], 4)


class TestLagEstimate(unittest.TestCase):
    def test_mse_formula_vs_brute_force(self):
        a = A_STD
        length = 8
        r2 = gabs2(a)
        for d in range(length):
            total = Fraction(0)
            for n in range(2 ** length):
                toks = [g(1 if (n >> t) & 1 else -1) for t in range(length)]
                z = run_resonator(a, toks)[-1]
                est = gmul(gconj(gpow(a, d)), z)[0] / (r2 ** d)
                total += (est - toks[length - 1 - d][0]) ** 2
            mse_phase, _ = lag_estimate_mse(a, d, length - 1)
            self.assertEqual(total / 2 ** length, mse_phase)

    def test_phase_beats_real_same_modulus(self):
        for d in range(0, 21):
            mp, mr = lag_estimate_mse(A_STD, d, 200)
            self.assertLess(mp, mr)
            self.assertLess(float(mp / mr), 0.65)


class TestBankAndCost(unittest.TestCase):
    def test_bank_separation(self):
        s1 = bank_separation(PHASORS[:1], Fraction(9, 10), 64)
        s6 = bank_separation(PHASORS[:6], Fraction(9, 10), 64)
        self.assertGreater(s6, s1)

    def test_fraction_bits_grow_float_stays_close(self):
        bits, err = fraction_bit_growth(A_STD, 200, seed=1)
        self.assertGreater(bits, 100)      # mẫu số phình theo bước
        self.assertLess(err, 1e-12)        # float vẫn đủ chính xác


if __name__ == "__main__":
    unittest.main()
