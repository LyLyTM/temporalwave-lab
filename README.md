# temporalwave-lab — cộng hưởng phức tắt dần, pha và horizon phụ thuộc truy vấn

Mô phỏng chính xác các cơ chế của decoder không positional embedding dùng
resonator phức tắt dần + attention biên độ/pha + phạt khoảng cách horizon
phụ thuộc đầu vào, lấy cảm hứng từ abstract
[arXiv:2612.34766](https://arxiv.org/abs/2612.34766v1) (Temporal Wave
Intelligence, nộp 21/12/2026). **Chỉ đọc abstract, chưa đọc toàn văn** —
mô hình dưới đây là tái dựng tường minh, số liệu là của mô phỏng này,
không phải của bài báo.

## Mô hình

Resonator vô hướng phức `z_t = a·z_{t-1} + x_t` với `a` Gauss-hữu tỉ
(`Fraction` cho phần thực/ảo), `|a| = r < 1`, `arg a = θ`. Chuẩn của lab:
`a = (27+36i)/50` (`r = 0,9`, `θ = atan(4/3)`), phasor đơn vị `(3+4i)/5`,
bank 6 phasor đơn vị hữu tỉ từ bộ ba Pythagore. Điểm attention pha
`Re[conj(q)·k]`; phạt khoảng cách `-d/H(q)` horizon phụ thuộc truy vấn;
ablation bỏ pha giữ chỉ biên độ `|z|` hoặc phần thực; baseline phạt cố
định kiểu ALiBi. Census nhỏ dùng số học chính xác, Monte Carlo ghi rõ
seed/số trial. Thư viện chuẩn thuần.

## Phát hiện chính (benchmark 8 bảng, ~13 giây; 19 test)

- **Một pha đơn độc aliasing gần như hoà, bank pha mới địa chỉ hoá được độ
  trễ**: điểm pha `cos((d-d*)θ)` có đỉnh duy nhất đúng tại `d*` mọi
  `d* ≤ 64` nhưng margin nhỏ nhất chỉ 0,0001 (mean 0,0040) — nhiễu
  σ=0,1 ở `dmax=512` độ chính xác chọn đúng độ trễ chỉ 3,2%. Bank
  J=3 phasor margin min 0,184 (dmax=64) / 0,052 (512), J=6 margin
  0,391 / 0,274 và độ chính xác dưới cùng nhiễu 95,8%. Pha là cơ chế
  *địa chỉ hoá độ trễ tuỳ ý* (đỉnh nội tại tại `d*>0`) mà phạt tuyến
  tính đơn điệu kiểu ALiBi không bao giờ có — nhưng phải nhiều tần số,
  một resonator một góc thì không đủ.
- **Chữ ký tắt dần không địa chỉ hoá được độ trễ xa, pha chuẩn hoá thì
  được**: khoảng cách chữ ký `(r^d u_j^d)` nhỏ nhất sụp 0,505 (J=6,
  dmax=16) → 0,0032 (64) → ~0 (256) vì mọi chữ ký đều tắt về 0; tách
  biên độ khỏi pha (chuẩn hoá phasor) giữ margin 0,274 ở dmax=512.
  Đây là lý do q/k phải dựng từ biên độ *và* pha riêng, không dùng
  trạng thái thô.
- **Gấp phạt khoảng cách vào dot product: đúng với đa thức/mũ, sai với
  1/(1+d), và mask nhân quả phá hạng thấp**: hạng ma trận phạt trên mọi
  cặp (chiều phụ tối thiểu) là exp 1, tuyến tính 2, bậc hai 3,
  `1/(1+|d|)` hạng đầy đủ n=4/8/12 — phạt horizon `-d/H(q)` gấp chính
  xác bằng một chiều phụ vì `1/H(q)` nằm phía q (kiểm 200 trường hợp
  Fraction). Nhưng nhúng mask nhân quả vào ma trận làm hạng tuyến tính
  thành n-1 và exp thành n: đẳng thức gấp chỉ đúng trên cặp được phép,
  mask phải áp riêng ngoài dot product.
- **Horizon cố định sụp theo độ dài, horizon thích ứng phẳng**: ngưỡng
  chính xác độ trễ truy hồi tối đa = `gap·H`. Passkey nhiễu σ=0,05:
  H=20 cố định độ chính xác 0,320 (L=64) → 0,030 (512) → 0,000 (8192);
  H=L thích ứng giữ 0,973 → 0,933 → 0,877. Phạt cố định kiểu ALiBi là
  trần độ dài cứng, không phải suy giảm mềm.
- **Bỏ pha mất thông tin đếm được chính xác**: census mọi lịch sử,
  trạng thái đầy đủ z đơn ánh tuyệt đối (4096/4096 lịch sử alphabet ±1
  L=12; 4096/4096 alphabet 4 pha L=6) trong khi chỉ biên độ `|z|²` còn
  đúng một nửa (2048) / một phần tư (1024) giá trị phân biệt, va chạm
  tối đa 2 / 4 lịch sử một giá trị. Phần thực giữ toàn bộ ở alphabet ±1
  nhưng chỉ 3072/4096 ở alphabet 4 pha.
- **Pha giảm MSE ước lượng token theo độ trễ khoảng một nửa**: bộ ước
  lượng khớp pha `Re[conj(a^d)z]/|a|^{2d}` so resonator thực cùng `|a|`
  (công thức chính xác đối chiếu vét cạn 256 lịch sử): tỉ lệ MSE
  0,45–0,53 ở `|a|=0,9`, ~0,49 ở `|a|=0,99`, và 0,14–0,34 ở độ trễ nhỏ
  khi `|a|=0,5` — giao thoa lệch pha tự triệt tiêu một phần. Nhưng MSE
  tuyệt đối vẫn nổ theo độ trễ (d=20, |a|=0,9: 186) vì token mới hơn
  lấn át: một trạng thái tắt dần duy nhất không nhớ xa hơn horizon
  `1/(1-r)` bất kể pha, pha chỉ làm sạch *trong* horizon.
- **Chi phí**: `a^k` phân biệt tuyệt đối k=0..200 mọi r nhưng khoảng
  cách min sụp theo r (0,030 ở r=0,99; 6,7e-10 ở r=0,9); mẫu số
  Fraction của z phình ~5,6 bit/bước (5639 bit sau 1000 bước) trong khi
  sai số float vẫn ~1e-15 — số học chính xác chỉ để kiểm chứng, chạy
  thật dùng float. State bank J=6 là 6 số phức không đổi theo L, so KV
  cache tăng tuyến tính.

## Chạy

```bash
python3 -m unittest discover -s tests   # 19 test
python3 -m benchmarks.bench             # 8 bảng, ~13 giây
```

## English summary

Exact-arithmetic simulation of damped complex resonators with
phase-coherent attention and input-dependent distance horizons
(reconstruction from the abstract of arXiv:2612.34766 only). Findings:
a single phase aliases almost to a tie (min margin 0.0001, 3.2%
lag-addressing accuracy under noise) while a bank of 6 rational phasors
keeps margin 0.274 at lag 512 and 95.8% accuracy; damped signatures
collapse for far lags but normalized phase does not; polynomial/exponential
distance penalties fold exactly into the dot product (rank 1/2/3) while
1/(1+d) is full rank and embedding the causal mask destroys low rank;
fixed horizons collapse with length (passkey 0.32 → 0.00 from L=64 to
8192) while adaptive horizons stay flat; dropping phase loses exactly
half (binary alphabet) to three quarters (4-phase alphabet) of distinct
history states; phase-matched lag estimation halves MSE versus a real
resonator of the same modulus but cannot beat the 1/(1-r) memory horizon.

## Giấy phép

MIT — xem `LICENSE`.
