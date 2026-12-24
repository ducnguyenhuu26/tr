# Góc xoay của credit: cầu nối giữa lý thuyết và mạng thật

Viết ngày 2026-12-23, trước khi có kết quả nào của đợt chạy bổ sung (FORMULATION 13).
Ký hiệu theo Sections 3–5 của paper. Đây là bản nháp toán, chưa đưa vào paper.

## 0. Ý chính

Theorem 1–2 trong paper trả lời theo **độ sâu L**: xấu nhất là 1/L, hoặc 1/√L nếu không có block nào
chống lại task. Collaborative FF đo được CUE ≥ .75 ở mọi độ sâu, nên hai định lý đó đúng mà không giải thích được con số này.

Lý do: chúng cho phép credit xoay tùy ý. Đại lượng quyết định là **tổng góc xoay ω của credit dọc theo
độ sâu**, còn L chỉ có tác dụng qua ω. Với goodness ‖h‖², credit trực tiếp của lớp j chính là trạng
thái h_j (nhân trọng số cặp). Vì vậy credit chỉ xoay khi trạng thái di chuyển, và phép chia nhánh cho
L^a quyết định trạng thái di chuyển được bao xa.

## 1. Thiết lập

Collaborative FF (g_j = d_j), metric chung M_j = M như Theorem 1–2. Mọi góc và chuẩn lấy theo M.
Đặt S_j = L⁻¹ Σ_{k≥j} a_k và

- ω = Σ_{j<L} ∠(a_j, a_{j+1}): tổng góc xoay của credit (bỏ qua các block có a_j = 0),
- Θ = Σ_{j<L} ∠(S_j, S_{j+1}): tổng góc xoay của credit tích lũy.

## 2. Định lý A (góc xoay thay cho độ sâu)

> (i) Nếu ω < π thì CUE_L ≥ cos²(ω/2), với mọi L và mọi độ lớn của a_j.
>
> (ii) Nếu b_jᵀg_j ≥ 0 với mọi j thì CUE_L ≥ 1/(1+2Θ) ≥ 1/(1+2ω).
>
> (iii) Nếu ‖a_j‖ không đổi và credit xoay đều trong một mặt phẳng, tổng góc ω ≤ 2π, thì
> CUE_L → cos²(ω/4) khi L → ∞.

**Chứng minh (i).** Đường gấp khúc các hướng â_j trên mặt cầu có độ dài ω. Gọi e là trung điểm của nó.
Mọi â_j cách e không quá ω/2 < π/2, nên ⟨a_j, e⟩ ≥ ‖a_j‖cos(ω/2). Đặt ℓ = Σ‖a_j‖, E = Σ‖a_j‖². Khi đó
L‖S_1‖ ≥ ℓ cos(ω/2) và

    2L² 𝒟 = L²‖S_1‖² + E ≥ ℓ² cos²(ω/2) + E,
    2L² Ω = 2 Σ_j ‖a_j‖‖Σ_{k≥j} a_k‖ ≤ 2 Σ_{j≤k} ‖a_j‖‖a_k‖ = ℓ² + E.

Thương của hai vế ít nhất là cos²(ω/2). ∎

**Bản dùng nón (cap).** Chứng minh (i) chỉ cần một hướng e: nếu mọi a_j cách e không quá ϑ < π/2 thì
CUE_L ≥ cos²ϑ, tức **1 − CUE ≤ sin²ϑ**. Bản này chặt hơn khi credit đi răng cưa, vì đường đi ω dài còn nón
vẫn hẹp. Khi đo mạng thật nên dùng ϑ.

**Chứng minh (ii).** Đặt y_j = S_j, v_j = a_j/L = y_j − y_{j+1}, θ_j = ∠(y_j, v_j) ≤ π/2 và
φ_j = ∠(y_j, y_{j+1}). Vì cos θ + sin θ ≥ 1 trên [0, π/2],

    ‖y_j‖‖v_j‖ ≤ y_jᵀv_j + ‖y_j‖‖v_j‖ sin θ_j = y_jᵀv_j + ‖y_j‖‖y_{j+1}‖ sin φ_j,

đẳng thức cuối là hai cách tính diện tích tam giác (0, y_j, y_{j+1}). Paper đã có max‖y_j‖² ≤ 2𝒟 trong
chứng minh Theorem 2. Cộng theo j được Ω ≤ 𝒟 + 2𝒟Θ.

Còn Θ ≤ ω: đặt ψ_j = ∠(a_j, S_j), ψ_L = 0. Góc ngoài của tam giác cho ∠(a_j, S_{j+1}) = φ_j + ψ_j, và bất
đẳng thức tam giác trên mặt cầu cho ∠(a_j, S_{j+1}) ≤ ∠(a_j, a_{j+1}) + ψ_{j+1}. Cộng lại, tổng rút gọn:
Θ + ψ_1 ≤ ω. ∎

**Chứng minh (iii).** Với bước góc φ = ω/L, tổng n vector cuối có độ dài sin(nφ/2)/sin(φ/2) và lệch
(n−1)φ/2 so với credit của block đó. Vậy

    CUE_L = Σ_n sin(nφ/2)cos((n−1)φ/2) / Σ_n sin(nφ/2)
          → ∫₀¹ sin(ωs/2)cos(ωs/2)ds / ∫₀¹ sin(ωs/2)ds = cos²(ω/4). ∎

**Quan hệ với paper.** ω = 2π cho lại đúng Proposition "circle": L sin²(π/2L). Profile hai pha cho ω = π,
đúng chỗ điều kiện ω < π của (i) hỏng, và ở đó CUE ~ 2/L. Vậy hai ví dụ xấu nhất của paper xấu vì chúng
xoay ít nhất nửa vòng, không phải vì chúng sâu.

**Hình học.** Ở giới hạn liên tục với metric chung, đặt ρ = ‖S‖²/2 và σ là hướng của S. Khi đó
Ω = ∫√(ρ'² + 4ρ²|σ'|²), tức độ dài của đường đi trên một mặt nón có góc nhân đôi, còn 𝒟 là khoảng cách từ
đỉnh nón tới điểm cuối. **CUE = khoảng cách / độ dài đường đi: nó đo độ thẳng.** CUE = 1 khi và chỉ khi
credit tích lũy không đổi hướng và không lùi. Cận 1/(1+2Θ) đạt được bởi đường đi thẳng rồi lượn tròn.

## 3. Hệ quả B (số mũ tới hạn của phép chia nhánh)

Giả sử mỗi block làm credit xoay không quá χL^{−a}, với χ không phụ thuộc L, 0 ≤ a ≤ 1.

| Trường hợp | CUE xấu nhất |
|---|---|
| a = 1, χ < π | ≥ cos²(χ/2), **không phụ thuộc độ sâu**, không cần giả thiết về dấu |
| a = 1, χ > π | Θ(1/L) |
| a < 1, block được phép chống task | Θ(1/L) |
| a < 1, không block nào chống task | Θ(max{L^{a−1}, L^{−1/2}}) |

Vậy a = 1 là số mũ tới hạn, và tại đó χ = π là ngưỡng: dưới π thì độ sâu vô hại, trên π thì trường hợp xấu
nhất 1/L quay lại.

**Chứng minh.** Dòng một là (i) với ω ≤ χ. Dòng hai: cho hai nhóm block có credit ngược hướng, bằng nhau về tổng,
nối bằng một đoạn xoay đúng π gồm các credit rất nhỏ; đoạn này chiếm khoảng π/χ < 1 số block, nên S_1 ≈ 0 và
CUE ~ 1/L. Dòng ba: cận dưới là Theorem 1; vòng tròn đi hết 2π chỉ cần bước 2π/L ≤ χL^{−a}, đúng khi L lớn.
Dòng bốn: cận dưới là (ii) với ω ≤ χL^{1−a} cùng Theorem 2. Cận trên: tính từ
block cuối, cho hướng credit xoay đều θ = min(χL^{−a}, L^{−1/2}) theo nửa đường tròn (luôn nằm trong
mức cho phép), tới khi nó vuông góc với S. Lúc đó L‖S‖ ≈ 2/θ. Sau đó đi tiếp
trên quỹ đạo tròn quanh gốc, xoay chậm hơn θ. Mọi block đều đóng góp dương và CUE ≈ 1/(θL) + θ/4. ∎

## 3b. Mệnh đề C (hai chế độ: cùng chiều và ngẫu nhiên)

Viết a_j = a_1 + L^{−a} Σ_{k<j} (μ_k + ξ_k) với ‖μ_k‖ ≤ χ‖a_1‖ (phần cùng chiều) và ξ_k là hiệu martingale,
E‖ξ_k‖² ≤ σ²‖a_1‖² (phần ngẫu nhiên). Khi đó

    E[1 − CUE_L] ≤ 2χ² L^{2−2a} + 8σ² L^{1−2a}.

**Chứng minh.** Đặt δ = max_j ‖a_j − a_1‖/‖a_1‖. Nếu δ < 1 thì mọi a_j cách a_1 một góc có sin ≤ δ, nên
1 − CUE ≤ δ². Nếu δ ≥ 1 thì 1 − CUE < 1 ≤ δ², vì với metric chung 𝒟 > 0. Cuối cùng δ² ≤ 2(χL^{1−a})² +
2L^{−2a} max_j‖Σξ_k‖²/‖a_1‖², và bất đẳng thức Doob cho E max‖Σξ_k‖² ≤ 4Lσ²‖a_1‖². ∎

Đọc kết quả với a = 1: phần ngẫu nhiên mất dần như 1/L, phần cùng chiều giữ nguyên theo độ sâu. Số mũ tới hạn
là **1/2 lúc khởi tạo** (block độc lập) và **1 sau huấn luyện** (block phối hợp chuyển động).

**Vì sao FF thỏa giả thiết.** Với credit của collaborative FF,

    a_{j+1} − a_j = P_jᵀ[ L^{−a} A_{j+1}ᵀ r*_{j+1}  +  L^{−a} · 2D_q f_{j+1} ],

D_q nhân mỗi ví dụ với trọng số cặp có dấu. Số hạng đầu là truyền ngược qua block, số hạng sau là trạng
thái di chuyển. Cả hai mang thừa số L^{−a}. Riêng phần trạng thái bị kiến trúc chặn với **mọi** trọng số:
|GELU(x)| ≤ |x| và LayerNorm có chuẩn ≤ √d, nên ‖f_j‖ ≤ √d cho mỗi ví dụ. Với a = 1, cả mạng chỉ dời
trạng thái được tối đa √d, bằng cỡ ‖h_0‖ sau hiệu chỉnh. Phần truyền ngược không bị chặn như vậy, phải đo.

## 4. Khi metric thay đổi (mạng thật)

Hai phát biểu sau không cần metric chung. Đặt β_{k|j} = ∇_{w_j} của điểm lớp k (trọng số cặp chung), nên
p_j = L⁻¹Σ_{k≥j} β_{k|j} và d_j = β_{j|j}/L.

- **c_j ≥ min_{k≥j} cos ∠(β_{k|j}, β_{j|j})** nếu mọi góc này ≤ π/2 (chiếu từng số hạng lên d_j, rồi dùng
  ‖p_j‖ ≤ L⁻¹Σ‖β_{k|j}‖). Do đó CUE không nhỏ hơn cos của góc lớn nhất giữa điểm của chính block và một
  điểm phía sau.
- Nếu không block nào chống task: CUE ≥ 1/(1+ΠΘ̃), với Θ̃ = Σ∠(p_j, p_j − d_j) và
  Π = max_j ‖p_j‖‖p_j − d_j‖/𝒟. Metric chung cho Π ≤ 2.

## 5. Đối chiếu với dữ liệu đã có (thăm dò, làm sau khi thấy số)

**5.1 Hai chế độ của Mệnh đề C, trên mạng thật.** Collaborative FF, a = 1, số mũ của 1 − CUE theo L:

| Epoch | CIFAR-10 (5 seed) | Fashion-MNIST (3 seed) | CIFAR-100 (3 seed) |
|---|---|---|---|
| 0 | −0.78 | −0.77 | −0.77 |
| 1 | +0.13 | +0.16 | +0.13 |
| 50 | +0.07 | +0.07 | +0.13 |

Lúc khởi tạo, 1 − CUE = B + A(L−1)/L² khớp mọi độ sâu với sai số tương đối ≤ 5%, với A = .116, .100, .120 và
B = .0008, .0007, .0009. Một epoch huấn luyện là đủ để chuyển chế độ.

**5.2 Hình dạng theo block.** Từ epoch 5, góc lệch arccos c_j tăng gần tuyến tính theo số block phía sau
(r = .98–.997 ở epoch 50). So hai mô hình cùng một tham số, cos tuyến tính (tầm thường) và góc tuyến tính:
sai số .043 với .013 trên CIFAR-100 (L = 64), .040 với .026 trên Fashion-MNIST, nhưng .0174 với .0166 trên
CIFAR-10. **Trên CIFAR-10 hai mô hình không phân biệt được.**

**5.3 Đo trực tiếp góc xoay** (digits, rộng 64, 10 epoch, LR 3, **hai seed**, riêng L = 32 một seed; ϑ trong metric của
block 1; số liệu ở `docs/turning_pilot.csv`):

| | L | ϑ khởi tạo | ϑ sau train | CUE collaborative | CUE khi biết trạng thái sau |
|---|---|---|---|---|---|
| a = 1 | 4 / 8 / 16 / 32 | .25 / .20 / .15 / .12 | .50 / .56 / .56 / .57 | .91 / .89 / .89 / .89 | .94 / .92 / .92 / .93 |
| a = 1/2 | 4 / 8 / 16 / 32 | .45 / .50 / .52 / .52 | .53 / .71 / .82 / .91 | .87 / .81 / .79 / .77 | .94 / .91 / .90 / .90 |
| a = 0 | 4 / 8 / 16 / 32 | .70 / .94 / 1.13 / 1.26 | .64 / .86 / .96 / 1.09 | .82 / .68 / .64 / .57 | .90 / .85 / .79 / .78 |

Mọi cận ở mục 2 và 4 đều giữ. Lúc khởi tạo, ϑ co lại theo L ở a = 1, gần như đứng yên ở a = 1/2 và tăng ở a = 0:
đúng số mũ tới hạn 1/2 của Mệnh đề C. Sau huấn luyện, ϑ bão hòa ở a = 1 và tăng theo L ở a < 1.

**5.4 CUE và task loss.** CUE định nghĩa trên T, nên phải so với T, không phải accuracy. Loss validation ở
epoch 50 trừ loss của BP (×10⁻³, khoảng tin cậy 95%, 5 seed, CIFAR-10):

| L | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|
| Collaborative | 4 ± 12 | 16 ± 7 | 14 ± 4 | 17 ± 7 | 17 ± 6 |
| Ranking | 9 ± 8 | 30 ± 5 | 36 ± 7 | 43 ± 5 | 47 ± 7 |

Qua 10 ô (luật × độ sâu), tương quan hạng giữa 1 − CUE và khoảng cách loss là .84. Nhưng cả hai đều tăng theo
độ sâu, nên phải tách độ sâu ra. Xét chênh lệch loss ranking − collaborative và chênh lệch CUE collaborative − ranking
theo từng cặp seed (25 cặp):

| Epoch | Gộp mọi độ sâu | Trong cùng độ sâu | p hoán vị (trong độ sâu) |
|---|---|---|---|
| 10 | .65 | **−.56** | .04 |
| 50 | .93 | .70 | < .001 |

Dấu đổi theo epoch, nên **chưa được viết là CUE dự đoán loss**. Trên CIFAR-100, loss của ranking kém dần theo độ sâu
dù hai CUE gần bằng nhau: ở đó khoảng cách không đến từ CUE.

## 6. Chỗ lý thuyết CHƯA giải thích được

1. **Metric không chung.** Nhìn mọi credit bằng metric của block 1 thì CUE là .92–.95 ở a = 1/2 và .84–.93 ở a = 0,
   trong khi CUE thật là .77–.91 và .57–.85. Vậy với a < 1, một phần lớn mất mát đến từ metric đổi theo độ sâu: block
   đầu lệch nhiều lại được cập nhật mạnh hơn. Định lý A chặn góc của credit, **không** dự đoán được cả CUE.
2. Công thức cos²(ω/4) khớp khi ω lấy từ c_1, nhưng ω đó (1.32 rad ở a = 1, L = 16) khác góc xoay đo trực
   tiếp (1.01 đầu–cuối, 1.55 theo đường đi). Chỉ nên dùng nó làm mô hình mô tả.
3. Các cận khá lỏng trên mạng thật (ví dụ 1/(1+ΠΘ̃) là .19–.50 so với CUE .75–.89).
4. LR được chọn riêng cho từng ô, nên mục 5.4 là tương quan, không phải nhân quả.
5. Kết quả 5.3 ở L = 32 chỉ có một seed, và riêng chế độ khởi tạo ở a = 1/2 mới thấy trên mạng nhỏ.

## 7. Bậc thang bốn luật học: trả lời thẳng câu hỏi trong tiêu đề

| Luật | Block j nhận gì | Bỏ qua |
|---|---|---|
| Ranking | không gì | trọng số chung, trạng thái sau, truyền ngược |
| Collaborative | một số mỗi cặp: q(m̄) | trạng thái sau, truyền ngược |
| **Tail credit** (mới) | thêm một vector mỗi ví dụ: Σ_k h_k | truyền ngược |
| BP | toàn bộ | – |

Tail credit thay r*_j bằng Σ_{k≥j} r*_k rồi vẫn chỉ đi qua K_jᵀ của chính block. Block j lấy tổng H = Σ_k h_k được
phát một lần, trừ tổng các trạng thái trước nó (đã có sẵn khi đi xuôi). Không cần backprop. Nếu A_j = 0 thì nó
trùng BP. Mỗi bậc sửa đúng một nguyên nhân, nên hiệu CUE giữa hai bậc liền nhau ở **cùng checkpoint** đo nguyên nhân đó.

Trong pilot 5.3, sau huấn luyện, trạng thái di chuyển chiếm 27–34% phần mất phối hợp ở a = 1, 45–59% ở
a = 1/2 và 30–59% ở a = 0. Phần còn lại là truyền ngược. CUE của tail credit cao hơn collaborative ở cả 42 trạng
thái đã đo. Đây mới là hai seed trên dữ liệu nhỏ, và chưa huấn luyện mạng nào bằng tail credit.

## 8. Dự đoán ghi trước cho đợt chạy S1

Ghi ngày 2026-12-23, chưa thấy kết quả S1 nào, nhưng đã thấy pilot digits. Quy tắc ở FORMULATION 13 không đổi.

| | Dự đoán (collaborative FF) | Sai nếu |
|---|---|---|
| D1 | Khởi tạo: số mũ của 1 − CUE theo L nằm trong [−1, −.5] ở a = 1, trong [−.25, .5] ở a = 1/2, và lớn hơn nữa ở a = 0 | ngoài khoảng, hoặc sai thứ tự |
| D2 | Epoch 50: CUE giảm từ L = 4 đến L = 64 ở a = 1/2 và a = 0 nhiều hơn ở a = 1 | không nhiều hơn |
| D3 | Qua 9 ô (a, L), CUE giảm theo độ dài đường đi L^{1−a}: Spearman ≤ −.8 | > −.8 |
| D4 | ϑ của block 1 đổi dưới .1 rad từ L = 16 đến 64 ở a = 1, và tăng ở a < 1 | ngược lại |
| D5 | CUE của tail credit cao hơn collaborative ở mọi ô, chênh nhiều hơn khi a < 1 | có ô ngược |

D1–D3 đọc từ `credit.csv`. D4–D5 đo trên checkpoint đã lưu (epoch 50), không cần train lại:

    python scripts/measure_turning.py --root ROOT --data DATA --out ROOT/turning.csv --stages s1_inv s1_sqrt s1_none

ϑ là cột `turning_cap`, CUE của tail credit là `tail_cue`. Script tự dừng nếu CUE tính lại lệch hơn 0.001 so với
CUE ghi lúc train.

## 9. Liên quan cần trích dẫn

- Li & Papyan, *Residual Alignment* (NeurIPS 2023, arXiv 2401.09018): trạng thái của ResNet cách đều trên một
  đường thẳng, giá trị kỳ dị của Jacobian tỉ lệ nghịch với độ sâu. Đây là phiên bản thực nghiệm của "credit xoay ít".
- Các bài về chia nhánh 1/L và 1/√L trong ResNet sâu (Sander et al. 2022 đã có trong paper) cần tra thêm.

Mới tra nhanh, chưa thấy ai chặn độ khớp gradient cục bộ bằng góc xoay của credit. **Chưa đủ để tuyên bố là mới.**

## 10. Chấm dự đoán (2026-12-24, sau khi thấy kết quả S1)

Mục 8 không sửa sau khi có kết quả, nhưng cũng **chưa được commit trước đó**, nên không có mốc thời gian độc lập.
Trong paper không gọi các dự đoán này là đăng ký trước. Quy tắc ở FORMULATION 13 thì đã push trước (commit b0f1711).

| | Kết quả (collaborative, 5 seed) | |
|---|---|---|
| D1 | số mũ của 1 − CUE lúc khởi tạo: −.74 (a = 1), +.11 (a = 1/2), +.23 (a = 0) | đúng |
| D2 | CUE giảm từ L = 4 đến 64: .017 ± .006, .124 ± .016, .203 ± .046 | đúng |
| D3 | Spearman qua 9 ô: −.96 | đúng |
| D4 | S1: ϑ từ L = 16 đến 64 đổi .014 ± .042 (a = 1), .111 ± .062 (a = 1/2), .893 ± .206 (a = 0) | **đúng** |
| D5 | Đúng ở 8/9 ô; ở a = 0, L = 64 tail credit thấp hơn: −.056 ± .077 | **sai** |

Quy tắc chính của FORMULATION 13: độ dốc log CUE theo log L ở a = 1/2 là −.059 ± .008, thấp hơn a = 1 (−.007 ± .003)
một lượng .052 ± .009. Kết luận theo quy tắc: phối hợp bị độ sâu giới hạn khi không chia nhánh cho L.
Cố định LR (lưới, 1 seed, epoch 10), độ dốc ở a = 1/2 âm và thấp hơn a = 1 ở cả 10 LR.

D4 và D5 đo sau khi luật ở FORMULATION 14 đã push (commit 177a68f). Trên R1: D4 giữ ở a = 1 (Fashion-MNIST
.026 ± .057, CIFAR-100 .041 ± .031); ở a = 1/2 ϑ tăng .125 ± .157 và .098 ± .021, nên trên Fashion-MNIST chưa rõ.
D5 sai trên CIFAR-100 ở a = 1 (chênh từ −.001 đến −.005). Số đầy đủ: `paper_figs/tables_confirm.txt`.
