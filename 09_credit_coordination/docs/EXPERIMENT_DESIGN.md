# Thiết kế thực nghiệm cho Section 6

Ngày 2026-12-21. **Đã duyệt**, khóa thành v1.2 (`FORMULATION.md` mục 12). Căn theo bản paper hiện tại (`main.tex` rev 11,
`sec_setup_theory.tex` rev 6). Ngưỡng và quy tắc quyết định chính thức nằm ở mục 12.5 của spec.

## 1. Câu chuyện Section 6 phải kể

Paper hỏi: *mỗi block dùng được bao nhiêu phần descent sẵn có, và phần mất đi đâu?*
Lý thuyết trả lời cho trường hợp xấu nhất. Thực nghiệm phải trả lời cho mạng **đã train**.

| | Câu hỏi | Claim trong paper | Bằng chứng | Vị trí |
|---|---|---|---|---|
| RQ1 | Cùng độ đa dạng tín hiệu, CUE có thể khác nhau tới đâu? | Prop. 3, Thm. 1–2 | mạng dựng sẵn, tính chính xác | Fig. 2 |
| RQ2 | FF đã train mất bao nhiêu descent khi sâu dần? | câu hỏi mở đầu abstract | G2 | Table 1, Fig. 3a |
| RQ3 | Mất vì trọng số cục bộ hay vì phối hợp? | đóng góp 1, Prop. 1–2 | G2, **cùng checkpoint** | Fig. 3b–c |
| RQ4 | Phần còn lại là xung đột hay căn hướng yếu? | Thm. 2, đóng góp 2 | G2, theo từng block | Fig. 4 |
| RQ5 | Learning rate theo block có sửa được không? | Thm. 3, đóng góp 3 | G4 | Table 3 |
| RQ6 | CUE có ứng với mức giảm loss thật không? | App. B.9 | G3 | Fig. 5 |
| RQ7 | Kết luận có giữ ở dữ liệu và kiến trúc khác? | tính tổng quát | G5, G6 | Table 2 |

Paper tham khảo (BREED) xếp mục 6 theo thứ tự: bảng chính, bảng mở rộng, một hình kiểm chứng
lý thuyết, rồi các hình soi cơ chế và một bảng ablation nhỏ. Mỗi mục con trả lời đúng một câu hỏi
và gắn với một bảng hoặc hình. Ta giữ nguyên tắc đó, nhưng ít bảng/hình hơn: BREED có khoảng
3 trang cho 5 bảng và 5 hình ở mục 6; ta còn khoảng **2,6 trang**.

## 2. Hai điều pilot buộc phải sửa trước

Số dưới đây là pilot CPU trên digits, không đưa vào paper.

**2.1. Mismatch làm tăng ngân sách nhanh hơn tăng descent.** Tại cùng một checkpoint ranking
(epoch 30, trung bình 5 seed, suy từ `CUE`, `CUE_direct`, `X_O`):

| L | D ranking / D collab | Ω ranking / Ω collab |
|---|---|---|
| 2 | 1,12 | 1,17 |
| 4 | 1,26 | 1,53 |
| 8 | 1,45 | 2,16 |
| 16 | 1,34 | 2,32 |
| 32 | 1,38 | 2,47 |

Tức X > 0: trọng số cục bộ **không** làm giảm descent. Nó tạo update dài hơn, và phần dài thêm
chủ yếu đi sai hướng. Không được viết "mismatch làm mất descent". Câu đúng, nếu G2 xác nhận:
*"Local pair weights spend a larger update budget without a proportional gain in descent."*
Đây chính là trường hợp mà Prop. norm-change (App. B.3) mô tả, nên Fig. 3b phải vẽ cả D và Ω.
Câu thesis trong "Methods lock v1.1" cần sửa theo.

**2.2. Assumption 1 không giữ ở mạng nông.** `max_i ||A_j||_2` trên 100 mẫu, 1 seed, 30 epoch:

| L | ranking: max, tỉ lệ block vi phạm | collab: max, tỉ lệ block vi phạm |
|---|---|---|
| 4 | 12,9 (50%) | 7,9 (100%) |
| 8 | 18,3 (38%) | 9,3 (50%) |
| 16 | 21,2 (12%) | 12,9 (0%) |

Lúc khởi tạo max khoảng 3,2, thỏa ở mọi L đã thử. Phần tính toán bốn số hạng vẫn đúng (App. B.2),
nhưng việc *diễn giải* V là biến thiên metric thì cần `F_j` khả nghịch. Đề xuất:
- Đổi Assumption 1 thành "`F_j` khả nghịch với mọi j". Chứng minh chỉ dùng tính khả nghịch.
- Báo cáo `min_j σ_min(F_j)` ở mỗi checkpoint. Pilot chưa đo; v1.2 ghi vào `transport.csv`.

## 3. Bảng và hình trong bài chính

Bốn hình (Fig. 2–5) và ba bảng. Fig. 1 để dành cho hình minh họa ví dụ hai block ở Introduction,
do tác giả quyết định.

**Fig. 2, full width: cùng Gram matrix, ba số phận khác nhau (RQ1).**
Ba đường đi của suffix credit ở L = 32 (aligned, weakly aligned, conflicting), xanh là block giúp,
cam là block chống. Bên phải: CUE theo L cùng cận của Thm. 1 và Thm. 2.
Số đã tính xong và khớp công thức trong Appendix: `experiment_design/fig_theory.png`.
Đây là hình bán ý tưởng của bài: reviewer hiểu trong 10 giây vì sao đa dạng tín hiệu là chưa đủ.

**Table 1, full width: kết quả chính trên CIFAR-10 (RQ2).** 5 seed, mean ± std.

| Method | L=4 CUE / Acc | L=8 | L=16 | L=32 | L=64 | slope γ |
|---|---|---|---|---|---|---|
| Threshold FF | | | | | | |
| Ranking FF | | | | | | |
| Collaborative FF | | | | | | |
| Aggregate BP (reference) | 1 / Acc | 1 / | 1 / | 1 / | 1 / | 0 |

Acc là **test accuracy**, đo một lần bằng `final_evaluation`. γ là độ dốc của log CUE theo log L.
Caption phải nói rõ: Aggregate BP có CUE = 1 theo định nghĩa.

**Fig. 3, full width, 3 panel: credit đi đâu (RQ2, RQ3).** Bố cục xem trước: `experiment_design/fig_pilot.png`.
- (a) CUE theo L của ranking và collaborative, mỗi rule trên trạng thái của chính nó.
- (b) Tại cùng checkpoint ranking: tỉ số ranking/collab của D và của Ω. **Panel quan trọng nhất.**
- (c) B/Ω, Q/Ω, V/Ω của collaborative theo L (X = 0 theo cấu trúc).

**Fig. 4, một cột, 2 panel: xung đột hay căn hướng yếu (RQ4).**
- (a) Cosine c_j theo vị trí j/L ở L = 64, ranking và collab, dải min–max qua seed; kẻ vạch 0.
- (b) CUE theo ELC/L, mỗi điểm là một (L, epoch). Nếu tách rời, đây là bản thực nghiệm của Prop. 3.
- Trong text: phần ngân sách thuộc các block có b_j·g_j < 0, `Σ_{c_j<0} α_j / Σ α_j`.

**Table 2, một cột: testbed khác (RQ7).** Mỗi dòng: dataset, kiến trúc, L nhỏ → L lớn.
Cột: CUE ranking, CUE collab, Ω ratio, Acc ranking, Acc collab.
Dòng: Fashion-MNIST MLP, CIFAR-100 MLP, CIFAR-10 residual CNN. 3 seed.

**Table 3, một cột: tỉ lệ học theo block (RQ5).** Collaborative FF ở L = 16 và 64.
Dòng: uniform, increasing, decreasing, Adam. Cột: CUE, V/Ω, Acc. 5 seed.
Lưu ý khi viết: Thm. 3 nói về *bảo đảm cho mọi credit profile*. Bảng này chỉ cho biết ba lịch thông
dụng làm gì trên profile thật. Nó **không chứng minh cũng không bác bỏ** Thm. 3.

**Fig. 5, một cột: từ tức thời đến một bước thật (RQ6).** CUE đối với tỉ số giảm loss thật
local/oracle, ở ba cỡ bước 0,01; 0,1; 1 lần LR, kèm đường y = x. Pilot: ρ = 0,83 ở 0,01 nhưng chỉ
0,11 ở LR train. Vẽ cả ba để người đọc thấy vùng hiệu lực; không giấu cỡ bước lớn.

Nếu thiếu chỗ, chuyển theo thứ tự: Fig. 5 sang Appendix, rồi Table 3 còn hai dòng trong text.

## 4. Bố cục Section 6

| Mục | Nội dung | Trang |
|---|---|---|
| 6.1 Setup | dữ liệu, 4 rule, chọn LR, seed, probe, khoảng tin cậy | 0,35 |
| 6.2 Same Signals, Different Descent | Fig. 2 | 0,35 |
| 6.3 Utilization Falls with Depth | Table 1, Fig. 3a | 0,55 |
| 6.4 Weighting or Coordination? | Fig. 3b–c | 0,45 |
| 6.5 Conflict or Weak Alignment? | Fig. 4 | 0,35 |
| 6.6 Block Learning Rates | Table 3 | 0,25 |
| 6.7 Other Data and a Convolutional Network | Table 2, Fig. 5 nếu còn chỗ | 0,30 |

Tên mục 6.3 chỉ dùng nếu G2 xác nhận. Appendix C: lưới LR và LR đã chọn, bảng đầy đủ B/Q/V/X/D/Ω
mỗi L, diễn biến theo epoch, threshold FF, kiểm tra F_j, 2×2 chéo rule/trạng thái, bối cảnh CE-BP,
chi phí tính toán.

## 5. Kịch bản chạy

Số job là số thật theo config v1.2.
"Epoch×L" là tổng epoch nhân độ sâu, xấp xỉ khối lượng tính trên GPU khi mạng sâu.

| Đợt | Job | Epoch mỗi job | Tổng epoch | Epoch×L | Phục vụ |
|---|---|---|---|---|---|
| G1 lưới LR | 160 | 10 | 1 600 | 39 680 | điều kiện bắt buộc |
| G1b lưới Adam (chỉ collab) | 10 | 10 | 100 | 4 000 | Table 3 |
| G2 chính | 100 | 50 | 5 000 | 124 000 | Table 1, Fig. 3, 4 |
| G3 bước thật | 27 | 20 | 540 | 15 120 | Fig. 5 |
| G4 | 30 | 50 | 1 500 | 60 000 | Table 3 |
| G5 lưới CNN, riêng từng L | 36 | 15 | 540 | – | Table 2 |
| G5 CNN | 18 | 100 | 1 800 | – | Table 2 |
| G6 lưới | 96 | 10 | 960 | 26 880 | Table 2 |
| G6 dữ liệu mới | 36 | 50 | 1 800 | 50 400 | Table 2 |

- **G4**: chỉ collaborative, vì X = 0 nên cô lập được phối hợp; 2 độ sâu × 5 seed × 4 dòng
  của Table 3. Dòng uniform SGD lấy từ G2 nên chỉ chạy thêm 30 job.
- **G6**: 2 dataset × {ranking, collab} × L ∈ {4, 16, 64} × 3 seed.
- Quy đổi ra giờ sau khi có `runtime_sec` của job L = 64 ở cell 3 Colab. Chưa nên đặt lịch trước đó.

Thứ tự ưu tiên: G1 → G2 → G3 → G4 → G6 → G5. Mức tối thiểu để nộp: G1, G2, G3, G4
và **ít nhất một** dòng của Table 2. Chỉ có một dataset là điểm dễ bị từ chối nhất.

## 6. Quy tắc đọc kết quả, viết trước khi có số

| Nếu G2 cho thấy | Thì bài viết |
|---|---|
| CUE ranking giảm theo L, collab giảm ít, Ω ratio tăng nhanh hơn D ratio | trọng số cục bộ tốn ngân sách; collab khôi phục phần lớn; phần còn lại là phối hợp |
| Cả hai cùng giảm, khoảng tin cậy của hai slope chồng nhau | phối hợp là nguyên nhân chính; Thm. 1–2 thành trọng tâm |
| Không giảm theo L | mạng train tránh được trường hợp xấu nhất; bỏ câu về depth, giữ lý thuyết và phép đo |
| Có block xung đột với phần ngân sách đáng kể | dùng cận 1/L làm mốc |
| Không có block xung đột | dùng cận 1/(2√L) làm mốc, nói rõ mốc chỉ áp dụng khi metric chung |
| Accuracy bằng nhau giữa các rule | nói thẳng; bài đo hiệu suất dùng descent, không hứa tăng accuracy |

Thống kê: seed là đơn vị, 5 seed, t-interval 95%. So sánh trong cùng checkpoint thì lấy hiệu theo cặp.
Không chọn epoch đẹp: báo cáo epoch 10 và 50 như đã đăng ký.

## 7. Việc trong code trước G2

Việc 1–4 đã làm trong v1.2 (`rules.csv`, `transport.csv`, loader, config). Việc 5–6 chưa làm.

| | Việc | Vì sao | Mức |
|---|---|---|---|
| 1 | Đo `σ_min(F_j)` và `||A_j||_2` | mục 2.2; không có thì không được diễn giải V | bắt buộc |
| 2 | Đo cả ba rule trên mỗi checkpoint (2×2 rule/trạng thái) | hiện chỉ có collab trên trạng thái của rule khác; thiếu ranking trên trạng thái collab | bắt buộc |
| 3 | Lưới LR riêng cho từng L của G5 | LR tốt nhất tăng gần tỉ lệ với L; chép LR của L = 8 sang 4 và 16 là không công bằng | bắt buộc nếu chạy G5 |
| 4 | Loader Fashion-MNIST, CIFAR-100 cho MLP | MLP hiện chỉ nhận CIFAR-10 | bắt buộc cho G6 |
| 5 | Script vẽ hình và xuất bảng LaTeX từ CSV | tránh chép tay | nên có |
| 6 | Nạp sẵn dữ liệu lên GPU, giữ nguyên thứ tự batch | nạp dữ liệu khoảng 4,7 giây/epoch trên máy này | nên có |

Phần ngân sách của block xung đột tính được từ `layer.csv` có sẵn (`dot_pg`, `b_norm`, `g_norm`).
Test accuracy đã có sẵn trong `final_evaluation`. G1 không bị ảnh hưởng, có thể chạy ngay ở `77ea17c`.
