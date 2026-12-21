# Kịch bản thực nghiệm

Ngày 2026-12-21. Tài liệu này nói *chạy gì để trả lời câu nào*. Bảng, hình và số trang nằm ở
[EXPERIMENT_DESIGN.md](EXPERIMENT_DESIGN.md). Quy tắc quyết định chính thức nằm ở mục 7 và 12.5 của
[FORMULATION.md](FORMULATION.md). Lệnh chạy: [notebook Colab](../notebooks/colab_campaign.ipynb).

## 1. Học gì từ ALLOY

| ALLOY làm | Vì sao thuyết phục | Bài này làm |
|---|---|---|
| Một checkpoint, ba luật ghép | loại trừ khả năng "do train khéo hơn" | S3: một checkpoint, ba rule cục bộ |
| Xếp target theo độ khó, chỉ ra *chỗ* có lợi | không dừng ở con số trung bình | S4: chỉ ra *block* nào tiêu ngân sách |
| Thay một thành phần bằng bản chính xác | biết lỗi nằm ở thành phần nào | S3: thay trọng số cục bộ bằng trọng số chung, giữ nguyên mọi thứ khác |
| Nới dần điều kiện (level mới, nhiễu) | cho thấy giới hạn | S7, S8: đổi dữ liệu, kiến trúc, learning rate |
| Nối dự đoán với tác vụ thật | trả lời "để làm gì" | S6: CUE so với mức giảm loss của một bước thật |
| Nói thẳng chỗ thua (Arm7, ArmPayload) | reviewer tin phần còn lại | báo cáo cả khi accuracy bằng nhau, khi S6 hỏng ở bước lớn |

Khác biệt: ALLOY đề xuất phương pháp nên cần nhiều đối thủ. Bài này là bài khám phá, nên thứ cần
nhiều là **đối chứng**. Mỗi kịch bản dưới đây chỉ đổi một yếu tố.

## 2. Bốn arm và vai trò

| Arm | Vai trò | Có nó thì loại trừ được gì |
|---|---|---|
| Ranking FF | đối tượng nghiên cứu | |
| Collaborative FF | can thiệp: X = 0 theo cấu trúc | "mất mát là do khóa gradient": arm này vẫn khóa gradient |
| Threshold FF | FF nguyên bản kiểu ngưỡng | "chỉ đúng với ranking loss" |
| Aggregate BP | mốc: cùng mục tiêu T, có gradient đầy đủ | "mạng này vốn không học được" |

Không chạy đua accuracy với các biến thể FF khác. Collaborative FF lấy từ Lorberbom et al. (2023),
phải ghi rõ trong bài, không nhận là phương pháp mới.

## 3. Tám kịch bản

### S1. Cùng tín hiệu, khác descent (lý thuyết, đã có số)
- **Hỏi:** hai mạng có Gram matrix giống hệt có thể dùng descent khác nhau tới đâu?
- **Giữ nguyên:** Gram matrix từng layer, ELC. **Đổi:** hướng credit giữa các layer.
- **Đo:** CUE theo L = 4…256, so với cận Thm. 1 và Thm. 2. **Hình:** Fig. 2.
- **Reviewer hỏi:** "có xảy ra ở mạng thật không?" → S2–S4 trả lời.

### S2. Đi sâu thì mất bao nhiêu
- **Hỏi:** sau khi train, CUE có giảm theo độ sâu không?
- **Giữ nguyên:** dữ liệu, width, số epoch, khởi tạo theo seed, cách chọn LR. **Đổi:** L = 4, 8, 16, 32, 64.
- **Chạy:** G2, 4 arm × 5 L × 5 seed = 100 job. **Xuất:** Table 1, Fig. 3a.
- **Đo:** slope γ của log CUE theo log L ở epoch 0, 10, 50. Epoch 0 là đối chứng: nếu γ đã âm từ
  lúc khởi tạo thì nguyên nhân là kiến trúc, không phải quá trình học.
- **Đọc:** γ epoch 50 âm và khoảng tin cậy không chứa 0 → có hiệu ứng độ sâu. Ngược lại → bỏ câu về
  độ sâu, bài đứng bằng lý thuyết và S3.

### S3. Do trọng số cục bộ hay do phối hợp (kịch bản trung tâm)
- **Hỏi:** phần thiếu đến từ việc mỗi block tự cân mẫu, hay từ việc các block không khớp nhau?
- **Giữ nguyên:** *cùng checkpoint, cùng batch, cùng gradient của T*. **Đổi:** chỉ rule cục bộ.
- **Chạy:** không thêm job, `rules.csv` của G2.
- **Đo:** Ω ranking / Ω collab và D ranking / D collab theo cặp; B/Ω, Q/Ω, V/Ω của collab. **Xuất:** Fig. 3b–c.
- **Đọc:** Ω tăng nhiều hơn D → trọng số cục bộ tốn ngân sách. Tỉ số hai bên bằng nhau → trọng số
  vô can, phối hợp là chính. X âm → khi đó mới được viết "trọng số cục bộ làm giảm descent".
- **Đối chứng chéo:** đo cả trên trạng thái train bằng collab. Nếu kết luận chỉ đúng trên trạng thái
  ranking thì phải nói rõ, vì lúc đó nó là đặc điểm của trạng thái chứ không phải của rule.

### S4. Mất ở block nào
- **Hỏi:** phần thiếu là xung đột (block đi ngược) hay căn hướng yếu? Nó tập trung ở đầu hay cuối mạng?
- **Chạy:** không thêm job, `layer.csv` của G2, L = 64.
- **Đo:** cosine từng block theo j/L; tỉ lệ ngân sách của block có cosine âm; ngân sách dư
  ‖g_j‖/‖d_j‖ theo vị trí. **Xuất:** Fig. 4.
- **Đọc:** ngân sách xung đột từ 5% trở lên → so với cận 1/L; dưới 5% → so với cận 1/(2√L).
- **Reviewer hỏi:** "có phải chỉ là ELC thấp không?" → Fig. 4b vẽ CUE theo ELC/L.

### S5. Chỉnh learning rate theo block có cứu được không
- **Giữ nguyên:** collaborative FF (X = 0, nên phần còn lại chỉ là phối hợp), cùng RMS learning rate.
- **Đổi:** uniform, tăng dần, giảm dần, Adam. L = 16 và 64.
- **Chạy:** G4, 30 job mới; dòng uniform lấy từ G2. **Xuất:** Table 3.
- **Đọc:** biên độ giữa ba lịch SGD nhỏ hơn mức giảm từ L = 16 xuống 64 → lịch vô hướng không bù được
  độ sâu, trên các mạng này. Bảng **không** chứng minh Thm. 3.

### S6. CUE có nói gì về một bước thật không
- **Giữ nguyên:** checkpoint, batch, độ dài update từng block. **Đổi:** hướng (cục bộ so với oracle) và cỡ bước.
- **Chạy:** G3, 3 arm × 3 L × 3 seed = 27 job. **Xuất:** Fig. 5.
- **Đối chứng:** hướng ngẫu nhiên cùng độ dài (phải kém), và oracle (phải bằng 1).
- **Đọc:** tương quan từ 0,6 trở lên ở LR train → CUE dự báo được bước train. Dưới 0,3 → chỉ dùng CUE
  như đại lượng tức thời. Pilot nghiêng về trường hợp sau. Vẽ đủ ba cỡ bước dù kết quả thế nào.

### S7. Có đúng ngoài CIFAR-10 và MLP không
- **Đổi mỗi lần một thứ:** dữ liệu dễ hơn (Fashion-MNIST), nhiều lớp hơn (CIFAR-100), kiến trúc (CNN residual).
- **Chạy:** G6 36 job, G5 18 job, cộng 132 job lưới LR. 3 seed. **Xuất:** Table 2.
- **Đọc:** lặp lại khi *cả hai* dấu khớp G2: dấu của hiệu ứng ở S3 tại L lớn nhất, và dấu của γ.
  Dòng nào không khớp vẫn giữ trong bảng.

### S8. Có phải do chọn learning rate không
- **Vì sao cần:** pilot cho thấy CUE đổi theo LR nhiều ngang với đổi theo độ sâu. Reviewer sẽ hỏi câu này.
- **Chạy:** không thêm job. Lưới G1 đã đo CUE ở epoch 10 cho 4 arm × 5 L × 8 LR.
- **Đo:** hiệu log CUE collab − ranking tại từng ô (L, LR) mà cả hai arm đều train được. **Xuất:** Appendix C.
- **Đọc:** hiệu cùng dấu ở đa số ô → kết luận S3 không phụ thuộc LR đã chọn. Đổi dấu → phải ghi vùng LR
  mà kết luận đúng.
- **Giới hạn:** 1 seed, 10 epoch, probe 20 cặp. Đây là phân tích thăm dò, không dùng để kiểm định.

## 4. Lịch chạy

Notebook gọi `scripts/campaign.py`. Nó tự nối các đợt, chạy tiếp sau khi mất phiên, và làm xong **từng
seed** của một đợt trước khi sang seed kế, nên hết seed 0 của G2 là đã có hình nháp cho S2–S4.

| Thứ tự | Đợt | Job | Có xong thì trả lời được |
|---|---|---|---|
| 1 | G1 lưới LR | 160 | S8, và mở khóa mọi đợt sau |
| 2 | G2 | 100 | S2, S3, S4 |
| 3 | G3 | 27 | S6 |
| 4 | G1b, G4 | 10 + 30 | S5 |
| 5 | G6 Fashion-MNIST | 48 + 18 | S7, dòng 1 |
| 6 | G6 CIFAR-100 | 48 + 18 | S7, dòng 2 |
| 7 | G5 CNN | 36 + 18 | S7, dòng 3 |

- **Máy:** A100, nhiều job chạy cùng lúc trên một GPU; số job do bước `bench` đo và chọn.
- **Chưa biết số giờ GPU.** Sau khoảng 5 job đầu của G1 đã có đủ 5 độ sâu, lệnh `status` sẽ in giờ ước
  tính cho các đợt MLP. Đọc số đó rồi mới quyết định.
- **Nếu thiếu giờ, cắt từ dưới lên:** G5, rồi CIFAR-100. Giữ ít nhất một dòng của Table 2. Không cắt seed
  của G2, không bỏ L = 64: riêng L = 64 chiếm khoảng một nửa khối lượng G2 nhưng là điểm xa nhất của slope.
- **LR ở biên lưới:** bộ điều phối tự nới một lần (3 và 10 lần ra ngoài). Vẫn ở biên thì dừng và hỏi.
- **Test chính thức:** chưa đụng tới. Chỉ mở một lần, sau khi đã chốt phân tích.

## 5. Kiểm tra sau mỗi đợt

1. G1: xem LR được chọn có tăng theo L như pilot không, và ô nào có job `failed`.
2. Hết seed 0 của G2: CUE và X/Ω ở epoch 0 phải gần giống nhau giữa ranking và collab. Lệch lớn là lỗi.
3. `transport.csv`: có `sigma_min` dưới 0,001 thì không gọi V là biến thiên metric.
4. Không sửa giả thuyết hay ngưỡng sau khi xem G2. Phân tích nảy ra thêm phải ghi là thăm dò.
