# LAB 21 · Báo cáo

**Phan Nguyễn Phan Anh · 2A202604004 · L3B** · Đường LogiX · Model `Qwen/Qwen3-0.6B`.
Máy: NVIDIA GeForce RTX 3050 6GB Laptop GPU. Adapter: live.
Repo: `K5-L3B-Track3-Day21-PhanNguyenPhanAnh-2A202604004-LoRASFT` · Thành viên và đóng góp: [TEAM.md](../TEAM.md).
Công cụ AI đã dùng: OpenAI Codex.

## 1 · Mask audit

Row `A-0002`, quyết định 3: 37/1194 token mang loss, gồm quyết định tool-call cuối và `<|im_end|>`. System/user, lịch sử và tool result chỉ làm ngữ cảnh; học loss trên observation sẽ dạy model tự sinh kết quả tool. Tách một quyết định mỗi row để prefix inference khớp training; chi tiết và nhận xét ở [mask_audit.md](mask_audit.md).

## 2 · Dữ liệu và train

Pool 1058 → 782 PASS → 727 sau khử trùng; 1040 row tool để train. Split theo `task_id`; overlap train/dev 0, SQL answer-group overlap 0. Đã chạy lại checker trên toàn bộ pool được giữ. Nguồn, token và điểm mù checker: [DATA_CARD.md](DATA_CARD.md).

LoRA r=16, α=32, target `all-linear`, dropout=0.05, lr=0.0002, epochs=1.0, batch=1, effective batch=8, max_length=1536, seed=21. Train 1040 row, 10,092,544 tham số học, thời gian 16.56 phút. Loss đo khả năng bắt chước quyết định train; không đủ để kết luận model giải được task held-out.

Dùng `--sparse-loss`: transformer vẫn nhận đầy đủ context, chỉ tính vocabulary logits ở vị trí dự đoán token có label. Kiểm tra trên Qwen3 nhỏ xác nhận causal loss và gradient khớp cách tính đầy đủ; mask và dữ liệu không đổi.

Môi trường thực: torch 2.7.1+cu118, transformers 5.3.0, peft 0.21.3, accelerate 1.15.0. Dùng container Linux/WSL2 và `requirements-docker.txt` để tận dụng GPU sẵn có; phiên bản khác bộ pin mặc định được công khai trong `results/environment.json`.

## 3 · Base tốt nhất vs adapted và regression

Cùng 20 task dev mỗi contract và k=3, temperature=0.7, max_new_tokens=160; base thử zero/few, adapted dùng zero. `pass^k` yêu cầu cả k lượt PASS; token/solved gồm token của cả lượt hỏng chia cho số lượt PASS.

| Run | Prompt | pass^k | Token/solved |
|---|---|---:|---:|
| Base tốt nhất | few | 0.35 | 10,341 |
| Adapted | zero | 0.95 | 3,154 |
| Regression sql | few → few | 0.10 → 0.35 | — |

Adapter được merge vào model BF16 khi đánh giá HF để tăng tốc suy luận; checkpoint LoRA gốc vẫn được giữ. Export merge lại ở FP16 rồi lượng tử hóa, nên kết quả sau export được đo lại.

Trên lát dev đã đo, adapted có pass^k cao hơn base với prompt tốt nhất. Regression đổi +0.2500; cần xét cùng chi phí token và các failure trong JSON. Bảng đầy đủ: `results/summary.md`; mọi run và từng trial nằm trong `results/`.

Lỗi tool còn lại: 2/60 lượt; ví dụ `A-0049`: trả lời trạng thái mà không gọi get_shipment (không có căn cứ). SQL adapted đạt format 1.00 nhưng pass^1 chỉ 0.35; cải thiện tính ổn định chưa có nghĩa mọi truy vấn đều đúng.

## 4 · Export và artifact

| File | MB | pass^k |
|---|---:|---:|
| adapted (HF, trước export) | — | 0.95 |
| n21-f16.gguf | 1198.2 | 0.95 |
| n21-Q4_K_M.gguf | 396.7 | 0.80 |

Q4_K_M thay đổi -15 điểm phần trăm so với HF; bản nhỏ hơn vẫn cần đánh đổi chất lượng, không thể coi mọi GGUF tương đương adapter HF.

Cùng task IDs: True; chat template trong GGUF: True. llama.cpp b12977, context server 16384, `enable_thinking=false`. Môi trường export: `results/environment-export.json`. Chỉ kết luận về độ thay đổi trên lát dev đã chạy lại.

Các tệp: [adapter](../adapters/n21-lora/), [GGUF F16](../out/n21-f16.gguf) và [GGUF Q4_K_M](../out/n21-Q4_K_M.gguf). Gói bài: [ZIP đầy đủ kèm adapter và Q4](../out/Lab21-PhanNguyenPhanAnh-2A202604004.zip); SHA-256: `results/artifacts.json`. Đây là đường dẫn cục bộ; chưa upload artifact lên HF/Drive và chưa nộp LMS. Cần bổ sung link chia sẻ theo yêu cầu nộp bài.

## 5 · Giới hạn

Dữ liệu synthetic và checker theo luật chỉ đại diện cho LogiX; prompt chọn trên dev chưa được xác nhận bằng test độc lập. Phép đo giữ cùng IDs, k, temperature và giới hạn output; một seed và lát dev nhỏ chưa đo được độ bất định.
