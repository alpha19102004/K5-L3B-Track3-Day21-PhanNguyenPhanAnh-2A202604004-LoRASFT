# Data card · LogiX-VN

Bài dùng đường LogiX mặc định. Thẻ này bổ sung bằng chứng cho dữ liệu có sẵn; không dùng dataset ngoài hay benchmark tự do.

## Dữ liệu và quyền sử dụng

- Nguồn: `data/tasks.jsonl`, `data/trajectories.jsonl` trong starter LAB 21 của VinUni-AI20k; mô tả gốc tại `data/README.md`. Toàn bộ dữ liệu là synthetic, LogiX-VN là công ty hư cấu.
- Quyền dùng: dữ liệu được cung cấp cho bài tập của khóa học. Repo không kèm một giấy phép dataset riêng; không suy diễn rằng dữ liệu có giấy phép Apache-2.0. Giấy phép Apache-2.0 nêu trong đề áp dụng cho model Qwen3-0.6B.
- Lọc 1.058 trajectory còn 782 có `verdict.ok = true`, khử trùng theo `task_id` và nội dung messages còn 727: 360 tool và 367 SQL. Chỉ contract tool được dùng để train.
- Tách mỗi quyết định assistant thành một row: 1.040 row tool, 367 row SQL. Với tool, token p50/p95/max là 1.068/1.329/1.428; 34.400/1.118.648 token mang loss (3,08%). Không row tool nào vượt `max_length=1536`.
- Đã chạy lại checker trên cả 727 trajectory được giữ, không có trajectory nào trượt. Mười trajectory PASS được chọn bằng seed 21 và lưu đầy đủ để đọc lại trong `results/data_audit.json`.

## Held-out và cách chấm

- Mỗi contract có 360 task train và 60 task dev. Tất cả row của cùng `task_id` nằm cùng split; overlap train/dev bằng 0 và không có row ngoài train đi vào tập huấn luyện.
- SQL có 113 nhóm theo `gold_sql`; không nhóm nào giao giữa train và dev. Bằng chứng và SHA-256 hai file dữ liệu nằm trong `results/data_audit.json`.
- Contract A chạy tool thật trên một bản SQLite riêng cho từng lượt; checker kiểm tra thứ tự lookup trước mutation, điều kiện chọn xe, trạng thái database và câu trả lời cuối. Contract B thực thi đúng một câu SELECT trong đúng một khối SQL và so tập kết quả với đáp án.
- Few-shot của base chỉ lấy trajectory expert PASS thuộc task train. Dev không được dùng để chọn dữ liệu train hay chọn checkpoint theo loss.

## Giới hạn

Checker dựa vào các luật và mẫu ngôn ngữ cố định: câu trả lời tương đương về nghĩa có thể bị chấm sai, còn một lỗi diễn đạt chưa có rule có thể lọt qua. Dữ liệu synthetic có schema, phong cách và cách diễn đạt hẹp; kết quả trên LogiX không chứng minh hiệu quả trên hệ thống logistics thực. Việc chọn prompt tốt nhất ngay trên dev khiến kết quả chưa phải một ước lượng trên tập test độc lập.

SQL được giữ làm regression check vì adapter không được train trên contract này.
