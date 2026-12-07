# Mask audit · A-0002 · decision 3/4

Người dùng: Lo lx-0260 bi tre, doi sang xe khac phu hop giup toi.

## Phần được tính loss (37 / 1194 token)

```text
<tool_call>
{"name": "assign_vehicle", "arguments": {"shipment_id": "LX-0260", "vehicle_id": "XL-89"}}
</tool_call><|im_end|>
```

## Phần bị loại khỏi loss (trích)

```text
"customer_id": "C-002", "origin_hub": "CT1", "dest_city": "Cần Thơ", "status": "in_transit", "cold_chain": 0, "weight_kg": 1800, "promised_date": "2027-03-13", "vehicle_id": "XL-90"}
</tool_response><|im_end|>
<|im_start|>assistant
<tool_call>
{"name": "find_vehicles", "arguments": {"hub": "CT1", "vehicle_type": "truck", "min_capacity_kg": 1800}}
</tool_call><|im_end|>
<|im_start|>user
<tool_response>
[{"vehicle_id": "XL-89", "type": "truck", "capacity_kg": 3000}, {"vehicle_id": "XL-87", "type": "truck", "capacity_kg": 5000}]
</tool_response><|im_end|>
<|im_start|>assistant
<think>

</think>


```

| Kiểm tra | Kết quả |
|---|---|
| Tool result có bị tính loss không | False |
| Prompt lúc inference là prefix của text training | True |
| Số token supervised theo mode | {'decision': 37, 'all-assistant': 106, 'everything': 1194} |
| Render cả trajectory: số lượt có prefix đúng | 1/4 |

## Nhận xét của bạn

Ở quyết định thứ ba của A-0002, chỉ 37/1194 token (khoảng 3,1%) thuộc lệnh `assign_vehicle` và token kết thúc `<|im_end|>` được tính loss; system, user, các quyết định trước và kết quả tool chỉ làm ngữ cảnh.
Kết quả tool phải bị mask vì đó là quan sát từ database, còn mục tiêu SFT là học quyết định của trợ lý; tính loss trên quan sát sẽ khuyến khích model tự sinh dữ liệu thay cho việc gọi tool.
Mode `everything` tính loss trên cả 1194 token, bao gồm tool result, nên chỉ dùng làm đối chứng để thấy lỗi mask và không dùng để train.
Mode `all-assistant` tính loss trên 106 token nhưng render cả trajectory chỉ có lượt cuối trong bốn lượt khớp prefix inference, do chat template xử lý khối `<think>` khác nhau ở lượt giữa và lượt cuối.
Vì vậy mỗi quyết định được tách thành một row riêng và kiểm tra prefix trước khi train; kiểm tra trên row này cho kết quả `True`.
