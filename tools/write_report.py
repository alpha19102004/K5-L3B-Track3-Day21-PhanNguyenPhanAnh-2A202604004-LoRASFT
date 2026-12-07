"""Fill the LogiX report from measured JSON files; missing experiments stay explicitly unmeasured."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO_NAME = "K5-L3B-Track3-Day21-PhanNguyenPhanAnh-2A202604004-LoRASFT"


def load(name):
    path = ROOT / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def number(value):
    return "không có lượt PASS" if value is None else f"{value:,}"


def main():
    mask = load("results/mask_audit.json")
    audit = load("results/data_audit.json")
    meta = load("results/train_meta.json") or load("adapters/n21-lora/train_meta.json")
    compare = load("results/compare.json")
    exported = load("results/export.json")
    colab = load("results/colab_status.json")
    environment = load("results/environment.json") or {}
    origin = "live" if meta else "chưa train"
    machine = environment.get("gpu") or "Windows · NVIDIA GeForce RTX 3050 Laptop GPU"
    report = ["# LAB 21 · Báo cáo", "",
              f"**Phan Nguyễn Phan Anh · 2A202604004 · L3B** · Đường LogiX · Model `Qwen/Qwen3-0.6B`.",
              f"Máy: {machine}. Adapter: {origin}.",
              f"Repo: `{REPO_NAME}` · Thành viên và đóng góp: [TEAM.md](../TEAM.md).",
              "Công cụ AI đã dùng: OpenAI Codex.", "",
              "## 1 · Mask audit", ""]
    if mask:
        report += [f"Row `{mask['task_id']}`, quyết định {mask['step']}: {mask['n_supervised']}/{mask['n_tokens']} "
                   "token mang loss, gồm quyết định tool-call cuối và `<|im_end|>`. System/user, lịch sử và tool result chỉ làm ngữ cảnh; "
                   "học loss trên observation sẽ dạy model tự sinh kết quả tool. Tách một quyết định mỗi row để prefix inference khớp training; "
                   "chi tiết và nhận xét ở [mask_audit.md](mask_audit.md).", ""]
    report += ["## 2 · Dữ liệu và train", ""]
    if audit:
        report += [f"Pool {audit['read']} → {audit['after_verdict_filter']} PASS → {audit['after_dedupe']} sau khử trùng; "
                   f"{audit['rows_by_contract']['tool']} row tool để train. Split theo `task_id`; overlap train/dev "
                   f"{audit['train_dev_task_overlap']}, SQL answer-group overlap {audit['sql_answer_group_overlap']}. "
                   "Đã chạy lại checker trên toàn bộ pool được giữ. Nguồn, token và điểm mù checker: [DATA_CARD.md](DATA_CARD.md).", ""]
    if meta:
        c = meta["config"]
        report += [f"LoRA r={c['r']}, α={c['alpha']}, target `{c['target_modules']}`, dropout={c['dropout']}, "
                   f"lr={c['lr']}, epochs={c['epochs']}, batch={c['batch_size']}, effective batch={c['effective_batch']}, "
                   f"max_length={c['max_length']}, seed={c['seed']}. Train {meta['dataset']['rows']} row, "
                   f"{meta['trainable_params']:,} tham số học, thời gian {meta['wall_s'] / 60:.2f} phút. "
                   "Loss đo khả năng bắt chước quyết định train; không đủ để kết luận model giải được task held-out.", ""]
        if c.get("sparse_loss"):
            report += ["Dùng `--sparse-loss`: transformer vẫn nhận đầy đủ context, chỉ tính vocabulary logits ở vị trí "
                       "dự đoán token có label. Kiểm tra trên Qwen3 nhỏ xác nhận causal loss và gradient khớp cách tính đầy đủ; "
                       "mask và dữ liệu không đổi.", ""]
        versions = environment.get("packages", {})
        if versions:
            report += ["Môi trường thực: " + ", ".join(f"{name} {versions[name]}" for name in
                       ("torch", "transformers", "peft", "accelerate") if name in versions) +
                       ". Dùng container Linux/WSL2 và `requirements-docker.txt` để tận dụng GPU sẵn có; "
                       "phiên bản khác bộ pin mặc định được công khai trong `results/environment.json`.", ""]
    else:
        report += ["**Chưa train được.** Windows Application Control chặn `torch/lib/shm.dll` với `WinError 4551` "
                   "khi khởi tạo PyTorch; smoke run dừng trước optimizer step. Chưa có adapter, thời gian train hay loss để báo cáo. "
                   "Bằng chứng: `results/runtime_check.json`; có notebook Colab để chạy tiếp.", ""]
        if colab:
            report += [f"Đã upload [notebook lên Colab]({colab['notebook_url']}) và yêu cầu T4; Colab báo "
                       "`No backend with GPU available`. Runtime CPU đã kết nối, nhưng bước chọn ZIP dữ liệu chưa xác nhận "
                       "do công cụ điều khiển không đọc được cửa sổ Edge. Trạng thái này được lưu trong `results/colab_status.json`.", ""]
    report += ["## 3 · Base tốt nhất vs adapted và regression", ""]
    if compare:
        r = compare["regression"]
        run_settings = load(f"results/adapted-{compare['trained_contract']}-zero.json") or {}
        report += [f"Cùng {run_settings.get('n_tasks', '?')} task dev mỗi contract và k={compare['k']}, "
                   f"temperature={run_settings.get('temperature', '?')}, max_new_tokens={run_settings.get('max_new_tokens', '?')}; "
                   "base thử zero/few, adapted dùng zero. "
                   "`pass^k` yêu cầu cả k lượt PASS; token/solved gồm token của cả lượt hỏng chia cho số lượt PASS.", "",
                   "| Run | Prompt | pass^k | Token/solved |", "|---|---|---:|---:|",
                   f"| Base tốt nhất | {compare['best_base_prompt']} | {compare['pass_k']['base_best']:.2f} | {number(compare['tokens_per_solved']['base_best'])} |",
                   f"| Adapted | zero | {compare['pass_k']['adapted']:.2f} | {number(compare['tokens_per_solved']['adapted'])} |",
                   f"| Regression {r['contract']} | few → few | {r['base']:.2f} → {r['adapted']:.2f} | — |", ""]
        if compare.get("adapter_merged_for_evaluation"):
            report += ["Adapter được merge vào model BF16 khi đánh giá HF để tăng tốc suy luận; checkpoint LoRA gốc "
                       "vẫn được giữ. Export merge lại ở FP16 rồi lượng tử hóa, nên kết quả sau export được đo lại.", ""]
        delta = compare['pass_k']['adapted'] - compare['pass_k']['base_best']
        outcome = "cao hơn" if delta > 0 else "thấp hơn" if delta < 0 else "bằng"
        report += [f"Trên lát dev đã đo, adapted có pass^k {outcome} base với prompt tốt nhất. "
                   f"Regression đổi {r['delta']:+.4f}; cần xét cùng chi phí token và các failure trong JSON. "
                   "Bảng đầy đủ: `results/summary.md`; mọi run và từng trial nằm trong `results/`.", ""]
        tool_run = load("results/adapted-tool-zero.json")
        sql_run = load("results/adapted-sql-few.json")
        if tool_run and sql_run:
            failures = [t for t in tool_run["trials"] if not t["ok"]]
            if failures:
                report += [f"Lỗi tool còn lại: {len(failures)}/{len(tool_run['trials'])} lượt; "
                           f"ví dụ `{failures[0]['task_id']}`: {failures[0]['reason']}. "
                           f"SQL adapted đạt format {sql_run['format']:.2f} nhưng pass^1 chỉ {sql_run['pass1']:.2f}; "
                           "cải thiện tính ổn định chưa có nghĩa mọi truy vấn đều đúng.", ""]
    else:
        report += ["**Chưa đo.** Cả HF base và adapted cần PyTorch nên bị cùng trở ngại môi trường. "
                   "Chưa có `compare.json`; chưa thể kết luận SFT có thắng prompting hoặc làm giảm khả năng SQL hay không.", ""]
    report += ["## 4 · Export và artifact", ""]
    if exported:
        report += ["| File | MB | pass^k |", "|---|---:|---:|"]
        report += [f"| {f['file']} | {f.get('size_mb') or '—'} | {f['pass_k']:.2f} |" for f in exported["files"]]
        scores = {entry['file']: entry['pass_k'] for entry in exported['files']}
        if 'n21-Q4_K_M.gguf' in scores:
            change = scores['n21-Q4_K_M.gguf'] - exported['files'][0]['pass_k']
            report += ["", f"Q4_K_M thay đổi {change * 100:+.0f} điểm phần trăm so với HF; "
                       "bản nhỏ hơn vẫn cần đánh đổi chất lượng, không thể coi mọi GGUF tương đương adapter HF."]
        report += ["", f"Cùng task IDs: {exported['same_task_ids']}; chat template trong GGUF: {exported['template_in_gguf']}. "
                   f"llama.cpp b12977, context server {exported['server_context']}, "
                   "`enable_thinking=false`. Môi trường export: `results/environment-export.json`. "
                   "Chỉ kết luận về độ thay đổi trên lát dev đã chạy lại.", "",
                   "Các tệp: [adapter](../adapters/n21-lora/), [GGUF F16](../out/n21-f16.gguf) "
                   "và [GGUF Q4_K_M](../out/n21-Q4_K_M.gguf). Gói bài: "
                   "[ZIP đầy đủ kèm adapter và Q4](../out/Lab21-PhanNguyenPhanAnh-2A202604004.zip); "
                   "SHA-256: `results/artifacts.json`. Đây là đường dẫn cục bộ; chưa upload artifact lên HF/Drive "
                   "và chưa nộp LMS. Cần bổ sung link chia sẻ theo yêu cầu nộp bài.", ""]
    else:
        report += ["**Chưa có round-trip GGUF.** Windows Application Control cũng chặn `llama-server.exe` của build `b12977` "
                   "(`results/export_environment.json`). Không tạo `export.json` hay điểm GGUF khi chưa chạy model. "
                   "Chạy tiếp bằng [Lab21_colab.ipynb](../notebooks/Lab21_colab.ipynb); nếu đã có adapter/HF reference, dùng "
                   "[Finish_GGUF_colab.ipynb](../notebooks/Finish_GGUF_colab.ipynb). Chưa có link artifact để nộp.", ""]
    report += ["## 5 · Giới hạn", "",
               "Dữ liệu synthetic và checker theo luật "
               "chỉ đại diện cho LogiX; prompt chọn trên dev chưa được xác nhận bằng test độc lập. "
               "Phép đo giữ cùng IDs, k, temperature và giới hạn output; một seed và lát dev nhỏ chưa đo được độ bất định.", ""]
    (ROOT / "submission/REPORT.md").write_text("\n".join(report), encoding="utf-8")
    checkpoints = [f"CP1: {'hoàn tất' if mask else 'chưa chạy'}", f"CP2: {'hoàn tất' if meta else 'chưa train được'}",
                   f"CP3: {'hoàn tất' if compare else 'chưa đo'}", f"CP4: {'hoàn tất' if exported else 'chưa round-trip'}"]
    team = f"""# LAB 21 · Bài cá nhân

Tên: Phan Nguyễn Phan Anh · Lớp: L3B · Repo: `{REPO_NAME}`

| STT | Họ và tên | MSSV | Vai trò | Đã nộp link LMS |
|---|---|---|---|---|
| 1 | Phan Nguyễn Phan Anh | 2A202604004 | Bài cá nhân | Chưa xác nhận |

## PhanNguyenPhanAnh-2A202604004

- Checkpoint: {'; '.join(checkpoints)}.
- Phần việc: kiểm tra dữ liệu/held-out, mask audit và các mode đối chứng; train LoRA, chạy so sánh live, regression và GGUF. Bổ sung test, notebook Colab, báo cáo và gói artifact; trạng thái thí nghiệm phản ánh đúng các JSON trong `results/`.
- Đóng góp trong bài cá nhân: 100%.
- Chưa thao tác nộp LMS hay công bố adapter/GGUF lên dịch vụ bên ngoài.
"""
    (ROOT / "TEAM.md").write_text(team, encoding="utf-8")


if __name__ == "__main__":
    main()
