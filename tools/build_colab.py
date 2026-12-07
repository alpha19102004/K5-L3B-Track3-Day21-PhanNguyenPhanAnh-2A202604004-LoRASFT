"""Build the standalone Colab notebook: one run cell, with the lab code/data embedded."""
import ast
import base64
import hashlib
import io
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def build():
    paths = [ROOT / name for name in ("requirements.txt", "verify.py", "TEAM.md")]
    for folder in ("labkit", "logix", "steps", "tests"):
        paths += list((ROOT / folder).glob("*.py"))
    paths += list((ROOT / "examples").rglob("*.py"))
    paths += list((ROOT / "data").glob("*.jsonl"))
    paths += list((ROOT / "submission").glob("*.md"))
    paths += [ROOT / "tools" / name for name in ("audit_data.py", "capture_environment.py", "write_report.py")]
    for name in ("data_audit.json", "mask_audit.json", "mask_audit-everything.json", "runtime_check.json",
                 "export_environment.json", "colab_status.json", "test_results.json"):
        path = ROOT / "results" / name
        if path.exists():
            paths.append(path)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(set(paths)):
            archive.write(path, path.relative_to(ROOT).as_posix())
    payload = buf.getvalue()
    encoded = base64.b64encode(payload).decode("ascii")
    digest = hashlib.sha256(payload).hexdigest()
    code = '''#@title ▶ Chạy toàn bộ bài lab và tải bài nộp
import base64, hashlib, io, json, os, shutil, subprocess, sys, traceback, zipfile
from pathlib import Path
from google.colab import files

import torch
if not torch.cuda.is_available():
    raise RuntimeError("Colab chưa cấp GPU. Chọn Runtime → Change runtime type → T4 GPU, rồi bấm ▶ lại khi có GPU.")

_payload = base64.b64decode(__PAYLOAD__)
assert hashlib.sha256(_payload).hexdigest() == __DIGEST__, "File notebook bị lỗi, hãy mở lại bản gốc."
root = Path('/content/lab21').resolve()
root.mkdir(exist_ok=True)
with zipfile.ZipFile(io.BytesIO(_payload)) as archive:
    for name in archive.namelist():
        if not (root / name).resolve().is_relative_to(root):
            raise ValueError('Đường dẫn không hợp lệ trong gói lab')
    archive.extractall(root)
os.chdir(root)
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['N21_GPU_LAYERS'] = '99'

def run(*args):
    subprocess.run([sys.executable, *args], check=True)

finished = False
try:
    print('1/5 · Cài thư viện và kiểm tra dữ liệu', flush=True)
    run('-m', 'pip', 'install', '-q', '-r', 'requirements.txt')
    run('tools/capture_environment.py')
    run('-m', 'pytest', '-q', 'tests')
    run('tools/audit_data.py', '--tokenize')
    print('2/5 · Kiểm tra mask', flush=True)
    run('steps/1_mask_audit.py')
    run('steps/1_mask_audit.py', '--mode', 'everything')
    print('3/5 · Train LoRA (smoke rồi train đầy đủ)', flush=True)
    run('steps/2_train.py', '--smoke', '--batch', '1', '--sparse-loss')
    run('steps/2_train.py', '--batch', '1', '--sparse-loss')
    shutil.copy2('adapters/n21-lora/train_meta.json', 'results/train_meta.json')
    print('4/5 · So sánh và kiểm tra SQL regression', flush=True)
    run('steps/3_compare.py', '--adapter', 'adapters/n21-lora', '--limit', '20', '--k', '3', '--batch', '4', '--merge-eval')
    print('5/5 · Export GGUF và chạy lại', flush=True)
    run('steps/4_export.py', '--adapter', 'adapters/n21-lora', '--limit', '20', '--k', '3', '--batch', '4', '--ctx', '16384', '--quants', 'Q4_K_M')
    run('tools/write_report.py')
    run('verify.py')
    finished = True
except Exception:
    Path('results/pipeline_error.txt').write_text(traceback.format_exc(), encoding='utf-8')
    traceback.print_exc()
finally:
    run('tools/write_report.py')
    output = Path('/content/lab21-bai-nop.zip')
    with zipfile.ZipFile(output, 'w', zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for folder in ('results', 'submission', 'adapters/n21-lora'):
            for path in Path(folder).rglob('*'):
                if path.is_file() and '_ckpt' not in path.parts:
                    archive.write(path, str(path))
        archive.write('TEAM.md')
        # Một bản GGUF gọn để nộp; F16/Q8 vẫn còn trong thư mục out trên Colab.
        gguf = Path('out/n21-Q4_K_M.gguf')
        if gguf.exists():
            archive.write(gguf, str(gguf))
    print('ĐÃ CHẠY XONG. Giải nén lab21-bai-nop.zip vào repo.' if finished else
          'Chưa chạy hết. ZIP chứa kết quả đã có và lỗi thực tế trong results/pipeline_error.txt.', flush=True)
    files.download(str(output))
'''
    code = code.replace("__PAYLOAD__", repr(encoded)).replace("__DIGEST__", repr(digest))
    ast.parse(code)
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        assert archive.testzip() is None
    notebook = {
        "nbformat": 4, "nbformat_minor": 5,
        "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                     "kernelspec": {"name": "python3", "display_name": "Python 3"}},
        "cells": [
            {"cell_type": "markdown", "metadata": {}, "id": "huong-dan",
             "source": ["# LAB 21 · Chạy một ô\n", "1. Chọn **Runtime → Change runtime type → T4 GPU**.\n",
                        "2. Bấm **▶** ở ô bên dưới. Mã và dữ liệu đã có sẵn trong notebook.\n",
                        "3. Chạy xong, tải **lab21-bai-nop.zip** và giải nén vào repo.\n\n",
                        "Báo cáo tự lấy số liệu từ kết quả thật. Nếu Colab báo hết GPU, thử lại khi GPU khả dụng.\n"]},
            {"cell_type": "code", "id": "chay-lab", "metadata": {"cellView": "form"},
             "execution_count": None, "outputs": [], "source": code.splitlines(keepends=True)},
        ],
    }
    target = ROOT / "notebooks/Lab21_colab.ipynb"
    target.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{target.name}: one run cell, embedded code/data, {target.stat().st_size:,} bytes")


if __name__ == "__main__":
    build()
