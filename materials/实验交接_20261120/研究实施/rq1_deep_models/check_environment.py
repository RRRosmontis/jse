
from __future__ import annotations

import ctypes
from datetime import datetime, timezone
import hashlib
import importlib
from importlib import metadata
import io
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.cache' / 'matplotlib'))


def windows_hardware():
    if sys.platform != 'win32':
        return {'cpu': platform.processor(), 'display_adapters': []}
    import winreg
    result = {'cpu': None, 'display_adapters': []}
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:
        result['cpu'] = winreg.QueryValueEx(key, 'ProcessorNameString')[0].strip()
    adapter_key = r'SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}'
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, adapter_key) as parent:
        for index in range(winreg.QueryInfoKey(parent)[0]):
            subkey = winreg.EnumKey(parent, index)
            if not subkey.isdigit():
                continue
            with winreg.OpenKey(parent, subkey) as key:
                adapter = {}
                for name in ['DriverDesc', 'ProviderName', 'DriverVersion']:
                    try:
                        adapter[name] = winreg.QueryValueEx(key, name)[0]
                    except OSError:
                        pass
                if adapter:
                    result['display_adapters'].append(adapter)
    class MemoryStatus(ctypes.Structure):
        _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong)] + [
            (name, ctypes.c_ulonglong) for name in (
                'total_phys', 'available_phys', 'total_page', 'available_page',
                'total_virtual', 'available_virtual', 'available_extended',
            )
        ]
    memory = MemoryStatus()
    memory.length = ctypes.sizeof(memory)
    if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)):
        result['ram_total_gib'] = round(memory.total_phys / 2**30, 2)
        result['ram_available_gib'] = round(memory.available_phys / 2**30, 2)
    return result


def synthetic_probe(torch):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.manual_seed(11)
    torch.use_deterministic_algorithms(True)
    # Exercise operations required by the planned models, without their source.
    model = torch.nn.Sequential(
        torch.nn.Linear(8, 32),
        torch.nn.TransformerEncoder(
            torch.nn.TransformerEncoderLayer(
                d_model=32, nhead=4, dim_feedforward=64, dropout=0,
                batch_first=True,
            ), num_layers=1, enable_nested_tensor=False,
        ),
        torch.nn.Linear(32, 1),
    )
    x = torch.randn(4, 28, 8)
    target = x[:, -1, :1]
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    before = next(model.parameters()).detach().clone()
    started = time.perf_counter()
    prediction = model(x)[:, -1, :]
    loss = torch.nn.functional.l1_loss(prediction, target)
    optimizer.zero_grad()
    loss.backward()
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    assert gradients and all(torch.isfinite(g).all().item() for g in gradients)
    optimizer.step()
    assert not torch.equal(before, next(model.parameters()).detach())
    assert torch.isfinite(torch.fft.rfft(x, dim=1)).all().item()
    assert torch.isfinite(torch.einsum('bti,btj->bij', x, x)).all().item()
    import numpy as np
    assert torch.from_numpy(np.zeros((2, 3), dtype=np.float32)).numpy().shape == (2, 3)
    model.eval()
    with torch.no_grad():
        expected = model(x)
    checkpoint = io.BytesIO()
    torch.save(model.state_dict(), checkpoint)
    checkpoint.seek(0)
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    for p in model.parameters():
        p.data.zero_()
    model.load_state_dict(state)
    with torch.no_grad():
        restored = model(x)
    assert torch.equal(expected, restored)
    return {
        'purpose': 'synthetic environment verification, not research training',
        'device': 'cpu', 'threads': torch.get_num_threads(),
        'input_shape': list(x.shape),
        'finite_forward_backward': True, 'optimizer_updated_parameters': True,
        'fft_and_einsum': True, 'numpy_tensor_bridge': True,
        'weights_only_checkpoint_roundtrip': True,
        'probe_seconds': round(time.perf_counter() - started, 4),
        'forecast_model_adapters_tested': False,
        'research_data_loaded': False,
    }


def main():
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    report = {
        'generated_at_utc': datetime.now(timezone.utc).isoformat(),
        'python_executable': sys.executable,
        'python_version': sys.version,
        'python_base_executable': sys._base_executable,
        'python_base_dependency': 'Codex-bundled Python; recreate venv if this base moves',
        'os': platform.platform(), 'logical_cpus': os.cpu_count(),
        'selected_backend': 'cpu',
        'packages': {}, 'checks': {}, 'status': 'failed',
    }
    try:
        report['hardware'] = windows_hardware()
        usage = shutil.disk_usage(ROOT)
        report['workspace_disk_free_gib'] = round(usage.free / 2**30, 2)
        imports = {
            'torch': 'torch', 'numpy': 'numpy', 'pandas': 'pandas', 'scipy': 'scipy',
            'scikit-learn': 'sklearn', 'matplotlib': 'matplotlib', 'einops': 'einops',
            'PyYAML': 'yaml', 'tqdm': 'tqdm', 'reformer-pytorch': 'reformer_pytorch',
        }
        for distribution, module in imports.items():
            importlib.import_module(module)
            report['packages'][distribution] = metadata.version(distribution)
        import torch
        report['cuda_available'] = torch.cuda.is_available()
        report['xpu_available_in_installed_build'] = bool(
            hasattr(torch, 'xpu') and torch.xpu.is_available()
        )
        report['checks']['synthetic_probe'] = synthetic_probe(torch)
        checked = subprocess.run(
            [sys.executable, '-m', 'pip', 'check'], capture_output=True,
            text=True, encoding='utf-8', errors='replace', check=False,
        )
        report['checks']['pip_check'] = {
            'returncode': checked.returncode,
            'stdout': checked.stdout.strip(), 'stderr': checked.stderr.strip(),
        }
        assert checked.returncode == 0, 'pip check failed'
        baseline_file = ROOT / 'reports' / 'previous_environment_baseline.json'
        if baseline_file.exists():
            baseline = json.loads(baseline_file.read_text(encoding='utf-8'))
            old_python = baseline['python_executable']
            if Path(old_python).is_file():
                frozen = subprocess.check_output([old_python, '-m', 'pip', 'freeze', '--all'])
                unchanged = hashlib.sha256(frozen).hexdigest() == baseline['freeze_sha256']
                report['checks']['previous_environment_packages_unchanged'] = unchanged
                assert unchanged, 'Existing experiment environment changed'
            else:
                report['checks']['previous_environment_check_skipped'] = (
                    'Recorded old interpreter absent; baseline belongs to original machine'
                )
        report['status'] = 'passed'
    except Exception:
        report['error'] = traceback.format_exc()
    report_path = ROOT / 'reports' / 'environment_check.json'
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report['status'] == 'passed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
