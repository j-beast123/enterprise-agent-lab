"""기존 Lab 1 모델·원본을 보존하며 공개 실습 코드를 준비하는 독립 부트스트랩."""

def prepare(original_root, model, revision):
    from pathlib import Path
    import hashlib
    import importlib.util
    import os
    import subprocess
    import sys
    import urllib.request
    import zipfile
    import torch

    if original_root is None or model is None:
        raise RuntimeError("먼저 실습 1의 환경 준비 셀과 모델 로드 셀을 실행하세요.")
    original_root = Path(original_root).resolve()
    if not torch.cuda.is_available() or not next(model.model.parameters()).is_cuda:
        raise RuntimeError("GPU 런타임에서 실습 1 모델 로드 셀을 다시 실행하세요.")
    if not 1.4 <= model.params_b <= 4.5:
        raise RuntimeError("실습 규칙에 따라 1.5B–4B급 모델을 사용하세요.")

    target = original_root.parent / ("enterprise-memory-" + revision[:12])
    stamp = target / ".workshop-ready"
    if not stamp.is_file():
        target.mkdir(parents=True, exist_ok=True)
        archive = target.parent / (target.name + ".zip")
        url = f"https://codeload.github.com/j-beast123/enterprise-agent-lab/zip/{revision}"
        print("실습 2 코드 준비 중… (모델은 다시 받지 않습니다)")
        urllib.request.urlretrieve(url, archive)
        with zipfile.ZipFile(archive) as bundle:
            for member in bundle.infolist():
                relative = Path(*Path(member.filename).parts[1:])
                if not relative.parts or member.is_dir():
                    continue
                destination = (target / relative).resolve()
                if not destination.is_relative_to(target.resolve()):
                    raise RuntimeError("압축 파일 경로를 확인할 수 없습니다.")
                if relative.parts[0] in ("data", "tasks"):
                    # 원본이 같은 버전인지 확인한 후 복제 대신 원본 폴더를 연결합니다.
                    existing = original_root / relative
                    if not existing.is_file() or hashlib.sha256(existing.read_bytes()).digest() != hashlib.sha256(bundle.read(member)).digest():
                        raise RuntimeError(f"실습 1 원본 자료가 기준 버전과 다릅니다: {relative}")
                    continue
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(bundle.read(member))
        for folder in ("data", "tasks"):
            link = target / folder
            if not link.exists():
                link.symlink_to(original_root / folder, target_is_directory=True)
        stamp.write_text(revision)
        archive.unlink()
    if stamp.read_text().strip() != revision:
        raise RuntimeError("실습 코드 버전을 확인하세요.")
    for folder in ("data", "tasks"):
        if (target / folder).resolve() != (original_root / folder).resolve():
            raise RuntimeError("실습 1 자료 폴더 연결을 확인하세요.")

    # 실습 1에서 가져온 LocalLLM/Meter를 그대로 사용해 토큰 계측까지 연결합니다.
    import harness.llm as existing_harness
    if hashlib.sha256(Path(existing_harness.__file__).read_bytes()).digest() != hashlib.sha256((target / "harness/llm.py").read_bytes()).digest():
        raise RuntimeError("실습 1 모델 래퍼가 달라졌습니다. 연결 코드를 확인하세요.")
    if importlib.util.find_spec("ipywidgets") is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ipywidgets>=7.7,<9"], check=True)
    if str(target) not in sys.path:
        sys.path.insert(0, str(target))
    # 이미 구버전 실습을 실행했어도 GPU 모델은 유지하고 메모리 도우미만 새 버전으로 불러옵니다.
    loaded = sys.modules.get("memory_lab.runner")
    if loaded is not None and loaded.ROOT.resolve() != target.resolve():
        for module_name in list(sys.modules):
            if module_name == "memory_lab" or module_name.startswith("memory_lab."):
                del sys.modules[module_name]
    from memory_lab import runner
    if runner.ROOT.resolve() != target.resolve():
        raise RuntimeError("다른 실습 2 코드가 이미 로드되어 있습니다. 해당 런타임을 정리한 후 다시 연결하세요.")
    try:
        from google.colab import output
        output.enable_custom_widget_manager()
        in_colab = True
    except ImportError:
        in_colab = False
    # 준비가 끝났으므로 모델 실험은 로컬 GPU에서만 실행합니다.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    print("연결된 원본:", original_root / "data")
    print("재사용 모델:", model.model_id, "| GPU:", torch.cuda.get_device_name(0))
    print("새 기억과 결과를 저장할 폴더:", target / "results/memory_runs")
    return target, model, in_colab

