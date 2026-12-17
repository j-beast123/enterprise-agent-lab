"""Colab 준비 단계. 패키지/모델 다운로드는 실험 시작 전에만 수행한다."""

import importlib.metadata
import os
from pathlib import Path
import subprocess
import sys


def in_colab():
    try:
        import google.colab  # noqa: F401
        return True
    except ImportError:
        return False


def install_requirements(root):
    """Colab에서만 설치한다. 로컬 IDE의 환경을 임의로 바꾸지 않는다."""
    if not in_colab():
        print("로컬 실행: 현재 Python 환경을 사용합니다.")
        return
    # 이미 import한 라이브러리와 디스크의 새 버전이 섞이면 재시작을 안내한다.
    loaded = {name: getattr(sys.modules[name], "__version__", None)
              for name in ("transformers", "tokenizers", "pandas", "numpy") if name in sys.modules}
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r",
                    str(Path(root) / "requirements-colab.txt")], check=True)
    changed = [name for name, version in loaded.items()
               if version and version != importlib.metadata.version(name)]
    if changed:
        raise RuntimeError("패키지 준비 완료. 런타임을 다시 시작하고 첫 셀부터 실행하세요: " + ", ".join(changed))
    from google.colab import output
    output.enable_custom_widget_manager()
    print("패키지 준비 완료")


def prepare_model(root, model_source="Qwen/Qwen2.5-1.5B-Instruct"):
    """GPU 확인 → 공개 모델을 로컬 폴더에 준비 → 오프라인 실행으로 전환.

    별도 Python 프로세스로 다운로드하여, 이전 셀에서 허브의 offline 상수가 이미
    초기화된 경우에도 준비 단계만 정상적으로 통신하게 한다. 인증 정보는 출력하지 않는다.
    """
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("Colab의 런타임 → 런타임 유형 변경에서 GPU를 선택하세요.")
    source = Path(model_source).expanduser()
    if source.is_dir():
        destination = source.resolve()
    else:
        destination = Path(root).resolve() / ".models" / model_source.replace("/", "--")
        code = (
            "from huggingface_hub import snapshot_download; import sys; "
            "snapshot_download(repo_id=sys.argv[1],local_dir=sys.argv[2],"
            "allow_patterns=['*.json','*.safetensors','*.txt','*.model'])"
        )
        env = dict(os.environ, HF_HUB_OFFLINE="0", TRANSFORMERS_OFFLINE="0")
        subprocess.run([sys.executable, "-c", code, model_source, str(destination)], env=env, check=True)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    print("모델 준비 완료:", destination.name, "| GPU:", torch.cuda.get_device_name(0))
    return str(destination)
