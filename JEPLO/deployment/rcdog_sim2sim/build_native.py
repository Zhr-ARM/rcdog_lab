"""Build the official MuJoCo Simulate frontend against Python wheel libraries.

All downloads, runtime links, and build products stay in ``cache_dir``. Sources
are pinned and SHA-256 checked; a populated cache can be used without network.
The only system build prerequisites are CMake and a C++17 compiler.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import platform
import shlex
import shutil
import subprocess
import sys
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parent
MUJOCO_VERSION = "3.3.7"
ONNXRUNTIME_VERSION = "1.23.2"
GLFW_VERSION = "2.10.0"
_RAW = "https://raw.githubusercontent.com/"

# Keep the matching MuJoCo native viewer; it is not the Python passive viewer.
_SOURCES = {
    "simulate/simulate.cc": ("google-deepmind/mujoco/3.3.7/simulate/simulate.cc", "eab94bbceedf166ec83b619a448e07ace8f9557511c1ffb8a664b9fe8a5d9903"),
    "simulate/simulate.h": ("google-deepmind/mujoco/3.3.7/simulate/simulate.h", "837936f2fed128de81ad6aa9f2d49007a6210c87e3aeae0184955cefe2f78528"),
    "simulate/glfw_adapter.cc": ("google-deepmind/mujoco/3.3.7/simulate/glfw_adapter.cc", "a315043dd702fd80e1c8f890e8aff9e9f394f4dc3c5889be64cf01f57375e9db"),
    "simulate/glfw_adapter.h": ("google-deepmind/mujoco/3.3.7/simulate/glfw_adapter.h", "cfddb35d909d19dbd7a7871b2065f92321003352a07e6d59f008e6a7709938b3"),
    "simulate/glfw_dispatch.cc": ("google-deepmind/mujoco/3.3.7/simulate/glfw_dispatch.cc", "29b20f75cf6ab5538e0af0bded91a46a40d80b8b28e2902d6e942506f057d7bf"),
    "simulate/glfw_dispatch.h": ("google-deepmind/mujoco/3.3.7/simulate/glfw_dispatch.h", "be9af6f598f39de760cd6e82e913521a8bfb1be310fcd99355af968ad1b945a7"),
    "simulate/platform_ui_adapter.cc": ("google-deepmind/mujoco/3.3.7/simulate/platform_ui_adapter.cc", "69c707e6626d53b18785664846412c4036b0dbff30c20a802cd3b81957925542"),
    "simulate/platform_ui_adapter.h": ("google-deepmind/mujoco/3.3.7/simulate/platform_ui_adapter.h", "995bcedda7769ca8e0083cc39b2ed671b98624e9b7588718c77f28b8c9255294"),
    "simulate/array_safety.h": ("google-deepmind/mujoco/3.3.7/simulate/array_safety.h", "048e5543d556a1db33230f0b6b1a33b71a952b0c8581c9600cd190315f7fd620"),
    "lodepng/lodepng.cpp": ("lvandeve/lodepng/b4ed2cd7ecf61d29076169b49199371456d4f90b/lodepng.cpp", "0c2e04e808565f2bf9c21f8d2677bb7b827422d9e6514f46f622dd772a025217"),
    "lodepng/lodepng.h": ("lvandeve/lodepng/b4ed2cd7ecf61d29076169b49199371456d4f90b/lodepng.h", "04c5d239c1dcf2d59558c22064b524a7a708a0adc3611840c1d710f639197da2"),
    "include/onnxruntime_c_api.h": ("microsoft/onnxruntime/v1.23.2/include/onnxruntime/core/session/onnxruntime_c_api.h", "71125e66180a991d65c9bdbad4aa20daaa1f7a48c7a5c0fa5f18f250ac839a02"),
    "include/onnxruntime_ep_c_api.h": ("microsoft/onnxruntime/v1.23.2/include/onnxruntime/core/session/onnxruntime_ep_c_api.h", "b92778f50c36ecdf53d0344e0129a78b306afed653f81bba8a9597e3e6e9546f"),
    "include/onnxruntime_cxx_api.h": ("microsoft/onnxruntime/v1.23.2/include/onnxruntime/core/session/onnxruntime_cxx_api.h", "08ae3698d11d90590a0a777ad97e58172b8735fcbe27edcc8a7b94aa018e5de9"),
    "include/onnxruntime_cxx_inline.h": ("microsoft/onnxruntime/v1.23.2/include/onnxruntime/core/session/onnxruntime_cxx_inline.h", "226f883503ade7299f9474018a070dc94091c1541bcc6d419599eea0c2ee578e"),
    "include/onnxruntime_float16.h": ("microsoft/onnxruntime/v1.23.2/include/onnxruntime/core/session/onnxruntime_float16.h", "6c4db3d1954b266c4febe413351af86cac922e3448538e7e452e51d646e56a4a"),
    "include/GLFW/glfw3.h": ("glfw/glfw/3.4/include/GLFW/glfw3.h", "aa370985f6b493bbe0358a36ab49f5780a6397c0209c6d98a62143dea595b73c"),
    "include/nlohmann/json.hpp": ("nlohmann/json/v3.12.0/single_include/nlohmann/json.hpp", "aaf127c04cb31c406e5b04a63f1ae89369fccde6d8fa7cdda1ed4f32dfc5de63"),
}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _download_source(item: tuple[str, tuple[str, str]], directory: Path) -> None:
    relative, (url, expected) = item
    target = directory / relative
    if target.is_file() and _sha(target) == expected:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        request = urllib.request.Request(_RAW + url, headers={"User-Agent": "rcdog-sim2sim-build/1"})
        with urllib.request.urlopen(request, timeout=60) as response:
            data = response.read()
    except (OSError, urllib.error.URLError) as exc:
        raise RuntimeError(f"Cannot download {_RAW + url}: {exc}. Retry with network access; downloaded files are cached.") from exc
    if hashlib.sha256(data).hexdigest() != expected:
        raise RuntimeError(f"SHA-256 mismatch for {_RAW + url}; refusing to build changed dependency source")
    temporary = target.with_suffix(target.suffix + f".{os.getpid()}.tmp")
    temporary.write_bytes(data)
    temporary.replace(target)


def _python_libraries(python_executable: str) -> dict[str, str]:
    """Use metadata instead of importing MuJoCo/GLFW (safe without a display)."""
    probe = """
import importlib.metadata as metadata
import json
from pathlib import Path
result = {}
for name in ('mujoco', 'onnxruntime', 'glfw'):
    dist = metadata.distribution(name)
    result[name + '_version'] = dist.version
    result[name + '_root'] = str(Path(dist.locate_file(name)).resolve())
print(json.dumps(result))
"""
    try:
        result = subprocess.run([python_executable, "-c", probe], check=True, text=True, capture_output=True)
        paths = json.loads(result.stdout)
    except (OSError, subprocess.CalledProcessError, json.JSONDecodeError) as exc:
        command = shlex.join([python_executable, "-m", "pip", "install", "-r", str(ROOT / "requirements.txt")])
        raise RuntimeError(f"Missing Python runtime dependencies. Install them in the selected environment:\n  {command}") from exc
    for name, expected in (("mujoco", MUJOCO_VERSION), ("onnxruntime", ONNXRUNTIME_VERSION), ("glfw", GLFW_VERSION)):
        if paths[name + "_version"] != expected:
            raise RuntimeError(f"{name}=={expected} is required (found {paths[name + '_version']}). Install {ROOT / 'requirements.txt'} with {python_executable}.")
    return paths


def _prepare_sources(pristine: Path, deps: Path) -> None:
    """Add rendering hooks and a shutdown guard to the verified frontend.

    Keep pristine upstream files separately so repeated starts remain offline
    and hash validation never silently accepts a previously modified file.
    """
    replacements = {
        "simulate/simulate.h": [
            ("#include <condition_variable>\n", "#include <condition_variable>\n#include <functional>\n"),
            ("  // create object and initialize the simulate ui\n",
             "  // Application rendering hooks (added by RCDog cache preparation).\n"
             "  std::function<void(Simulate*)> scene_callback;\n"
             "  std::function<void(Simulate*, mjrRect)> overlay_callback;\n\n"
             "  // create object and initialize the simulate ui\n"),
        ],
        "simulate/simulate.cc": [
            ("cond_loadrequest.wait(lock, [this]() { return this->loadrequest == 0; });",
             "cond_loadrequest.wait(lock, [this]() { return this->loadrequest == 0 || this->exitrequest.load(); });"),
            ("  // render scene\n  mjr_render(rect,",
             "  if (this->scene_callback) this->scene_callback(this);\n\n"
             "  // render scene\n  mjr_render(rect,"),
            ("  // finalize\n  this->platform_ui->SwapBuffers();",
             "  if (this->overlay_callback) this->overlay_callback(this, rect);\n\n"
             "  // finalize\n  this->platform_ui->SwapBuffers();"),
        ],
    }
    for name in _SOURCES:
        data = (pristine / name).read_bytes()
        if name in replacements:
            source = data.decode("utf-8")
            for before, after in replacements[name]:
                if source.count(before) != 1:
                    raise RuntimeError(f"Cannot apply RCDog frontend patch to pinned source {name}: expected exactly one matching location")
                source = source.replace(before, after, 1)
            data = source.encode("utf-8")
        target = deps / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.is_file() or target.read_bytes() != data:
            target.write_bytes(data)


def _runtime_link(source: Path, target: Path) -> Path:
    if not source.is_file():
        raise RuntimeError(f"Native library is missing from installed wheel: {source}")
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_symlink() and target.resolve() == source.resolve():
        return target
    if target.exists() or target.is_symlink():
        target.unlink()
    target.symlink_to(source.resolve())
    return target


def ensure_native(cache_dir: Path, *, python_executable: str = sys.executable) -> Path:
    """Return an up-to-date native executable, building it on first use.

    ``python_executable`` must refer to the environment containing requirements.
    No packages are installed and no global paths are modified by this function.
    """
    if platform.system() != "Linux":
        raise RuntimeError("This initial native sim2sim build currently supports Linux.")
    for command in ("cmake", "c++"):
        if not shutil.which(command):
            raise RuntimeError(f"{command} is required to build the native MuJoCo UI. Install a C++17 build toolchain and CMake.")
    cache_dir = Path(cache_dir).expanduser().resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    libraries = _python_libraries(str(python_executable))
    deps = cache_dir / "deps"
    pristine = cache_dir / "sources"
    with ThreadPoolExecutor(max_workers=6) as pool:
        # Consume every result so a download failure cannot silently disappear.
        list(pool.map(lambda item: _download_source(item, pristine), _SOURCES.items()))
    _prepare_sources(pristine, deps)
    (deps / "sources.json").write_text(json.dumps({name: {"url": _RAW + url, "sha256": sha} for name, (url, sha) in _SOURCES.items()}, indent=2) + "\n")
    (deps / "frontend_patches.json").write_text(json.dumps({
        "upstream": f"google-deepmind/mujoco/{MUJOCO_VERSION}",
        "pristine_directory": str(pristine),
        "patches": [
            "Public scene_callback before mjr_render for application point-cloud geoms",
            "Public overlay_callback before SwapBuffers for command HUD and network depth",
            "Load condition-variable predicate also accepts exitrequest to avoid a startup-close deadlock",
        ],
        "prepared_sha256": {name: _sha(deps / name) for name in ("simulate/simulate.h", "simulate/simulate.cc")},
    }, indent=2) + "\n")

    mujoco_root = Path(libraries["mujoco_root"])
    ort_root = Path(libraries["onnxruntime_root"])
    glfw_root = Path(libraries["glfw_root"])
    runtime = cache_dir / "lib"
    mjlib = _runtime_link(mujoco_root / f"libmujoco.so.{MUJOCO_VERSION}", runtime / f"libmujoco.so.{MUJOCO_VERSION}")
    # Wheel filenames differ from their ELF SONAMEs; links in the cache satisfy
    # the loader without changing either wheel's site-packages directory.
    ortlib = _runtime_link(ort_root / "capi" / f"libonnxruntime.so.{ONNXRUNTIME_VERSION}", runtime / "libonnxruntime.so.1")
    glfwlib = _runtime_link(glfw_root / "x11" / "libglfw.so", runtime / "libglfw.so.3")
    provider_lib = ort_root / "capi" / "libonnxruntime_providers_shared.so"
    if provider_lib.is_file():
        _runtime_link(provider_lib, runtime / provider_lib.name)

    native = cache_dir / "native"
    executable = native / "rcdog_sim2sim"
    source_files = [ROOT / "CMakeLists.txt", Path(__file__), *sorted((ROOT / "src").rglob("*"))]
    signature = hashlib.sha256(json.dumps(libraries, sort_keys=True).encode())
    for path in source_files:
        if path.is_file():
            signature.update(str(path).encode())
            signature.update(path.read_bytes())
    fingerprint = signature.hexdigest()
    stamp = native / "build.sha256"
    if executable.is_file() and stamp.is_file() and stamp.read_text().strip() == fingerprint:
        return executable

    print("Building RCDog with official MuJoCo Simulate 3.3.7 and ONNX Runtime 1.23.2…", flush=True)
    configure = ["cmake", "-S", str(ROOT), "-B", str(native), "-DCMAKE_BUILD_TYPE=Release",
                 f"-DMUJOCO_INCLUDE_DIR={mujoco_root / 'include'}", f"-DMUJOCO_LIBRARY={mjlib}",
                 f"-DONNXRUNTIME_LIBRARY={ortlib}", f"-DGLFW_LIBRARY={glfwlib}", f"-DVENDORED_SOURCE_DIR={deps}"]
    try:
        subprocess.run(configure, check=True)
        subprocess.run(["cmake", "--build", str(native), "--parallel", str(min(os.cpu_count() or 2, 4))], check=True)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"Native sim2sim build failed (exit {exc.returncode}); see compiler output above. The source and dependency cache remain in {cache_dir}.") from exc
    stamp.write_text(fingerprint + "\n")
    return executable


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "build")
    parser.add_argument("--python", default=sys.executable, help="Python environment containing requirements.txt")
    args = parser.parse_args()
    try:
        print(ensure_native(args.cache_dir, python_executable=args.python))
    except RuntimeError as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
