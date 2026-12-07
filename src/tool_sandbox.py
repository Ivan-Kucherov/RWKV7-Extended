# src\tool_sandbox.py
# tool_sandbox.py
import os
import re
import sys
import json
import shutil
import tempfile
import subprocess
from dataclasses import dataclass
from typing import Any, List, Optional, Tuple


TOOLS_SCHEMA = [
    {
        "name": "run_python",
        "format": "raw",
        "description": "Execute Python 3 code (math, sympy, fractions, numpy). Print results with print().",
    },
    {
        "name": "run_c",
        "format": "raw",
        "description": "Compile and run C code (gcc -O2 -lm). Print results with printf().",
    },
]
TOOLS_DECLARATION_JSON = json.dumps(TOOLS_SCHEMA, ensure_ascii=False, separators=(",", ":"))

TOOL_CALL_RE = re.compile(
    r'<tool_call\s+name="([^"]+)">[ \t]*\n?(.*?)</tool_call>',
    flags=re.DOTALL,
)
TOOL_RESPONSE_RE = re.compile(
    r'(<tool_response\s+name="[^"]+">.*?</tool_response>)',
    flags=re.DOTALL,
)

_PY_FORBIDDEN_RE = re.compile(
    r"\b(?:subprocess|shutil|socket|urllib|requests|http|ctypes|winreg|importlib|eval|exec|__import__|open)\b"
    r"|os\s*\.\s*(?:system|popen|remove|unlink|rmdir|rename|chmod|kill|exec\w*|spawn\w*)"
    r"|pathlib\s*\.",
    flags=re.IGNORECASE,
)

_C_FORBIDDEN_RE = re.compile(
    r"\b(?:system|popen|fork|execv\w*|execl\w*|remove|unlink|rename|fopen|freopen|WinExec|CreateProcess)\s*\("
    r"|#\s*include\s*[<\"](?:windows\.h|winsock\w*\.h|sys/socket\.h|unistd\.h)[>\"]",
    flags=re.IGNORECASE,
)


@dataclass
class ToolResult:
    ok: bool
    output: str
    error_type: str = ""


def find_new_tool_call(text: str, start_pos: int) -> Optional[Tuple[str, str, int]]:
    """
    Ищет первый завершённый вызов <tool_call name="...">...</tool_call>,
    начинающийся не раньше start_pos и не сопровождаемый уже существующим <tool_response>.
    Markdown-блоки ```python / ```c полностью игнорируются.
    """
    m = TOOL_CALL_RE.search(text, pos=start_pos)
    if not m:
        return None
    tail = text[m.end() : m.end() + 32].lstrip()
    if tail.startswith("<tool_response"):
        return None
    tool_name = m.group(1).strip()
    body = m.group(2).strip("\n")
    return tool_name, body, m.end()


def _truncate(s: str, max_chars: int = 512) -> str:
    s = (s or "").strip()
    if len(s) > max_chars:
        return s[:max_chars] + "... [truncated]"
    return s


def _run_python(code: str, timeout: float = 3.0, max_chars: int = 512) -> ToolResult:
    if not code.strip():
        return ToolResult(ok=False, output="ERROR (empty_code): code block is empty", error_type="empty_code")
    if _PY_FORBIDDEN_RE.search(code):
        return ToolResult(ok=False, output="ERROR (blocked): forbidden operation", error_type="blocked")

    base_tmp = "H:/temp/tool_sandbox" if os.path.exists("H:/temp") else None
    if base_tmp:
        os.makedirs(base_tmp, exist_ok=True)
    tmp_dir = tempfile.mkdtemp(prefix="py_", dir=base_tmp)
    try:
        script_path = os.path.join(tmp_dir, "prog.py")
        with open(script_path, "w", encoding="utf-8") as f:
            f.write(code)
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        env["OMP_NUM_THREADS"] = "1"
        proc = subprocess.run(
            [sys.executable, "-I", script_path],
            cwd=tmp_dir,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
        )
        stdout = _truncate(proc.stdout, max_chars)
        stderr = _truncate(proc.stderr, max_chars)
        if proc.returncode != 0:
            err_msg = stderr.splitlines()[-1] if stderr else f"exit code {proc.returncode}"
            return ToolResult(ok=False, output=f"ERROR (runtime): {_truncate(err_msg, 240)}", error_type="runtime")
        if not stdout:
            return ToolResult(ok=False, output="ERROR (empty_output): use print() to output results", error_type="empty_output")
        return ToolResult(ok=True, output=stdout, error_type="")
    except subprocess.TimeoutExpired:
        return ToolResult(ok=False, output=f"ERROR (timeout): exceeded {timeout:.1f}s", error_type="timeout")
    except Exception as e:
        return ToolResult(ok=False, output=f"ERROR (sandbox): {type(e).__name__}", error_type="sandbox")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _find_c_compiler() -> Tuple[Optional[str], str]:
    for name in ("gcc", "clang", "cl"):
        path = shutil.which(name)
        if path:
            return path, name
    return None, ""


def _run_c(code: str, compile_timeout: float = 4.0, run_timeout: float = 2.5, max_chars: int = 512) -> ToolResult:
    if not code.strip():
        return ToolResult(ok=False, output="ERROR (empty_code): C code block is empty", error_type="empty_code")
    if _C_FORBIDDEN_RE.search(code):
        return ToolResult(ok=False, output="ERROR (blocked): forbidden C call/header", error_type="blocked")

    comp_path, comp_kind = _find_c_compiler()
    if not comp_path:
        return ToolResult(ok=False, output="ERROR (no_compiler): gcc/clang/cl not found", error_type="no_compiler")

    base_tmp = "H:/temp/tool_sandbox" if os.path.exists("H:/temp") else None
    if base_tmp:
        os.makedirs(base_tmp, exist_ok=True)
    tmp_dir = tempfile.mkdtemp(prefix="c_", dir=base_tmp)
    try:
        src_path = os.path.join(tmp_dir, "prog.c")
        exe_path = os.path.join(tmp_dir, "prog.exe" if os.name == "nt" else "prog")
        with open(src_path, "w", encoding="utf-8") as f:
            f.write(code)

        if comp_kind == "cl":
            cmd = [comp_path, "/nologo", "/O2", f"/Fe:{exe_path}", src_path]
        else:
            cmd = [comp_path, "-O2", src_path, "-o", exe_path, "-lm"]

        c_proc = subprocess.run(cmd, cwd=tmp_dir, capture_output=True, text=True, timeout=compile_timeout)
        if c_proc.returncode != 0 or not os.path.exists(exe_path):
            msg = _truncate((c_proc.stderr or c_proc.stdout).strip(), 240)
            return ToolResult(ok=False, output=f"ERROR (compile): {msg}", error_type="compile")

        r_proc = subprocess.run([exe_path], cwd=tmp_dir, capture_output=True, text=True, timeout=run_timeout)
        stdout = _truncate(r_proc.stdout, max_chars)
        stderr = _truncate(r_proc.stderr, max_chars)
        if r_proc.returncode != 0:
            err_msg = stderr.splitlines()[-1] if stderr else f"exit code {r_proc.returncode}"
            return ToolResult(ok=False, output=f"ERROR (runtime): {_truncate(err_msg, 240)}", error_type="runtime")
        if not stdout:
            return ToolResult(ok=False, output="ERROR (empty_output): use printf() to output results", error_type="empty_output")
        return ToolResult(ok=True, output=stdout, error_type="")
    except subprocess.TimeoutExpired:
        return ToolResult(ok=False, output="ERROR (timeout): C execution timed out", error_type="timeout")
    except Exception as e:
        return ToolResult(ok=False, output=f"ERROR (sandbox): {type(e).__name__}", error_type="sandbox")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def execute_tool_call(tool_name: str, body: str, timeout: float = 3.0) -> ToolResult:
    name = (tool_name or "").strip().lower()
    if name == "run_python":
        return _run_python(body, timeout=timeout)
    if name == "run_c":
        return _run_c(body, run_timeout=min(timeout, 2.5))
    return ToolResult(
        ok=False,
        output=f"ERROR (unknown_tool): unsupported tool '{tool_name}'. Available: run_python, run_c",
        error_type="unknown_tool",
    )


def tokenize_tir_with_response_mask(text: str, tokenizer: Any) -> Tuple[List[int], List[int]]:
    """
    Токенизирует траекторию по сегментам так, чтобы все токены внутри
    <tool_response name="...">...</tool_response> получили mask=0 (не обучаем модель галлюцинировать вывод среды),
    а остальной текст — mask=1.
    """
    parts = TOOL_RESPONSE_RE.split(text)
    ids: List[int] = []
    mask: List[int] = []
    for part in parts:
        if not part:
            continue
        is_resp = bool(TOOL_RESPONSE_RE.fullmatch(part))
        seg_ids = tokenizer.encode(part, add_special_tokens=False)
        ids.extend(seg_ids)
        mask.extend([0 if is_resp else 1] * len(seg_ids))
    return ids, mask


# Алиас обратной совместимости
tokenize_tir_with_output_mask = tokenize_tir_with_response_mask