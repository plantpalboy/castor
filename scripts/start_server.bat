@echo off
REM One parameterized Windows serving launcher — replaces the per-profile
REM matrix in scripts\main\ (start*.bat) and scripts\uncensored\.
REM
REM Every knob is an environment variable with a sane default:
REM   SERVE_MODEL   model dir            (default: %USERPROFILE%\qwen-serving\model)
REM   CTX           fast|huge            (default: fast)
REM   SPEC          dflash2|none         (default: dflash2)
REM   MAX_SEQS      concurrent streams   (default per CTX)
REM   REASONING_EFFORT  xhigh|low|none   (default: xhigh; "none" clears EXTRA_ARGS)
REM   EXTRA_ARGS    appended verbatim
REM
REM Examples:
REM   scripts\start_server.bat
REM   set CTX=huge^& set MAX_SEQS=4^& scripts\start_server.bat
REM   set REASONING_EFFORT=none^& scripts\start_server.bat

setlocal
if "%SERVE_MODEL%"=="" set "SERVE_MODEL=%USERPROFILE%\qwen-serving\model"
if "%CTX%"=="" set "CTX=fast"
if "%SPEC%"=="" set "SPEC=dflash2"
if "%REASONING_EFFORT%"=="" set "REASONING_EFFORT=xhigh"
if "%PYTORCH_CUDA_ALLOC_CONF%"=="" set "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False"
if "%VLLM_WSL2_ENABLE_PIN_MEMORY%"=="" set "VLLM_WSL2_ENABLE_PIN_MEMORY=1"

if "%CTX%"=="fast" (
  if "%MAX_SEQS%"=="" set "MAX_SEQS=1"
) else if "%CTX%"=="huge" (
  if "%MAX_SEQS%"=="" set "MAX_SEQS=4"
  set "VISION=1"
  set "REQ_METRICS=1"
) else (
  echo unknown CTX='%CTX%' ^(expected fast^|huge^)
  exit /b 1
)

if not "%REASONING_EFFORT%"=="none" if not defined EXTRA_ARGS (
  set "EXTRA_ARGS=--default-chat-template-kwargs {""reasoning_effort"":""%REASONING_EFFORT%""}"
)

REM Delegate to the WSL launcher so both platforms share one implementation.
wsl.exe -e bash -lc "SERVE_MODEL='$SERVE_MODEL' SERVE_CTX='$CTX' SPEC='$SPEC' MAX_SEQS='$MAX_SEQS' REASONING_EFFORT='$REASONING_EFFORT' VISION='${VISION}' REQ_METRICS='${REQ_METRICS}' EXTRA_ARGS='${EXTRA_ARGS}' bash %~dp0wsl\start_server.sh"
endlocal