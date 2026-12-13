@echo off
REM One parameterized Windows serving launcher: hands every knob to
REM scripts\wsl\start_server.sh, which runs the vLLM serving stack in WSL.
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
REM Each value is escaped for a POSIX single-quoted literal: embedded '
REM becomes '\'' (close quote, escaped quote, reopen).
call :sqesc "%SERVE_MODEL%"     Q_SERVE_MODEL
call :sqesc "%CTX%"             Q_CTX
call :sqesc "%SPEC%"            Q_SPEC
call :sqesc "%MAX_SEQS%"        Q_MAX_SEQS
call :sqesc "%REASONING_EFFORT%" Q_REASONING_EFFORT
call :sqesc "%VISION%"          Q_VISION
call :sqesc "%REQ_METRICS%"     Q_REQ_METRICS
call :sqesc "%EXTRA_ARGS%"      Q_EXTRA_ARGS
REM The whole command line is one double-quoted cmd string; inner quotes are
REM escaped as \" for the Windows argument parser.
wsl.exe -e bash -lc \"SERVE_MODEL='%Q_SERVE_MODEL%' SERVE_CTX='%Q_CTX%' SPEC='%Q_SPEC%' MAX_SEQS='%Q_MAX_SEQS%' REASONING_EFFORT='%Q_REASONING_EFFORT%' VISION='%Q_VISION%' REQ_METRICS='%Q_REQ_METRICS%' EXTRA_ARGS='%Q_EXTRA_ARGS%' bash '%~dp0wsl\start_server.sh'\"
endlocal
exit /b %errorlevel%

REM :sqesc <quoted-value> <result-var>
REM Sets <result-var> to <quoted-value> with every ' replaced by '\''.
:sqesc
setlocal EnableDelayedExpansion
set "__sqesc_val=%~1"
set "__sqesc_val=!__sqesc_val:'='\' '!
endlocal & set "%~2=%__sqesc_val%"
exit /b 0
