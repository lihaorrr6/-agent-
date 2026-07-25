@echo off
chcp 65001 >nul
cd /d "C:\Users\lihao\Desktop\基于agent的水下目标增强检测\agentrag"

echo ============================================================
echo  Agent驱动的水下目标增强检测
echo ============================================================
echo.
echo  用法: run_detection_agent.cmd [图片路径] [选项]
echo.
echo  示例:
echo    run_detection_agent.cmd                            (使用默认示例图片)
echo    run_detection_agent.cmd my_underwater_photo.jpg     (指定你自己的图片)
echo    run_detection_agent.cmd photo.jpg --conf 0.4       (调高置信度阈值)
echo    run_detection_agent.cmd photo.jpg --no-enhance     (跳过增强)
echo.
echo ============================================================
echo.

"C:\Users\lihao\.workbuddy\binaries\python\versions\3.13.12\python.exe" scripts/run_detection_agent.py %*
pause
