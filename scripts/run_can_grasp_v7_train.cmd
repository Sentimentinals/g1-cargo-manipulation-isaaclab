@echo off
setlocal
cd /d E:\Heneiken\g1-cargo-manipulation-isaaclab
call E:\Heneiken\IsaacLab-3.0-beta2\_isaac_sim\python.bat scripts\train_grasp_lift.py ^
  --task Isaac-G1-Inspire-Can-Grasp-IK-v0 ^
  --device cuda:0 ^
  --num-envs 128 ^
  --max-iterations 1000 ^
  --viz none
exit /b %errorlevel%
