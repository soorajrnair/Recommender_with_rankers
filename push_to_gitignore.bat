@echo off
REM ================================================
REM  GitHub Push Script — Recommendation System
REM  Edit REPO_URL below before running!
REM ================================================

SET REPO_URL=https://github.com/soorajrnair/Recommender_with_rankers.git

echo.
echo === Generating requirements.txt ===
pip freeze > requirements.txt
echo Done!

echo.
echo === Initializing Git (if not already) ===
git init

echo.
echo === Setting remote origin ===
git remote remove origin 2>nul
git remote add origin %REPO_URL%

echo.
echo === Staging all files ===
git add .

echo.
echo === Committing ===
set /p COMMIT_MSG="Enter commit message (or press Enter for default): "
if "%COMMIT_MSG%"=="" SET COMMIT_MSG=Update recommendation system project

git commit -m "%COMMIT_MSG%"

echo.
echo === Pushing to GitHub ===
git branch -M main
git push -u origin main

echo.
echo === Done! Check your GitHub repo. ===
pause