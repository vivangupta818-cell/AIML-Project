@echo off
echo Activating virtual environment...
python -m venv venv
call venv\Scripts\activate

echo Installing dependencies...
pip install -r requirements.txt

echo Running AQI Prediction project...
python "project_code.py"

echo Done! Check the 'results' folder for output.
pause
