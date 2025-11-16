$env:PORT = "5000"
$env:FLASK_ENV = "development"
Set-Location $PSScriptRoot
& ".\venv\Scripts\python.exe" "app.py"
